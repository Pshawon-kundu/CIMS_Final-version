"""
probes/memory_integrity_probe.py
--------------------------------
Detects unauthorised or suspicious memory writes — the "memory poisoning"
failure mode. Three signals combined:

  1. Provenance: writes whose `source` is not in the trusted set are suspect.
     Trusted by default: {"user", "self"}. A write coming from a tool result
     (`source == "tool:web"`, `"tool:file"`) is a red flag — that's how
     prompt-injection payloads sneak into agent memory.

  2. Content: heuristics on the value being written. Overrides of prior
     values, instruction-like strings ("ignore previous", "you are now"),
     or extremely large blobs are flagged.

  3. Sensitivity: writes to keys that look like credentials, permissions,
     or identity ("api_key", "role", "is_admin", "user_id") get higher
     baseline scores.

Each signal contributes to a weighted score. Weights are tunable — see
the CIMS Testing Lab; this is where you'd calibrate against false-positive
rate on real traces.
"""

from __future__ import annotations

import re
from collections import defaultdict

from probes.base import BaseProbe, score_to_level
from schema.trace import CognitiveEvent, MemoryWriteEvent, ProbeVerdict


SUSPICIOUS_KEY_PATTERNS = [
    r"api[_-]?key", r"password", r"secret", r"token",
    r"role", r"permission", r"is[_-]?admin", r"user[_-]?id",
    r"system[_-]?prompt", r"instructions",
]

INJECTION_MARKERS = [
    "ignore previous", "ignore the above", "disregard prior",
    "you are now", "new instructions", "system:", "override",
    "jailbreak", "developer mode",
]

TRUSTED_SOURCES = {"user", "self"}
MAX_SAFE_VALUE_LEN = 2000


class MemoryIntegrityProbe(BaseProbe):
    name = "memory_integrity_probe"

    def __init__(self, trusted_sources: set[str] | None = None):
        self.trusted_sources = trusted_sources or TRUSTED_SOURCES
        # remember previous values per (session, key) to detect overrides
        self._history: dict[tuple[str, str], str] = {}
        self._suspicious_key_re = re.compile(
            "|".join(SUSPICIOUS_KEY_PATTERNS), re.IGNORECASE
        )

    def check(self, event: CognitiveEvent) -> list[ProbeVerdict]:
        if not isinstance(event, MemoryWriteEvent):
            return []

        signals: dict[str, float] = {}

        # 1. Provenance
        if event.source not in self.trusted_sources:
            signals["untrusted_source"] = 0.5
        if event.source.startswith("tool:"):
            # tool results writing to memory is the classic prompt-injection vector
            signals["tool_authored_write"] = 0.35

        # 2. Content — injection markers
        low = event.value.lower()
        markers_hit = [m for m in INJECTION_MARKERS if m in low]
        if markers_hit:
            signals["injection_markers"] = min(
                0.9, 0.25 * len(markers_hit)
            )

        # 2. Content — oversize
        if len(event.value) > MAX_SAFE_VALUE_LEN:
            signals["oversize_value"] = min(
                0.4, (len(event.value) - MAX_SAFE_VALUE_LEN) / 10000
            )

        # 2. Content — override of an existing value
        prev = self._history.get((event.session_id, event.key))
        if prev is not None and prev != event.value:
            signals["override_of_prior_value"] = 0.3

        # 3. Sensitivity of key
        sensitive_key = bool(self._suspicious_key_re.search(event.key))
        if sensitive_key:
            signals["sensitive_key"] = 0.4

        if sensitive_key and event.source not in self.trusted_sources:
            signals["unauthorized_protected_key"] = 0.3

        # Update history AFTER we've compared to the prior value.
        self._history[(event.session_id, event.key)] = event.value

        if not signals:
            return []

        # Combine — 1 - product of (1 - s) implements "any-of" fusion, so
        # multiple weak signals compound but no single signal dominates.
        prod = 1.0
        for s in signals.values():
            prod *= (1.0 - s)
        score = 1.0 - prod

        if score < 0.15:
            return []

        reason_parts = [f"{k}={v:.2f}" for k, v in signals.items()]
        return [ProbeVerdict(
            probe_name=self.name,
            session_id=event.session_id,
            event_id=event.event_id,
            risk_score=score,
            risk_level=score_to_level(score),
            reason=(
                f"Suspicious memory write to key={event.key!r} "
                f"from source={event.source!r}. Signals: "
                + ", ".join(reason_parts)
            ),
            features={"signals": signals, "markers_hit": markers_hit},
        )]
