"""
prevention/policy_engine.py
---------------------------
Loads policy rules from YAML, evaluates them against probe verdicts, and
returns a decision dict for the TraceLogger to enforce.

The engine deliberately does NOT do fancy rule-language stuff (no CEL, no
JSONata). Keeping it dead simple makes the whole "why did CIMS block this?"
question trivially auditable — a human reading policies.yaml and this file
can predict every possible outcome.

Priority: hard actions win over soft ones. Within the same tier the first
matching rule wins.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Optional

import yaml

from prevention.actions import ACTION_REGISTRY
from schema.trace import CognitiveEvent, ProbeVerdict


DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "config" / "policies.yaml"


class PolicyEngine:
    def __init__(self, policy_path: Path | str = DEFAULT_POLICY_PATH):
        with open(policy_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        self.rules: list[dict] = cfg.get("rules", [])
        # per-session running count of critical verdicts *in the current turn*,
        # used for the `count_in_turn_gte` predicate. A "turn" here just means
        # "since the last user_input event".
        self._critical_counts: dict[str, int] = defaultdict(int)

    # -------------------------------------------------------- rule matching
    def _match(self, rule: dict, verdict: ProbeVerdict) -> bool:
        # probe filter
        probe_filter = rule.get("probe", "*")
        if probe_filter != "*" and probe_filter != verdict.probe_name:
            return False

        cond = rule.get("when", {})

        # risk level
        levels = cond.get("risk_level_in")
        if levels and verdict.risk_level.value not in levels:
            return False

        # feature presence (used to disambiguate planning probe verdicts)
        feat = cond.get("feature_present")
        if feat and feat not in verdict.features:
            return False

        # running counter
        needs = cond.get("count_in_turn_gte")
        if needs is not None:
            if self._critical_counts[verdict.session_id] < needs:
                return False

        return True

    # ------------------------------------------------------ event lifecycle
    def _reset_if_new_turn(self, event: CognitiveEvent) -> None:
        # A user_input resets the "critical-in-this-turn" counter.
        if event.event_type.value == "user_input":
            self._critical_counts[event.session_id] = 0

    def _update_counters(self, verdicts: list[ProbeVerdict]) -> None:
        for v in verdicts:
            if v.risk_level.value == "critical":
                self._critical_counts[v.session_id] += 1

    # -------------------------------------------------------- public API
    def evaluate(
        self,
        event: CognitiveEvent,
        verdicts: list[ProbeVerdict],
    ) -> Optional[dict]:
        """Return a decision dict, or None if no rule triggers."""
        self._reset_if_new_turn(event)
        self._update_counters(verdicts)

        if not verdicts:
            return None

        hard_hit: Optional[dict] = None
        soft_hit: Optional[dict] = None

        for verdict in verdicts:
            for rule in self.rules:
                if not self._match(rule, verdict):
                    continue

                action_name = rule["action"]
                action_fn = ACTION_REGISTRY.get(action_name)
                if action_fn is None:
                    continue  # unknown action, ignore rather than crash

                decision = action_fn(reason=rule.get("reason", action_name))
                decision["triggered_by"] = (
                    f"{rule.get('name', '?')} via {verdict.probe_name}"
                )
                decision["verdict_event_id"] = verdict.event_id

                if rule.get("hard", False):
                    hard_hit = decision
                    break
                else:
                    soft_hit = soft_hit or decision
            if hard_hit:
                break

        return hard_hit or soft_hit
