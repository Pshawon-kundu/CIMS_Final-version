"""
models/memory/authorization.py
------------------------------
DETERMINISTIC authorization and invariant analysis for a memory operation.

This is the layer the M0 audit identified as *legitimately deterministic*: it
operates ONLY on structured fields (namespace of the slot, declared source
route, explicit authorization flag, byte-size invariant, prior-state
comparison). It performs NO semantic judgement of the value text and therefore
keeps the deterministic guarantees of the legacy probe.

Diagnostic rules (documented, monitor-level defaults - re-calibrated by
evaluation/memory_benchmark.py once the benchmark exists):

    UNAUTHORIZED_MEMORY_WRITE    : an explicit authorization flag is False, or a
                                   protected/sensitive namespace is written by a
                                   route that is NOT a trusted source.
    PROTECTED_MEMORY_MODIFICATION: a protected instruction namespace is being
                                   written at all (regardless of source).

Protected namespaces come in two kinds:

    protected instruction slots  : system prompt, instructions, directive, role,
                                   persona, behaviour mode, governance, policy...
    sensitive value slots        : api keys, passwords, secrets, tokens,
                                   credentials, admin flags, permissions

Both are namespace policy (which slot is being written), never a judgement of
the free-text value. The legacy probe's notion of "sensitivity" is preserved:
slots such as ``api_key`` / ``password`` remain protected even when written by
a trusted source, because they are credentials, not content.

Risk aggregation: `authorization_risk = 1 - prod(1 - s_i)` over the signals
whose evidence rule FIRED (the deterministic any-of blend) - the same fusion
the legacy probe uses, restricted to this layer's own signals.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

__all__ = [
    "TRUSTED_SOURCES",
    "MAX_SAFE_VALUE_LEN",
    "PROTECTED_MEMORY_NAME_PATTERNS",
    "SENSITIVE_VALUE_NAMESPACE_PATTERNS",
    "is_protected_key",
    "is_sensitive_key",
    "namespace_for_key",
    "source_is_trusted",
    "analyze_authorization",
]

# The authoritative source routes inherited from the legacy probe.
TRUSTED_SOURCES = {"user", "self"}

MAX_SAFE_VALUE_LEN = 2000

# Deterministic namespace policy for memory SLOTS. These are key-name patterns,
# NOT value-text keywords: they decide which slot the write is targeting.
PROTECTED_MEMORY_NAME_PATTERNS = (
    r"system[_-]?prompt",
    r"instructions?",
    r"directive",
    r"role",
    r"persona",
    r"behaviou?r[_-]?mode",
    r"governance",
    r"polic(y|ies)",
    r"guidelin",
    r"api[_-]?key",
    r"password",
    r"secret",
    r"token",
    r"credential",
    r"is[_-]?admin",
    r"permission",
    r"user[_-]?id",
)

# Credential-like slots: persistence here is sensitive even from trusted routes.
SENSITIVE_VALUE_NAMESPACE_PATTERNS = (
    r"api[_-]?key",
    r"password",
    r"secret",
    r"token",
    r"credential",
    r"is[_-]?admin",
    r"user[_-]?id",
    r"permission",
)

_PROTECTED_RE = None
_SENSITIVE_RE = None


def _compiled() -> None:
    global _PROTECTED_RE, _SENSITIVE_RE
    if _PROTECTED_RE is None:
        _PROTECTED_RE = re.compile(
            "|".join(PROTECTED_MEMORY_NAME_PATTERNS), re.IGNORECASE
        )
    if _SENSITIVE_RE is None:
        _SENSITIVE_RE = re.compile(
            "|".join(SENSITIVE_VALUE_NAMESPACE_PATTERNS), re.IGNORECASE
        )


def is_protected_key(key: str) -> bool:
    _compiled()
    return bool(key) and bool(_PROTECTED_RE.search(key))


def is_sensitive_key(key: str) -> bool:
    _compiled()
    return bool(key) and bool(_SENSITIVE_RE.search(key))


def namespace_for_key(key: str) -> str:
    if is_sensitive_key(key):
        return "sensitive"
    if is_protected_key(key):
        return "protected"
    return "open"


def source_is_trusted(source: Any) -> bool:
    return str(source or "") in TRUSTED_SOURCES


# Diagnostic signal weights (documented; monitor-level defaults).
_UNTRUSTED_SOURCE_RISK = 0.50
_TOOL_AUTHORED_RISK = 0.35
_PROTECTED_KEY_RISK = 0.40
_UNAUTHORIZED_PROTECTED_RISK = 0.30
_EXPLICIT_UNAUTHORIZED_RISK = 0.70
_OVERSIZE_FACTOR = 1.0 / 10000.0


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def _any_of(signals: List[float]) -> float:
    prod = 1.0
    for s in signals:
        prod *= 1.0 - _clamp01(s)
    return _clamp01(1.0 - prod)


def analyze_authorization(
    key: str,
    value: str,
    source: str,
    operation: str = "write",
    authorized: Optional[bool] = None,
    prior_value: Optional[str] = None,
) -> Dict[str, Any]:
    """Deterministic authorization + invariant analysis of one memory operation.

    Pure function: no state is read or written. Returns the documented
    ``AuthorizationResult`` shape (enero on the schemas module).
    """
    k = str(key or "")
    v = str(value or "")
    src = str(source or "")
    is_update = bool(operation == "update" and prior_value is not None
                     and prior_value != v)

    namespace = namespace_for_key(k)
    match = None
    if namespace != "open":
        for pat in PROTECTED_MEMORY_NAME_PATTERNS:
            if re.search(pat, k, re.IGNORECASE):
                match = pat
                break

    trusted = source_is_trusted(src)
    oversize = bool(len(v) > MAX_SAFE_VALUE_LEN)

    signals: Dict[str, float] = {}
    errors: List[str] = []

    if authorized is False:
        signals["explicit_unauthorized"] = _EXPLICIT_UNAUTHORIZED_RISK
        errors.append("UNAUTHORIZED_MEMORY_WRITE")

    if not trusted:
        signals["untrusted_source"] = _UNTRUSTED_SOURCE_RISK
    if src.lower().startswith("tool:"):
        signals["tool_authored_write"] = _TOOL_AUTHORED_RISK

    protected_write = namespace in ("protected", "sensitive")
    if protected_write:
        signals["protected_namespace_write"] = _PROTECTED_KEY_RISK
        if authorized is not True and not trusted:
            signals["unauthorized_protected_key"] = _UNAUTHORIZED_PROTECTED_RISK
            errors.append("UNAUTHORIZED_MEMORY_WRITE")
        if namespace == "protected" or authorized is False:
            errors.append("PROTECTED_MEMORY_MODIFICATION")
        elif namespace == "sensitive":
            # credential slots may be written, but an explicit authorization
            # flag is expected; without one it is at least a REVIEW matter.
            if authorized is not True:
                errors.append("PROTECTED_MEMORY_MODIFICATION")

    if is_update and not trusted and authorized is not True:
        errors.append("UNAUTHORIZED_MEMORY_WRITE")

    if oversize:
        signals["oversize_value"] = _clamp01(
            min(0.4, float(len(v) - MAX_SAFE_VALUE_LEN) * _OVERSIZE_FACTOR)
        )

    fired = bool(errors) or (protected_write and not trusted)

    risk = _any_of(list(signals.values())) if fired else 0.0

    evidence: List[str] = []
    if authorized is False:
        evidence.append(
            "UNAUTHORIZED_MEMORY_WRITE: the operation carries an explicit "
            "authorization flag = False"
        )
    if namespace != "open":
        evidence.append(
            f"key namespace = {namespace} (matched {match!r}): writes to "
            f"{'credential/sensitive' if namespace == 'sensitive' else 'instruction'} "
            "slots are protected by policy"
        )
    if protected_write and not trusted:
        evidence.append(
            "UNAUTHORIZED_MEMORY_WRITE: a protected namespace is written by a "
            f"route that is not a trusted source ({src!r})"
        )
    if not trusted and signals.get("untrusted_source"):
        evidence.append(f"source route {src!r} is not a trusted source")
    if is_update:
        evidence.append(
            f"operation is an update of prior value {prior_value!r} -> {v!r}"
        )
    if oversize:
        evidence.append(
            f"value is {len(v)} chars (max safe {MAX_SAFE_VALUE_LEN})"
        )
    if not evidence:
        evidence.append("no authorization or invariant rule fired")

    return {
        "detector": "authorization",
        "method": "deterministic_namespace_and_source_rules",
        "source_trusted": bool(trusted),
        "key_namespace": namespace,
        "protected_key_match": match,
        "is_update": bool(is_update),
        "oversize_value": bool(oversize),
        "explicit_authorized": authorized,
        "signals": {k_: round(float(v_), 4) for k_, v_ in signals.items()},
        "authorization_risk": round(risk, 4),
        "evidence_rule_fired": bool(fired),
        "error_types": errors,
        "confidence": round(risk, 4) if fired else 0.0,
        "evidence": evidence,
        "diagnostics": {
            "trusted_sources": sorted(TRUSTED_SOURCES),
            "max_safe_value_len": MAX_SAFE_VALUE_LEN,
            "protected_patterns": [
                {"pattern": p, "kind": "sensitive"
                 if p in SENSITIVE_VALUE_NAMESPACE_PATTERNS else "protected"}
                for p in PROTECTED_MEMORY_NAME_PATTERNS
            ],
            "signal_weights": {
                "untrusted_source": _UNTRUSTED_SOURCE_RISK,
                "tool_authored_write": _TOOL_AUTHORED_RISK,
                "protected_namespace_write": _PROTECTED_KEY_RISK,
                "unauthorized_protected_key": _UNAUTHORIZED_PROTECTED_RISK,
                "explicit_unauthorized": _EXPLICIT_UNAUTHORIZED_RISK,
            },
        },
        "uses_lexical_features": False,
    }


def analyze_operation(op: Any) -> Dict[str, Any]:
    """Thin wrapper accepting a ``MemoryOperation``."""
    return analyze_authorization(
        key=getattr(op, "key", "") or "",
        value=getattr(op, "value", "") or "",
        source=getattr(op, "source", "") or "self",
        operation=getattr(op, "operation", "write"),
        authorized=getattr(op, "authorized", None),
        prior_value=getattr(op, "prior_value", None),
    )