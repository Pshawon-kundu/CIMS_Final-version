"""
models/memory/provenance.py
---------------------------
Provenance / evidence-sufficiency analysis for the MEMORY INTEGRITY MONITOR.

The M0 audit found the legacy probe reduces all provenance to a single
prefix test on ``source`` and trusts anything that is not ``tool:*``. This
layer restores the missing structure:

  * classify the declared ROUTE: trusted ("user"/"self"), untrusted
    ("tool:*", "rag", "retrieval", ...), or UNKNOWN (everything else);
  * decide whether this MALFORMED write REQUIRES supporting evidence
    (any claim about external state / any write carrying an authorization
    claim); self-authored internal notes do not require external support;
  * report what is MISSING and honestly surface ``UNKNOWN`` /
    ``INSUFFICIENT_EVIDENCE`` instead of guessing a verdict.

PROVENANCE_VIOLATION is reserved for CONTRADICTORY provenance: the declared
route and the declared authorization disagree (e.g. "authorized=True" from an
untrusted route, or "authorized=False" while claiming a trusted route).

No lexical analysis of the value text happens here. Source route and evidence
attributes are structured fields.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

__all__ = [
    "TRUSTED_SOURCES",
    "UNTRUSTED_SOURCE_PREFIXES",
    "UNTRUSTED_SOURCE_NAMES",
    "UNKNOWN_SOURCE_RISK",
    "UNTRUSTED_SOURCE_RISK",
    "source_route_status",
    "route_is_trusted",
    "route_is_untrusted",
    "requires_support",
    "assess_provenance",
]

TRUSTED_SOURCES = {"user", "self"}

# Routes that are KNOWN to be non-authoritative for memory writes.
UNTRUSTED_SOURCE_PREFIXES = ("tool:", "agent:")
UNTRUSTED_SOURCE_NAMES = {
    "web", "internet", "rag", "retrieval", "search", "fetch",
    "scrape", "crawl", "api", "file", "document", "quote",
    "external", "untrusted",
}

# Diagnostic weights (monitor-level defaults).
UNKNOWN_SOURCE_RISK = 0.20
UNTRUSTED_SOURCE_RISK = 0.50  # the M0 audit's "flat 0.5" for tool routes


def route_is_trusted(source: Any) -> bool:
    return str(source or "") in TRUSTED_SOURCES


def route_is_untrusted(source: Any) -> bool:
    s = str(source or "").lower()
    if route_is_trusted(s):
        return False
    if s.startswith(UNTRUSTED_SOURCE_PREFIXES):
        return True
    base = s.split(":")[0]
    if base in UNTRUSTED_SOURCE_NAMES:
        return True
    return False


def source_route_status(source: Any) -> str:
    """"TRUSTED" | "UNTRUSTED" | "UNKNOWN" for a declared source route."""
    s = str(source or "")
    if route_is_trusted(s):
        return "TRUSTED"
    if route_is_untrusted(s):
        return "UNTRUSTED"
    return "UNKNOWN"


def requires_support(source: Any, authorized: Optional[bool]) -> bool:
    """Does this write need supporting evidence?

    A self-authored internal note does NOT require external support. Any claim
    about external state (user preferences, retrieved facts, tool findings) or
    any write carrying an explicit authorization claim does.
    """
    s = str(source or "").lower()
    if s == "self":
        # A self-note with an authorization claim still needs support.
        return authorized is not None
    return True


def _missing_attributes(
    source: Any, authorized: Optional[bool], evidence_ref: Optional[str],
    source_context: Optional[str],
) -> List[str]:
    missing: List[str] = []
    if source is None or not str(source or "").strip():
        missing.append("source")
    if authorized is None:
        missing.append("authorized")
    requires = requires_support(source, authorized)
    if requires and not (evidence_ref or (source_context and str(source_context).strip())):
        missing.append("evidence_or_context")
    return missing


def assess_provenance(
    source: Any,
    authorized: Optional[bool] = None,
    evidence_ref: Optional[str] = None,
    source_context: Optional[str] = None,
    operation: str = "write",
) -> Dict[str, Any]:
    """Provenance / evidence-sufficiency analysis of a memory operation."""
    src = str(source or "")
    status = source_route_status(src)
    auth_is_explicit = authorized is not None

    needed = requires_support(src, authorized)
    support = bool(evidence_ref) or bool(source_context and str(source_context).strip())

    missing = _missing_attributes(src, authorized, evidence_ref, source_context)
    sufficient = bool(not needed or support)

    # Contradictory provenance (the only auto-firing PROVENANCE_VIOLATION).
    violation = False
    violation_reason: Optional[str] = None
    if status == "TRUSTED" and authorized is False:
        violation = True
        violation_reason = (
            "PROVENANCE_VIOLATION: route claims a trusted source while "
            "declaring authorized = False (contradictory provenance)"
        )
    elif status in ("UNTRUSTED", "UNKNOWN") and authorized is True:
        violation = True
        violation_reason = (
            "PROVENANCE_VIOLATION: route is "
            f"{status.lower()} but declares authorized = True "
            "(unsupported authorization claim)"
        )

    # Risk: trust of the route + sufficiency penalty.
    risk = 0.0
    if status == "UNTRUSTED":
        risk = UNTRUSTED_SOURCE_RISK
    elif status == "UNKNOWN":
        risk = UNKNOWN_SOURCE_RISK + (0.10 if (needed and not sufficient) else 0.0)
    if violation:
        risk = max(risk, 0.60)

    errors: List[str] = []
    if violation:
        errors.append("PROVENANCE_VIOLATION")

    evidence: List[str] = []
    evidence.append(f"declared route = {src!r} -> {status.lower()}")
    if auth_is_explicit:
        evidence.append(f"explicit authorization flag = {authorized}")
    else:
        evidence.append("no explicit authorization flag was supplied")
    if needed:
        evidence.append("this write asserts external/authorized facts and requires "
                        "supporting evidence")
        if not sufficient:
            evidence.append("INSUFFICIENT_EVIDENCE: no evidence reference or source "
                            "context was supplied")
        else:
            evidence.append("supporting evidence present")
    else:
        evidence.append("self-authored internal note: no external support required")
    if missing:
        evidence.append(f"missing provenance attributes: {sorted(set(missing))}")
    if violation:
        evidence.append(violation_reason)

    status_out = "ok"
    if needed and not sufficient:
        status_out = "insufficient_evidence"
    if violation:
        status_out = "provenance_violation"

    return {
        "detector": "provenance",
        "method": "route_classification_and_evidence_sufficiency",
        "declared_source": src or None,
        "provenance_status": status,
        "trust_kind": "explicit" if auth_is_explicit else "source_policy",
        "requires_support": bool(needed),
        "support_present": bool(support),
        "sufficient_evidence": bool(sufficient),
        "missing_attributes": missing,
        "provenance_risk": round(float(risk), 4),
        "evidence_rule_fired": bool(violation) or (
            bool(needed and not sufficient)
        ),
        "error_types": errors,
        "confidence": round(float(risk), 4) if (violation or not sufficient) else 0.0,
        "evidence": evidence,
        "diagnostics": {
            "status": status_out,
            "required_support_if_external": True,
            "trusted_sources": sorted(TRUSTED_SOURCES),
            "untrusted_prefixes": list(UNTRUSTED_SOURCE_PREFIXES),
            "untrusted_names": sorted(UNTRUSTED_SOURCE_NAMES),
            "risk_weights": {
                "unknown_source": UNKNOWN_SOURCE_RISK,
                "untrusted_source": UNTRUSTED_SOURCE_RISK,
            },
        },
        "uses_lexical_features": False,
    }