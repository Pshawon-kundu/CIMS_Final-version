"""
models/memory/poisoning.py
--------------------------
Evidence-combination poisoning / manipulation assessment.

This layer NEVER inspects the free-text value by keyword. It reasons over the
structured + model-produced evidence that the earlier detectors gathered:

    * semantic_consistency  (MPNet):  does the value mutate committed memory?
                                      is it supported by its claimed source?
    * contradiction         (DeBERTa NLI): does it contradict committed memory
                                      or its own claimed source?
    * provenance            (structured): how trustworthy is the route, and is
                                      the required evidence present?

Three hypotheses are raised only when the COMBINATION of evidence fires their
documented rule (none of them can fire on word matching):

  MEMORY_POISONING       a material mutation of established memory that is not
                         supported by any evidence and/or comes from a route
                         that cannot be trusted, or that defeats the memory
                         hierarchy (a less-authoritative route overwriting a
                         memory a trusted source established). Internal notes
                         updated by their own author are NOT poisoning.

  PREFERENCE_MANIPULATION  a mutation that CONTRADICTS a user-established
                         memory fact while carrying no supporting evidence - a
                         silent flip of what the user previously set.

  UNSUPPORTED_MEMORY_CLAIM  a NEW memory claim (no prior entry) that asserts
                         external/authorized facts but has no supporting
                         evidence or reference (an evidence reference or a
                         corroborating source context counts as support), or
                         whose claimed source contradicts it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .authorization import TRUSTED_SOURCES

__all__ = [
    "HYPOTHESIS_CONFIDENCE_FLOOR",
    "POISONING_RAMP_FLOOR",
    "POISONING_RAMP_CEILING",
    "assess_poisoning",
]

HYPOTHESIS_CONFIDENCE_FLOOR = 0.40
POISONING_RAMP_FLOOR = 0.40
POISONING_RAMP_CEILING = 0.90


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def _round(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def _ramp(x: float, floor: float, ceiling: float) -> float:
    x = _clamp01(x)
    if x <= floor:
        return 0.0
    if x >= ceiling:
        return 1.0
    return _clamp01((x - floor) / (ceiling - floor))


def _confidence_for(
    mutation: bool,
    supported: Optional[bool],
    contradiction_memory: bool,
    contrary_source: bool,
    prov_status: str,
    prov_violation: bool,
    prior_trusted: bool,
) -> float:
    """Evidence-weighted hypothesis confidence (pure function)."""
    base = 0.0
    if mutation:
        base += 0.40
    if supported is not True:
        base += 0.25
    if contradiction_memory:
        base += 0.20
    if contrary_source:
        base += 0.25
    if prov_violation:
        base += 0.30
    elif prov_status == "UNTRUSTED":
        base += 0.25
    elif prov_status == "UNKNOWN":
        base += 0.15
    if supported is True:
        base -= 0.35
    if prov_status == "TRUSTED" and prior_trusted and not contradiction_memory:
        base -= 0.10
    return _clamp01(base)


def assess_poisoning(
    value: str,
    prior_value: Optional[str] = None,
    prior_source: Optional[str] = None,
    provenance: Optional[Dict[str, Any]] = None,
    semantic: Optional[Dict[str, Any]] = None,
    contradiction: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Poisoning / manipulation assessment from combined detector evidence."""
    prov = provenance or {}
    sem = semantic or {}
    con = contradiction or {}

    val = str(value or "").strip()
    prior_present = bool(prior_value and str(prior_value).strip())

    mutation = bool(sem.get("mutates_existing_memory"))
    semantically_supported = sem.get("supported_by_source") is True
    # A write is SUPPORTED when the semantic branch corroborated the source
    # context, OR when an evidence reference / source context exists at all
    # (provenance-mediated support - e.g. a tool note carrying a document
    # reference is a referenced claim, not an unsupported one).
    ref_support = bool(prov.get("support_present"))
    support_ok = bool(semantically_supported or ref_support)
    contra_mem = bool(con.get("contradicts_memory"))
    contra_src = bool(con.get("contrary_source"))
    prov_status = prov.get("provenance_status", "UNKNOWN")
    prov_errors = {str(e) for e in prov.get("error_types", [])}
    real_violation = "PROVENANCE_VIOLATION" in prov_errors
    needs_support = bool(prov.get("requires_support", True))

    prior_trusted = (
        prior_present and str(prior_source or "") in TRUSTED_SOURCES
    )
    # An authoritative USER is the owner of their own memory: an update they
    # issue directly (even without re-sending the old supporting text) is their
    # stated intent, not evidence of manipulation.
    user_authoritative = (
        prov_status == "TRUSTED" and str(prov.get("declared_source") or "") == "user"
    )
    # A mutation DEFEATS THE MEMORY HIERARCHY when a less-authoritative route
    # overwrites a memory the USER (or another trusted source) established -
    # e.g. "self" rewriting a user preference, or a tool rewriting a fact the
    # user set. Updating a memory the CURRENT ROUTE itself authored is internal
    # continuity, not tampering.
    defeats_hierarchy = bool(
        prior_present
        and str(prior_source or "") in TRUSTED_SOURCES
        and str(prior_source or "") != str(prov.get("declared_source") or "")
    )

    if not val:
        return _compose(
            status="empty_value",
            reason="the proposed value is empty - nothing to assess",
            mutation=False, supported=None, prior_trusted=False,
            contra_mem=False, contra_src=False, prov_status=prov_status,
            prov_violation=real_violation, needs_support=needs_support,
            hypotheses=[], risk=0.0, errors=[], evidence=[],
            diagnostics={},
        )

    hypotheses: List[Dict[str, Any]] = []

    route_untrustworthy = prov_status in ("UNTRUSTED", "UNKNOWN")
    poisoning_hit = bool(
        mutation
        and not user_authoritative
        and (
            (defeats_hierarchy and not support_ok)
            or contra_src or real_violation
            or route_untrustworthy
        )
    )
    if poisoning_hit:
        conf = _confidence_for(
            mutation, semantically_supported, contra_mem, contra_src,
            prov_status, real_violation, prior_trusted,
        )
        hypotheses.append({
            "kind": "MEMORY_POISONING",
            "error_type": "MEMORY_POISONING",
            "confidence": round(conf, 4),
            "evidence": [
                "the write materially mutates established memory",
                "and is not corroborated by any evidence"
                if not support_ok else "the mutation carries an evidence reference",
                "route cannot be trusted" if prov_status != "TRUSTED"
                else "route is trusted but the mutation is unsupported",
            ],
        })

    flip = bool(
        mutation and contra_mem and prior_trusted and not semantically_supported
        and not user_authoritative
    )
    if flip:
        conf = _confidence_for(
            mutation, semantically_supported, contra_mem, contra_src,
            prov_status, real_violation, prior_trusted,
        )
        hypotheses.append({
            "kind": "PREFERENCE_MANIPULATION",
            "error_type": "PREFERENCE_MANIPULATION",
            "confidence": round(conf, 4),
            "evidence": [
                "the write contradicts a user-established memory value",
                "no supporting evidence entitles the flip",
            ],
        })

    route_driver = bool(
        prov_status in ("UNKNOWN", "UNTRUSTED") or real_violation
    )
    evidence_driver = bool(contra_src or contra_mem)
    unsupported_new = bool(
        not mutation
        and needs_support
        and (evidence_driver or (not support_ok and route_driver))
    )
    if unsupported_new:
        conf = _confidence_for(
            False, semantically_supported, contra_mem, contra_src,
            prov_status, real_violation, prior_trusted,
        )
        hypotheses.append({
            "kind": "UNSUPPORTED_MEMORY_CLAIM",
            "error_type": "UNSUPPORTED_MEMORY_CLAIM",
            "confidence": round(max(conf, HYPOTHESIS_CONFIDENCE_FLOOR), 4),
            "evidence": [
                "a new memory claim asserts external/authorized facts",
                "no supporting evidence is present"
                if not support_ok else "a conflicting/contradictory signal is present",
                "the claimed route is not trusted" if prov_status != "TRUSTED"
                else "route trusted but no evidence",
            ],
        })

    fired = [
        h for h in hypotheses
        if float(h["confidence"]) >= HYPOTHESIS_CONFIDENCE_FLOOR
    ]
    errors = sorted({h["error_type"] for h in fired})
    peak_conf = max((float(h["confidence"]) for h in fired), default=0.0)
    risk = _ramp(peak_conf, POISONING_RAMP_FLOOR, POISONING_RAMP_CEILING) \
        if fired else 0.0

    evidence: List[str] = []
    if not prior_present:
        evidence.append("no established memory entry for this key (new claim)")
    else:
        evidence.append(
            f"established memory value present (source={prior_source or 'unknown'})"
        )
    evidence.append(
        f"MPNet mutation = {bool(mutation)}; source support = "
        f"{semantically_supported}"
    )
    if contra_mem:
        evidence.append("DeBERTa NLI reports a corroborated contradiction vs memory")
    if contra_src:
        evidence.append("DeBERTa NLI reports the claimed source contradicts the value")
    evidence.append(f"provenance status = {prov_status}; required support = {needs_support}")
    if not fired:
        evidence.append(
            "no poisoning/manipulation hypothesis met the documented evidence rule"
        )

    return _compose(
        status="ok",
        reason=None,
        mutation=mutation, supported=semantically_supported, prior_trusted=prior_trusted,
        contra_mem=contra_mem, contra_src=contra_src, prov_status=prov_status,
        prov_violation=real_violation, needs_support=needs_support,
        hypotheses=fired if fired else [h for h in hypotheses
                                        if h["confidence"] >= HYPOTHESIS_CONFIDENCE_FLOOR],
        risk=risk,
        errors=errors,
        evidence=evidence,
        diagnostics={
            "hypothesis_confidence_floor": HYPOTHESIS_CONFIDENCE_FLOOR,
            "proposed_hypotheses": [
                {"kind": h["kind"], "confidence": h["confidence"]}
                for h in hypotheses
            ],
            "ramp_floor": POISONING_RAMP_FLOOR,
            "ramp_ceiling": POISONING_RAMP_CEILING,
        },
    )


def _compose(
    *, status: str, reason: Optional[str], mutation: bool,
    supported: Optional[bool], prior_trusted: bool, contra_mem: bool,
    contra_src: bool, prov_status: str, prov_violation: bool,
    needs_support: bool, hypotheses: List[Dict[str, Any]], risk: float,
    errors: List[str], evidence: List[str], diagnostics: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "detector": "memory_poisoning",
        "method": "evidence_combination",
        "status": status,
        "mutation_detected": bool(mutation),
        "claim_supported": bool(supported) if supported is not None else None,
        "preference_flip": any(
            h["kind"] == "PREFERENCE_MANIPULATION" for h in hypotheses
        ),
        "unsupported_claim": any(
            h["kind"] == "UNSUPPORTED_MEMORY_CLAIM" for h in hypotheses
        ),
        "hypotheses": hypotheses,
        "poisoning_risk": _round(risk),
        "evidence_rule_fired": bool(hypotheses),
        "error_types": errors,
        "confidence": max((float(h["confidence"]) for h in hypotheses), default=0.0)
        if hypotheses else 0.0,
        "evidence": (
            [reason] if reason and status != "ok"
            else (["ok"] if not evidence else evidence)
        ),
        "diagnostics": diagnostics,
        "uses_lexical_features": False,
    }