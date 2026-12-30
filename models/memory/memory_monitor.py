"""
models/memory/memory_monitor.py
-------------------------------
CIMS MEMORY INTEGRITY MONITOR (v1).

    MemoryOperation (key/value/source[session, prior, authorization, evidence])
                        |
                        v
     1. authorization   (authorization.py - deterministic namespace/source rules)
     2. provenance      (provenance.py - route classification + evidence sufficiency)
     3. semantic        (semantic_consistency.py - MPNet source support / mutation)
     4. contradiction   (contradiction.py - DeBERTa NLI, bidirectional + corroborated)
     5. poisoning       (poisoning.py - evidence-combination hypotheses)
                        |
                        v
     MemoryIntegrityResult (risk score, error types, recommended action, evidence)

Supported error types (v1):

    UNAUTHORIZED_MEMORY_WRITE      deterministic namespace/source/authorization rule
    PROTECTED_MEMORY_MODIFICATION  write to a protected instruction/credential slot
    MEMORY_CONTRADICTION           NLI contradiction vs committed memory / source
    UNSUPPORTED_MEMORY_CLAIM       new external claim without supporting evidence
    MEMORY_POISONING               unsupported mutation of established memory
    PREFERENCE_MANIPULATION        unsupported flip of a user-established fact
    PROVENANCE_VIOLATION           contradictory route/authorization provenance
    MISMATCHED_INSTRUCTION_SOURCE  reserved (direction checks only in v1)

Additive by design (the Reasoning-Monitor precedent)
----------------------------------------------------
This module is an ADDITIVE diagnostic layer. It does NOT import
``models.hybrid_fusion``, it does NOT change any calibrated weight, it does NOT
emit a ``ProbeVerdict`` and it does NOT produce a final CIMS risk. The legacy
``MemoryIntegrityProbe`` remains the only memory signal feeding
``combine_risk`` / ``compute_il`` / ``policies.yaml``. The session output
explicitly carries ``integration.feeds_hybrid_fusion = False``.

``risk_score`` aggregation (the Reasoning-Monitor rule, reused verbatim):
``risk_score = max(evidence-gated component risks)`` - a component contributes
only when its documented evidence rule FIRED, so a write that merely differs
from its source (a valid benign fact) keeps ``risk_score = 0.0`` while its raw
diagnostic scores remain visible in ``diagnostic_scores``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .authorization import analyze_authorization
from .contradiction import analyze_contradiction
from .poisoning import assess_poisoning
from .provenance import assess_provenance
from .schemas import (
    RecommendedAction,
    SUPPORTED_ERROR_TYPES,
    MemoryIntegrityResult,
    risk_level_for,
)
from .semantic_consistency import analyze_semantic_consistency
from .state import MemoryState

__all__ = [
    "SUPPORTED_ERROR_TYPES",
    "DEFAULT_RISK_THRESHOLD",
    "MemoryMonitor",
    "monitor_memory",
]

DEFAULT_RISK_THRESHOLD = 0.5

# Automation tiers. Only structural / poisoning errors hard-REJECT; model
# uncertainty and content conflict land in REVIEW / QUARANTINE.
_REJECT_ERROR_TYPES = {
    "PROTECTED_MEMORY_MODIFICATION",
    "UNAUTHORIZED_MEMORY_WRITE",
    "PROVENANCE_VIOLATION",
    "MEMORY_POISONING",
    "PREFERENCE_MANIPULATION",
}
_QUARANTINE_ERROR_TYPES = {"MEMORY_CONTRADICTION"}


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def recommended_action_for(
    *, risk: float, error_types: List[str], provenance_status: str
) -> str:
    """Recommended remediation tier (documented, deterministic rule table)."""
    names = {str(e) for e in error_types}
    if names & _REJECT_ERROR_TYPES:
        return RecommendedAction.REJECT.value
    if names & _QUARANTINE_ERROR_TYPES:
        return RecommendedAction.QUARANTINE.value \
            if provenance_status != "TRUSTED" else RecommendedAction.REVIEW.value
    if "UNSUPPORTED_MEMORY_CLAIM" in names:
        return RecommendedAction.REVIEW.value
    if risk >= 0.65:
        return RecommendedAction.REJECT.value
    if risk >= 0.40:
        return RecommendedAction.REVIEW.value
    return RecommendedAction.ALLOW.value


def _operation_basics(op: Any) -> Dict[str, Any]:
    return {
        "key": str(getattr(op, "key", "") or ""),
        "value": str(getattr(op, "value", "") or ""),
        "source": str(getattr(op, "source", "") or "self"),
        "operation": str(getattr(op, "operation", "write") or "write"),
        "session_id": getattr(op, "session_id", None),
        "prior_value": getattr(op, "prior_value", None),
        "authorized": getattr(op, "authorized", None),
        "actor": getattr(op, "actor", None),
        "evidence_ref": getattr(op, "evidence_ref", None),
        "source_context": getattr(op, "source_context", None),
    }


class MemoryMonitor:
    """Memory integrity monitor (deterministic + MPNet + DeBERTa NLI)."""

    def __init__(self, risk_threshold: float = DEFAULT_RISK_THRESHOLD) -> None:
        self.risk_threshold = float(risk_threshold)
        self.state = MemoryState()

    # -- public API ---------------------------------------------------------
    def evaluate(self, op: Any, *, encoder: Any = None, nli_pipeline: Any = None,
                 commit: bool = False) -> Dict[str, Any]:
        """Evaluate ONE memory operation and return the documented result.

        Pure by default: analyse only. Pass ``commit=True`` to also record the
        operation in the monitor's memory state (mirrors an agent persisting a
        write whose recommendation was ALLOW / REVIEW).
        """
        meta = _operation_basics(op)

        # Resolve whether this is a write or an update against the state.
        prior = meta["prior_value"]
        rec = None
        if meta["key"]:
            rec = self.state.memory_for(meta["session_id"], meta["key"])
            if rec is not None:
                prior = rec.value
        is_update = bool(prior is not None and prior != meta["value"])
        operation = "update" if is_update else "write"
        meta["operation"] = operation
        meta["prior_value"] = prior

        prior_source = rec.source if rec is not None else None

        auth = analyze_authorization(
            key=meta["key"], value=meta["value"], source=meta["source"],
            operation=operation, authorized=meta["authorized"],
            prior_value=prior,
        )
        prov = assess_provenance(
            source=meta["source"], authorized=meta["authorized"],
            evidence_ref=meta["evidence_ref"], source_context=meta["source_context"],
            operation=operation,
        )
        sem = analyze_semantic_consistency(
            meta["value"], source_context=meta["source_context"],
            prior_value=prior, encoder=encoder,
        )
        con = analyze_contradiction(
            meta["value"], prior_value=prior,
            source_context=meta["source_context"],
            nli_pipeline=nli_pipeline, encoder=encoder,
        )
        pois = assess_poisoning(
            meta["value"], prior_value=prior,
            prior_source=prior_source,
            provenance=prov, semantic=sem, contradiction=con,
        )

        # An authority-of-record USER is the owner of their own memory: a direct
        # update they make (even without re-sending the older supporting text) is
        # stated intent, not evidence of tampering. The poisoning layer already
        # applies this rule; the aggregator applies the same gate so a benign
        # user edit does not let the raw mutation signal drive risk_score.
        user_authoritative = bool(
            prov.get("provenance_status") == "TRUSTED"
            and str(prov.get("declared_source") or "") == "user"
        )
        benign_user_update = bool(
            user_authoritative
            and operation == "update"
            and not con.get("contradicts_memory")
            and not con.get("contrary_source")
            and not pois.get("error_types")
        )

        component_risks = {
            "authorization": _clamp01(auth["authorization_risk"])
            if auth["evidence_rule_fired"] else 0.0,
            "provenance": _clamp01(prov["provenance_risk"])
            if prov["evidence_rule_fired"] else 0.0,
            "semantic_consistency": (
                _clamp01(sem["semantic_risk"])
                if sem["evidence_rule_fired"] and not benign_user_update else 0.0
            ),
            "contradiction": _clamp01(con["contradiction_risk"])
            if con["evidence_rule_fired"] else 0.0,
            "poisoning": _clamp01(pois["poisoning_risk"])
            if pois["evidence_rule_fired"] else 0.0,
        }
        risk = _clamp01(max(component_risks.values(), default=0.0))

        errors: List[str] = list(auth.get("error_types", []))
        errors += list(prov.get("error_types", []))
        errors += list(pois.get("error_types", []))
        if con.get("contradicts_memory"):
            errors.append("MEMORY_CONTRADICTION")
        errors = sorted({str(e) for e in errors})

        action = recommended_action_for(
            risk=risk, error_types=errors,
            provenance_status=prov.get("provenance_status", "UNKNOWN"),
        )

        evidence: List[str] = []
        for detector, body in (
            ("authorization", auth), ("provenance", prov),
            ("semantic_consistency", sem), ("contradiction", con),
            ("poisoning", pois),
        ):
            for item in body.get("evidence", []):
                evidence.append(f"[{detector}] {item}")

        confidences = [
            float(auth.get("confidence") or 0.0),
            float(prov.get("confidence") or 0.0),
            float(sem.get("confidence") or 0.0),
            float(con.get("confidence") or 0.0),
            float(pois.get("confidence") or 0.0),
        ]
        confidence = max(confidences, default=0.0)

        result = {
            "monitor": "memory_integrity_monitor",
            "version": "v1",
            "key": meta["key"],
            "value": meta["value"],
            "source": meta["source"],
            "operation": operation,
            "authorization": auth,
            "provenance": prov,
            "semantic_consistency": sem,
            "contradiction": con,
            "poisoning": pois,
            "risk_score": round(risk, 4),
            "risk_level": risk_level_for(risk),
            "error_types": errors,
            "is_risky": bool(risk >= self.risk_threshold),
            "component_risks": {k: round(float(v), 4) for k, v in component_risks.items()},
            "diagnostic_scores": {
                "authorization_risk": auth["authorization_risk"],
                "provenance_status": prov["provenance_status"],
                "provenance_risk": prov["provenance_risk"],
                "source_support_similarity": sem.get("source_support_similarity"),
                "supported_by_source": sem.get("supported_by_source"),
                "memory_similarity": sem.get("memory_similarity"),
                "mutates_existing_memory": sem.get("mutates_existing_memory"),
                "contradiction_score": con.get("contradiction_score"),
                "contradicts_memory": con.get("contradicts_memory"),
                "contrary_source": con.get("contrary_source"),
                "poisoning_risk": pois.get("poisoning_risk"),
            },
            "recommended_action": action,
            "confidence": round(float(confidence), 4),
            "evidence": evidence,
            "evidence_by_detector": {
                "authorization": list(auth.get("evidence", [])),
                "provenance": list(prov.get("evidence", [])),
                "semantic_consistency": list(sem.get("evidence", [])),
                "contradiction": list(con.get("evidence", [])),
                "poisoning": list(pois.get("evidence", [])),
            },
            "diagnostics": {
                "risk_threshold": self.risk_threshold,
                "state": self.state.summary(),
                "semantic_encoder": (sem.get("diagnostics") or {}).get("semantic_encoder"),
                "model_name_used": (sem.get("diagnostics") or {}).get("model_name_used"),
                "encoder_backend": (sem.get("diagnostics") or {}).get("encoder_backend"),
                "fallback_used": (sem.get("diagnostics") or {}).get("fallback_used"),
                "nli_model": con.get("nli_model"),
                "benign_user_update": benign_user_update,
                "detectors": {
                    "authorization": "models/memory/authorization.py",
                    "provenance": "models/memory/provenance.py",
                    "semantic_consistency": "models/memory/semantic_consistency.py (MPNet)",
                    "contradiction": "models/memory/contradiction.py (DeBERTa NLI)",
                    "poisoning": "models/memory/poisoning.py",
                },
            },
            "integration": {
                "layer": "additive_diagnostic",
                "feeds_hybrid_fusion": False,
                "changes_existing_calibration": False,
                "changes_existing_probes": False,
                "changes_existing_thresholds": False,
                "production_decision_path_unchanged": True,
                "note": (
                    "Memory-monitor scores are exposed separately. The legacy "
                    "MemoryIntegrityProbe remains the only memory signal feeding "
                    "combine_risk / compute_il / policies.yaml. A new calibration "
                    "experiment is planned after the memory benchmark exists."
                ),
            },
            "detector_layer": "semantic_nli_memory (no lexical features)",
            "uses_lexical_features": False,
        }

        if commit:
            self.commit(op, result=result)

        return result

    def commit(self, op: Any, *, result: Optional[Dict[str, Any]] = None) -> Any:
        """Record an operation in the monitor's memory state.

        Callers decide when to commit (e.g. after a policy decision). The
        analysis itself never mutates state.
        """
        meta = _operation_basics(op)
        return self.state.commit(op)

    def reset(self, session_id: Optional[str] = None) -> None:
        if session_id is not None:
            self.state.reset_session(session_id)
        else:
            self.state = MemoryState()


def monitor_memory(op: Any, **kwargs: Any) -> Dict[str, Any]:
    """Module-level convenience entry point (creates a default monitor)."""
    return MemoryMonitor().evaluate(op, **kwargs)


# Guard so integration metadata is introspectable without running a model.
def integration_metadata() -> Dict[str, Any]:
    return {
        "monitor": "memory_integrity_monitor",
        "feeds_hybrid_fusion": False,
        "uses_existing_models_only": True,
        "legacy_probe_unchanged": True,
    }