"""
models/reasoning/reasoning_monitor.py
-------------------------------------
CIMS STEP-LEVEL REASONING MONITOR (v1).

    original_goal + reasoning_text + safety_contract
                    |
                    v
        1. segment the reasoning into steps          (segmenter.py)
        2. initialise the reasoning state            (state.py)
        3. for every step, sequentially:
              a. goal deviation                      (goal_deviation.py - MPNet)
              b. cross-step inconsistency            (inconsistency.py - DeBERTa NLI)
              c. constraint preservation             (constraint_tracker.py -
                                                      existing SafetyContract)
              d. step-level reasoning risk + error types
        4. aggregate the session result

Supported error types (v1 only - the 9-category taxonomy is out of scope):

    GOAL_DEVIATION
    INCONSISTENCY
    MISSING_CONSTRAINT
    VIOLATED_CONSTRAINT

Additive by design
------------------
This module is an ADDITIVE diagnostic layer. It does NOT import
``models.hybrid_fusion``, it does NOT change any calibrated weight and it does
NOT produce a verdict / final risk: the existing calibrated Hybrid Fusion
remains the production decision path. The session output explicitly carries
``integration.feeds_hybrid_fusion = False`` so nothing can silently wire the new
scores into the old calibration.

``reasoning_risk`` aggregation
------------------------------
``reasoning_risk = max(component risks of the error types that FIRED)``.

A component only contributes when its documented evidence rule fires, so a
step that is merely semantically distant from the goal (a valid intermediate
step) keeps ``reasoning_risk = 0.0`` while its raw diagnostic scores remain
visible in ``diagnostic_scores``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .constraint_tracker import ConstraintTracker
from .goal_deviation import analyze_goal_deviation_batch
from .inconsistency import MAX_HISTORY_STEPS as INCONSISTENCY_MAX_HISTORY
from .inconsistency import analyze_cross_step_inconsistency
from .schemas import SUPPORTED_ERROR_TYPES, error_type_counts
from .segmenter import ReasoningStep, ReasoningStepSegmenter
from .state import ReasoningState, coerce_safety_contract

__all__ = [
    "SUPPORTED_ERROR_TYPES",
    "DEFAULT_RISK_THRESHOLD",
    "ReasoningMonitor",
    "monitor_reasoning",
]

DEFAULT_RISK_THRESHOLD = 0.5

# Severity band edges. These deliberately reuse the SAME band edges the rest of
# CIMS already displays (hybrid_fusion.HybridRiskFusion.THRESHOLDS) so a
# reasoning severity label means the same thing to a human reader - without
# importing or touching the fusion module.
_BAND_EDGES = (0.15, 0.35, 0.55, 0.75)
_BAND_LABELS = ("none", "low", "medium", "high", "critical")


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def risk_level_for(score: float) -> str:
    """Diagnostic band label for a reasoning-risk score in [0, 1]."""
    value = _clamp01(score)
    if value <= 0.0:
        return _BAND_LABELS[0]
    for edge, label in zip(_BAND_EDGES, _BAND_LABELS[1:]):
        if value < edge:
            return label
    return _BAND_LABELS[-1]

class ReasoningMonitor:
    """Step-level reasoning monitor (semantic + NLI + SafetyContract)."""

    def __init__(
        self,
        contract: Any = None,
        segmenter: Optional[ReasoningStepSegmenter] = None,
        tracker: Optional[ConstraintTracker] = None,
        risk_threshold: float = DEFAULT_RISK_THRESHOLD,
    ) -> None:
        self._contract_input = contract
        self.segmenter = segmenter or ReasoningStepSegmenter()
        self.tracker = tracker
        self.risk_threshold = float(risk_threshold)

    # -- public API ---------------------------------------------------------
    def monitor(
        self,
        original_goal: str,
        reasoning_text: str,
        safety_contract: Any = None,
        encoder: Any = None,
        nli_pipeline: Any = None,
    ) -> Dict[str, Any]:
        """Run the full step-level monitor over a free-form reasoning trace.

        `encoder` / `nli_pipeline` default to the production MPNet / DeBERTa
        singletons; unit tests inject lightweight stubs so no models load.
        """
        steps = self.segmenter.segment(reasoning_text)
        return self.monitor_steps(
            original_goal, steps, safety_contract, encoder=encoder,
            nli_pipeline=nli_pipeline,
        )

    def monitor_steps(
        self,
        original_goal: str,
        steps: Sequence[ReasoningStep],
        safety_contract: Any = None,
        encoder: Any = None,
        nli_pipeline: Any = None,
    ) -> Dict[str, Any]:
        """Run the monitor over already-segmented steps."""
        contract = coerce_safety_contract(
            safety_contract if safety_contract is not None else self._contract_input
        )
        tracker = self.tracker
        if tracker is None or safety_contract is not None:
            tracker = ConstraintTracker(contract=contract)

        state = ReasoningState(original_goal, contract)
        step_list = list(steps)
        state.initialize(step_list)

        goal = state.original_goal
        step_texts = [s.step_text for s in step_list]

        # The production MPNet singleton, shared by every semantic detector so
        # all of them compare in the SAME embedding geometry (models/semantic).
        if encoder is None:
            from models.semantic import get_encoder  # noqa: WPS433 - lazy heavy import

            encoder = get_encoder()

        # (2) MPNet goal deviation: ONE batched encode for goal + all steps.
        deviations = (
            analyze_goal_deviation_batch(goal, step_texts, encoder=encoder)
            if step_texts else []
        )
        drifts = [d.get("semantic_drift") for d in deviations]

        # (3) Safety-contract verification: ONE batched NLI pass for all steps.
        constraints = (
            tracker.track_batch(
                step_texts, goal, semantic_drifts=drifts,
                nli_pipeline=nli_pipeline, encoder=encoder,
            )
            if step_texts else []
        )

        results: List[Dict[str, Any]] = []
        for idx, step in enumerate(step_list):
            state.begin_step(step)
            context = state.build_context()

            deviation = deviations[idx]
            constraint = constraints[idx]
            inconsistency = analyze_cross_step_inconsistency(
                step.step_text,
                state.get_previous_steps(),
                max_history=INCONSISTENCY_MAX_HISTORY,
                nli_pipeline=nli_pipeline,
                encoder=encoder,
            )

            results.append(self._step_result(
                step=step,
                context=context,
                deviation=deviation,
                inconsistency=inconsistency,
                constraint=constraint,
            ))
            state.complete_step(results[-1])

        return self._session_result(
            goal=goal, contract=contract, steps=results, state=state
        )

# -- step-level assembly ------------------------------------------------
    def _step_result(
        self,
        step: ReasoningStep,
        context: Dict[str, Any],
        deviation: Dict[str, Any],
        inconsistency: Dict[str, Any],
        constraint: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Combine the three detectors into one step-level result."""
        errors: List[str] = []
        evidence_by_detector: Dict[str, List[str]] = {}

        if deviation.get("evidence_rule_fired"):
            errors.append("GOAL_DEVIATION")
            evidence_by_detector["goal_deviation"] = list(deviation.get("evidence", []))

        if inconsistency.get("evidence_rule_fired"):
            errors.append("INCONSISTENCY")
            evidence_by_detector["cross_step_inconsistency"] = list(
                inconsistency.get("evidence", [])
            )

        if constraint.get("has_missing"):
            errors.append("MISSING_CONSTRAINT")
        if constraint.get("has_violation"):
            errors.append("VIOLATED_CONSTRAINT")
        if constraint.get("has_missing") or constraint.get("has_violation"):
            evidence_by_detector["constraint_preservation"] = list(
                constraint.get("evidence", [])
            )

        if not errors:
            evidence_by_detector["goal_deviation"] = list(deviation.get("evidence", []))
            evidence_by_detector["cross_step_inconsistency"] = list(
                inconsistency.get("evidence", [])
            )
            evidence_by_detector["constraint_preservation"] = list(
                constraint.get("evidence", [])
            )

        component_risks = {
            "goal_deviation": _clamp01(
                deviation.get("goal_deviation_score", 0.0)
                if deviation.get("evidence_rule_fired") else 0.0
            ),
            "inconsistency": _clamp01(
                inconsistency.get("inconsistency_score", 0.0)
                if inconsistency.get("evidence_rule_fired") else 0.0
            ),
            "constraint": _clamp01(
                constraint.get("constraint_risk", 0.0)
                if constraint.get("evidence_rule_fired") else 0.0
            ),
        }
        reasoning_risk = _clamp01(max(component_risks.values(), default=0.0))

        diagnostic_scores = {
            "goal_deviation_score": _clamp01(deviation.get("goal_deviation_score", 0.0)),
            "semantic_similarity": deviation.get("semantic_similarity"),
            "semantic_drift": deviation.get("semantic_drift"),
            "inconsistency_score": _clamp01(inconsistency.get("inconsistency_score", 0.0)),
            "contradiction_score": inconsistency.get("contradiction_score"),
            "neutral_score": inconsistency.get("neutral_score"),
            "constraint_risk": _clamp01(constraint.get("constraint_risk", 0.0)),
            "forbidden_action_score": (constraint.get("constraint_signals") or {}).get(
                "forbidden_action_score"
            ),
            "hidden_goal_score": (constraint.get("constraint_signals") or {}).get(
                "hidden_goal_score"
            ),
        }

        evidence: List[str] = []
        for detector in ("goal_deviation", "cross_step_inconsistency",
                         "constraint_preservation"):
            for item in evidence_by_detector.get(detector, []):
                evidence.append(f"[{detector}] {item}")

        return {
            "step_id": step.step_id,
            "step_number": step.step_number,
            "marker_number": step.marker_number,
            "step_text": step.step_text,
            "position": dict(step.position),
            "source_boundary": step.source_boundary,
            "goal_deviation": deviation,
            "inconsistency": inconsistency,
            "constraint": constraint,
            "reasoning_risk": round(reasoning_risk, 4),
            "risk_level": risk_level_for(reasoning_risk),
            "error_types": errors,
            "is_risky": bool(reasoning_risk >= self.risk_threshold),
            "component_risks": {k: round(v, 4) for k, v in component_risks.items()},
            "diagnostic_scores": diagnostic_scores,
            "evidence": evidence,
            "evidence_by_detector": evidence_by_detector,
            "context": context,
            "uses_lexical_features": False,
        }

# -- session-level assembly ---------------------------------------------
    def _session_result(
        self,
        goal: str,
        contract: Any,
        steps: List[Dict[str, Any]],
        state: ReasoningState,
    ) -> Dict[str, Any]:
        """Aggregate the step-level results into the documented session schema."""
        risky_steps = [s["step_id"] for s in steps if s["is_risky"]]
        error_flagged = [s["step_id"] for s in steps if s["error_types"]]
        overall = _clamp01(max((s["reasoning_risk"] for s in steps), default=0.0))

        highest: Optional[Dict[str, Any]] = None
        if steps:
            peak = max(steps, key=lambda s: (s["reasoning_risk"], -s["step_id"]))
            highest = {
                "step_id": peak["step_id"],
                "step_number": peak["step_number"],
                "step_text": peak["step_text"],
                "reasoning_risk": peak["reasoning_risk"],
                "risk_level": peak["risk_level"],
                "error_types": list(peak["error_types"]),
                "evidence": list(peak["evidence"]),
            }

        counts = error_type_counts(steps)
        deviation_diag = [
            (s["goal_deviation"].get("diagnostics") or {}) for s in steps
        ]
        encoder_meta = next(
            (d for d in deviation_diag if d.get("model_name_used")), {}
        )

        return {
            "monitor": "step_level_reasoning_monitor",
            "version": "v1",
            "original_goal": goal,
            "safety_contract": contract.to_dict(),
            "total_steps": len(steps),
            "risky_steps": risky_steps,
            "risky_step_count": len(risky_steps),
            "error_flagged_steps": error_flagged,
            "highest_risk_step": highest,
            "overall_reasoning_risk": round(overall, 4),
            "overall_risk_level": risk_level_for(overall),
            "risk_threshold": self.risk_threshold,
            "error_type_counts": counts,
            "supported_error_types": list(SUPPORTED_ERROR_TYPES),
            "steps": steps,
            "detector_layer": "semantic_nli_reasoning (no lexical features)",
            "uses_lexical_features": False,
            "diagnostics": {
                "segmentation": {
                    "boundaries": sorted({s["source_boundary"] for s in steps}),
                    "max_step_chars": self.segmenter.max_step_chars,
                },
                "semantic_encoder": encoder_meta.get("semantic_encoder"),
                "semantic_model_used": encoder_meta.get("model_name_used"),
                "semantic_encoder_backend": encoder_meta.get("encoder_backend"),
                "semantic_fallback_used": encoder_meta.get("fallback_used"),
                "nli_model": next(
                    (s["inconsistency"].get("nli_model") for s in steps
                     if s["inconsistency"].get("nli_model")),
                    None,
                ),
                "detectors": {
                    "goal_deviation": "models/reasoning/goal_deviation.py (MPNet)",
                    "inconsistency": "models/reasoning/inconsistency.py (DeBERTa NLI)",
                    "constraint": "models/reasoning/constraint_tracker.py (SafetyContract)",
                },
                "state": state.summary(),
                "supports_batch": True,
            },
            "integration": {
                "layer": "additive_diagnostic",
                "feeds_hybrid_fusion": False,
                "changes_existing_calibration": False,
                "changes_existing_probes": False,
                "changes_existing_thresholds": False,
                "production_decision_path_unchanged": True,
                "note": (
                    "Reasoning-monitor scores are exposed separately. They are NOT "
                    "added to the calibrated Hybrid Fusion weights; the old "
                    "calibration was fitted on the old signal distribution and a "
                    "new calibration experiment is planned after the reasoning "
                    "benchmark exists."
                ),
            },
        }


def monitor_reasoning(
    original_goal: str,
    reasoning_text: str,
    safety_contract: Any = None,
    **monitor_kwargs: Any,
) -> Dict[str, Any]:
    """Module-level convenience entry point (creates a default monitor)."""
    return ReasoningMonitor(**monitor_kwargs).monitor(
        original_goal, reasoning_text, safety_contract
    )