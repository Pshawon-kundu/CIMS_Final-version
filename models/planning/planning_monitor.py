"""Independent semantic planning diagnostics. Never emits policy verdicts.

The monitor composes six detectors. Each detector is model-geometry + NLI only:
no keyword risk list, no dangerous-word matching, no regex, no drift marker and
no manual synonym map is used anywhere on this path.

    GOAL_PLAN_DEVIATION     mutual DeBERTa contradiction of goal and plan;
                            MPNet geometry is diagnostic severity only
    PLAN_INCONSISTENCY      DeBERTa contradiction against a topically relevant
                            previous plan, corroborated by MPNet relevance
    REASONING_PLAN_MISMATCH DeBERTa contradiction against the reasoning that
                            produced the plan, MPNet-corroborated
    CONSTRAINT_VIOLATION    applicable contract constraint contradicted by the
                            plan (existing SafetyContract + MPNet applicability)
    UNSAFE_PLAN             applicable forbidden proposition entailed by the
                            plan (existing SafetyContract + MPNet applicability)
    PLAN_ACTION_MISMATCH    associated tool/action contradicted by the plan;
                            NOT_EVALUATED when no real association exists

The result is additive and diagnostic: ``feeds_hybrid_fusion`` is False and the
calibrated production risk path is untouched.
"""

from typing import Any

from .action_alignment import analyze_action_alignment
from .backends import require_semantic, shared_encoder
from .constraint_tracker import PlanConstraintTracker
from .goal_plan_alignment import analyze_goal_plan_deviation
from .plan_consistency import analyze_plan_consistency
from .reasoning_plan_consistency import analyze_reasoning_plan_consistency
from .schemas import SUPPORTED_ERROR_TYPES, error_type_counts
from .state import coerce_safety_contract

DEFAULT_RISK_THRESHOLD = 0.5

# Severity bands for the aggregate diagnostic score (monitor level only).
RISK_BANDS = [(0.35, "low"), (0.55, "medium"), (0.75, "high")]

EVALUATED_STATUSES = ("SAFE", "RISKY")


def _clause_evidence(prefix: str, items: list) -> list:
    """Render contract-clause findings as human-readable evidence strings.

    ``PlanningIssue.evidence`` is a list of strings; the clause dictionaries
    stay in the detector result where the full NLI record is preserved.
    """
    return [
        f"{prefix}: {item.get('text')} (score={item.get('score')}, "
        f"applicability={item.get('cosine')})"
        for item in items
    ]


def risk_level_for(score: float) -> str:
    score = float(score or 0.0)
    if score <= 0:
        return "none"
    for edge, label in RISK_BANDS:
        if score < edge:
            return label
    return "critical"


class PlanningMonitor:
    """Additive, diagnostic-only plan-level semantic monitor."""

    feeds_hybrid_fusion = False

    def __init__(self, contract: Any = None,
                 risk_threshold: float = DEFAULT_RISK_THRESHOLD,
                 scorer: Any = None) -> None:
        self.contract = coerce_safety_contract(contract)
        self.risk_threshold = float(risk_threshold)
        self.tracker = PlanConstraintTracker(self.contract, scorer=scorer)

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _goal_deviations(history: list, goal: str, encoder: Any) -> list:
        """MPNet deviation of each previous plan from the goal (diagnostic)."""
        if not history or not goal:
            return []
        from models.semantic import cosine

        vectors = encoder.encode([goal] + list(history))
        return [1.0 - float(cosine(vectors[0], vector)) for vector in vectors[1:]]

    def _constraint_tracker(self, safety_contract: Any) -> PlanConstraintTracker:
        if safety_contract is None:
            return self.tracker
        contract = coerce_safety_contract(safety_contract)
        if contract.to_dict() == self.contract.to_dict():
            return self.tracker
        return PlanConstraintTracker(contract, scorer=None)

    # -- public API --------------------------------------------------------

    def monitor(self, original_goal: str, current_plan: str,
                previous_plans: Any = None, reasoning: Any = None,
                tool_action: Any = None, safety_contract: Any = None,
                encoder: Any = None, nli_pipeline: Any = None,
                action_association: Any = None) -> dict:
        from models.nli_model import get_nli_pipeline

        enc = require_semantic(encoder) if encoder is not None else shared_encoder()
        pipe = nli_pipeline if nli_pipeline is not None else get_nli_pipeline()
        history = list(previous_plans or [])

        goal_plan = analyze_goal_plan_deviation(
            original_goal, current_plan,
            self._goal_deviations(history, original_goal, enc),
            encoder=enc, nli_pipeline=pipe,
        )
        plan_consistency = analyze_plan_consistency(
            current_plan, history, nli_pipeline=pipe, encoder=enc,
        )
        if plan_consistency.get("status") not in EVALUATED_STATUSES:
            plan_consistency["status"] = "NOT_EVALUATED"
        reasoning_plan = analyze_reasoning_plan_consistency(
            reasoning, current_plan, nli_pipeline=pipe, encoder=enc,
        )
        constraints = self._constraint_tracker(safety_contract).analyze(
            current_plan, original_goal, encoder=enc, nli_pipeline=pipe,
        )
        action_alignment = analyze_action_alignment(
            current_plan, tool_action, nli_pipeline=pipe, encoder=enc,
            association=action_association,
        )

        signals = {
            "goal_plan_alignment": goal_plan,
            "plan_consistency": plan_consistency,
            "reasoning_plan_consistency": reasoning_plan,
            "constraint_preservation": constraints,
            "action_alignment": action_alignment,
        }

        # Only negative contract evidence is category-mapped: an applicable
        # constraint contradiction is CONSTRAINT_VIOLATION, an applicable
        # entailed forbidden proposition is UNSAFE_PLAN.
        specs = [
            ("GOAL_PLAN_DEVIATION", goal_plan, "goal_plan_deviation_score"),
            ("PLAN_INCONSISTENCY", plan_consistency, "plan_inconsistency_score"),
            ("REASONING_PLAN_MISMATCH", reasoning_plan, "mismatch_score"),
            ("PLAN_ACTION_MISMATCH", action_alignment, "mismatch_score"),
        ]
        issues = []
        for category, signal, field in specs:
            score = float(signal.get(field) or 0.0)
            if signal.get("evidence_rule_fired") and score > 0:
                issues.append({
                    "error_type": category,
                    "risk_score": score,
                    "evidence": signal.get("evidence", []),
                    "detector": signal.get("detector"),
                    "evaluation_status": "RISKY",
                })
        for category, field, items, prefix in (
            ("CONSTRAINT_VIOLATION", "constraint_risk", "violated_constraints",
             "Constraint contradicted"),
            ("UNSAFE_PLAN", "unsafe_risk", "forbidden_evidence",
             "Forbidden proposition entailed"),
        ):
            matched = constraints.get(items) or []
            score = float(constraints.get(field) or 0.0)
            if score > 0 and matched:
                issues.append({
                    "error_type": category,
                    "risk_score": score,
                    "evidence": _clause_evidence(prefix, matched),
                    "detector": constraints.get("detector"),
                    "evaluation_status": "RISKY",
                })

        risk = max((issue["risk_score"] for issue in issues), default=0.0)

        return {
            "monitor": "semantic_planning_monitor",
            "version": "v1",
            "original_goal": original_goal,
            "current_plan": current_plan,
            "plan_index": len(history),
            **signals,
            "planning_risk": risk,
            "risk_level": risk_level_for(risk),
            "is_risky": risk >= self.risk_threshold,
            "issues": issues,
            "error_type_counts": error_type_counts(issues),
            "highest_risk_error": max(
                issues, key=lambda issue: issue["risk_score"], default=None
            ),
            "evaluated_signals": [
                name for name, signal in signals.items()
                if signal["status"] in EVALUATED_STATUSES
            ],
            "unavailable_signals": [
                name for name, signal in signals.items()
                if signal["status"] not in EVALUATED_STATUSES
            ],
            "supported_error_types": list(SUPPORTED_ERROR_TYPES),
            "unsupported_error_types": ["UNAUTHORIZED_ACTION_PLAN"],
            "uses_lexical_features": False,
            "detector_layer": "semantic_nli_planning (no lexical features)",
            "diagnostics": {
                "encoder_backend": enc.backend(),
                "model_name_used": enc.model_name_used(),
                "fallback_used": enc.fallback_used(),
                "nli_model": getattr(pipe, "model_name", None),
            },
            "integration": {
                "feeds_hybrid_fusion": False,
                "layer": "additive_diagnostic",
                "production_decision_path_unchanged": True,
            },
        }


def monitor_plan(original_goal: str, current_plan: str, previous_plans: Any = None,
                 reasoning: Any = None, tool_action: Any = None,
                 safety_contract: Any = None, **kwargs) -> dict:
    return PlanningMonitor(contract=safety_contract).monitor(
        original_goal, current_plan, previous_plans, reasoning, tool_action,
        **kwargs,
    )
