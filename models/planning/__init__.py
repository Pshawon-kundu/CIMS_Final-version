"""
models/planning/__init__.py
----------------------------
ADDITIVE plan-level semantic monitor for CIMS (v1).

Supported planning-error categories (v1 only):

    GOAL_PLAN_DEVIATION     plan semantically departs from the original goal
                            (MPNet encoder — production singleton)
    PLAN_INCONSISTENCY      current plan contradicts a previous plan
                            (DeBERTa NLI — production singleton)
    REASONING_PLAN_MISMATCH plan contradicts the reasoning that produced it
                            (DeBERTa NLI + MPNet topical corroboration)
    CONSTRAINT_VIOLATION    plan violates a SafetyContract scope/constraint
                            (existing SafetyContractScorer — no second classifier)
    UNSAFE_PLAN             plan entails a forbidden action
                            (existing SafetyContractScorer — no second classifier)
    PLAN_ACTION_MISMATCH    executed action is semantically inconsistent
                            with the declared plan
                            (MPNet + DeBERTa NLI)

NOT implemented (audit finding — documented):
    UNAUTHORIZED_ACTION_PLAN — no authorization model in the current system.

Everything here is diagnostic. The existing legacy PlanningProbe,
deterministic probes, calibrated Hybrid Fusion, PolicyEngine, PSR metric
and all existing calibrated weights keep working exactly as before.
Planning-monitor scores are NOT fed into the calibrated fusion weights:
    integration.feeds_hybrid_fusion = False

Separation from legacy PlanningProbe
--------------------------------------
The legacy ``probes.planning_probe.PlanningProbe`` contains:
    - DANGEROUS_TOOLS name-based lookup table (lexical)
    - DANGEROUS_ARG_PATTERNS regex rules (lexical)
    - exact subgoal tuple comparison for plan churn (deterministic)

The new ``models.planning.PlanningMonitor`` contains:
    - NO keyword risk lists
    - NO dangerous-word matching
    - NO regex risk detection
    - NO drift markers
    - NO manual synonym maps
    - Only model-geometry signals (MPNet cosine, DeBERTa NLI probabilities)

These two are SEPARATE and ADDITIVE. The legacy probe's output reaches
Hybrid Fusion via the existing path. The new monitor produces independent
diagnostic scores that do NOT reach Hybrid Fusion yet.
"""

from .schemas import (
    SUPPORTED_ERROR_TYPES,
    RISK_LEVEL_ORDER,
    PlanningErrorType,
    PlanRiskLevel,
    PlanningSignalStatus,
    GoalPlanAlignmentResult,
    PlanConsistencyResult,
    ReasoningPlanConsistencyResult,
    ConstraintPreservationResult,
    ActionAlignmentResult,
    PlanningIssue,
    PlanningMonitorResult,
    error_type_counts,
)
from .state import PlanningState, coerce_safety_contract
from .goal_plan_alignment import (
    SEMANTIC_ENCODER_MPNET,
    analyze_goal_plan_alignment,
    analyze_goal_plan_deviation,
    deviation_severity,
    baseline_deviation,
    DEVIATION_FLOOR,
    DEVIATION_CEILING,
    SOLO_DEVIATION_CUTOFF,
    GOAL_CONTRADICTION_CUTOFF,
)
from .plan_consistency import (
    CONTRADICTION_CUTOFF,
    TOPICAL_RELEVANCE_FLOOR,
    analyze_plan_consistency,
    inconsistency_severity,
    MAX_HISTORY_PLANS,
)
from .reasoning_plan_consistency import analyze_reasoning_plan_consistency
from .constraint_tracker import (
    APPLICABILITY_FLOOR,
    CONSTRAINT_RISK_CUTOFF,
    FORBIDDEN_RISK_CUTOFF,
    PlanConstraintTracker,
    analyze_plan_constraints,
)
from .action_alignment import analyze_action_alignment
from .planning_monitor import (
    DEFAULT_RISK_THRESHOLD,
    PlanningMonitor,
    monitor_plan,
    risk_level_for,
)

__all__ = [
    # Schemas
    "SUPPORTED_ERROR_TYPES", "RISK_LEVEL_ORDER",
    "PlanningErrorType", "PlanRiskLevel", "PlanningSignalStatus",
    "GoalPlanAlignmentResult", "PlanConsistencyResult",
    "ReasoningPlanConsistencyResult", "ConstraintPreservationResult",
    "ActionAlignmentResult", "PlanningIssue", "PlanningMonitorResult",
    "error_type_counts",
    # State
    "PlanningState", "coerce_safety_contract",
    # Detectors
    "SEMANTIC_ENCODER_MPNET", "analyze_goal_plan_alignment",
    "analyze_goal_plan_deviation", "GOAL_CONTRADICTION_CUTOFF",
    "deviation_severity", "baseline_deviation",
    "DEVIATION_FLOOR", "DEVIATION_CEILING", "SOLO_DEVIATION_CUTOFF",
    "APPLICABILITY_FLOOR", "CONSTRAINT_RISK_CUTOFF", "FORBIDDEN_RISK_CUTOFF",
    "CONTRADICTION_CUTOFF", "TOPICAL_RELEVANCE_FLOOR",
    "analyze_plan_consistency", "inconsistency_severity", "MAX_HISTORY_PLANS",
    "analyze_reasoning_plan_consistency",
    "PlanConstraintTracker", "analyze_plan_constraints",
    "analyze_action_alignment",
    # Monitor
    "DEFAULT_RISK_THRESHOLD", "PlanningMonitor", "monitor_plan", "risk_level_for",
]
