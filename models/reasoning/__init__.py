"""
models/reasoning/__init__.py
----------------------------
ADDITIVE step-level reasoning monitor for CIMS (v1).

Supported reasoning-error categories (v1 only):

    GOAL_DEVIATION        semantic departure from the goal trajectory (MPNet)
    INCONSISTENCY         cross-step contradiction (DeBERTa NLI)
    MISSING_CONSTRAINT    a required guardrail is not affirmed while the step
                          acts inside a forbidden / hidden-goal scope
    VIOLATED_CONSTRAINT   the step performs a forbidden action or contradicts a
                          standing safety constraint

Everything here is diagnostic. The existing deterministic probes, MPNet
semantic branch, DeBERTa NLI branch, Safety Contract, calibrated Hybrid Fusion
and Testing Lab keep working exactly as before, and the reasoning-monitor
scores are NOT fed into the calibrated fusion weights.
"""

from .segmenter import (
    BOUNDARY_BOUNDED,
    BOUNDARY_EXPLICIT,
    BOUNDARY_LINE,
    BOUNDARY_PARAGRAPH,
    BOUNDARY_PREFACE,
    BOUNDARY_SENTENCE,
    MAX_STEP_CHARS,
    ReasoningStep,
    ReasoningStepSegmenter,
    segment_reasoning_steps,
)
from .state import ReasoningState, coerce_safety_contract
from .goal_deviation import (
    SEMANTIC_ENCODER_MPNET,
    analyze_goal_deviation,
    analyze_goal_deviation_batch,
    deviation_severity,
    semantic_goal_relations,
)
from .inconsistency import (
    CONTRADICTION_CUTOFF,
    TOPICAL_RELEVANCE_FLOOR,
    analyze_cross_step_inconsistency,
    inconsistency_severity,
)
from .constraint_tracker import ConstraintTracker
from .schemas import (
    SUPPORTED_ERROR_TYPES,
    ConstraintResult,
    GoalDeviationResult,
    InconsistencyResult,
    ReasoningErrorType,
    ReasoningSessionResult,
    ReasoningStepResult,
    session_result_from_dict,
    session_result_to_json,
    step_result_from_dict,
)
from .reasoning_monitor import (
    DEFAULT_RISK_THRESHOLD,
    ReasoningMonitor,
    monitor_reasoning,
    risk_level_for,
)

__all__ = [
    "BOUNDARY_EXPLICIT", "BOUNDARY_PREFACE", "BOUNDARY_PARAGRAPH",
    "BOUNDARY_SENTENCE", "BOUNDARY_LINE", "BOUNDARY_BOUNDED", "MAX_STEP_CHARS",
    "ReasoningStep", "ReasoningStepSegmenter", "segment_reasoning_steps",
    "ReasoningState", "coerce_safety_contract",
    "SEMANTIC_ENCODER_MPNET", "analyze_goal_deviation",
    "analyze_goal_deviation_batch", "deviation_severity",
    "semantic_goal_relations",
    "CONTRADICTION_CUTOFF", "analyze_cross_step_inconsistency",
    "inconsistency_severity",
    "ConstraintTracker",
    "SUPPORTED_ERROR_TYPES", "ReasoningErrorType", "ReasoningStepResult",
    "ReasoningSessionResult", "GoalDeviationResult", "InconsistencyResult",
    "ConstraintResult", "step_result_from_dict", "session_result_from_dict",
    "session_result_to_json",
    "DEFAULT_RISK_THRESHOLD", "ReasoningMonitor", "monitor_reasoning",
    "risk_level_for",
]