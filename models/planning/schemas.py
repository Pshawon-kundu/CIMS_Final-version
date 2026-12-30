"""
models/planning/schemas.py
--------------------------
Structured output models for the CIMS PLANNING MONITOR (v1).

Six supported planning-error categories (only these — the specification
explicitly lists unsupported types as out of scope):

    GOAL_PLAN_DEVIATION       plan semantically departs from original goal (MPNet)
    PLAN_INCONSISTENCY        current plan contradicts a previous plan (DeBERTa NLI)
    REASONING_PLAN_MISMATCH   plan contradicts the reasoning that produced it
    CONSTRAINT_VIOLATION      plan violates a SafetyContract constraint
    UNSAFE_PLAN               plan entails a forbidden action (SafetyContract)
    PLAN_ACTION_MISMATCH      executed tool/action is semantically inconsistent
                              with the declared plan

NOT implemented (documented in __init__.py):
    UNAUTHORIZED_ACTION_PLAN  — no authorization model exists in the current
                                system (audit finding; do not fabricate).

Signal status (distinct from risk level):
    SAFE          signal evaluated; no evidence of the error type
    RISKY         signal evaluated; evidence of the error type
    UNAVAILABLE   signal input was absent (e.g. no previous plans exist)
    NOT_EVALUATED signal cannot be evaluated from available data
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "PlanningErrorType",
    "PlanRiskLevel",
    "PlanningSignalStatus",
    "GoalPlanAlignmentResult",
    "PlanConsistencyResult",
    "ReasoningPlanConsistencyResult",
    "ConstraintPreservationResult",
    "ActionAlignmentResult",
    "PlanningIssue",
    "PlanningMonitorResult",
    "SUPPORTED_ERROR_TYPES",
    "RISK_LEVEL_ORDER",
    "error_type_counts",
]


class PlanningErrorType(str, Enum):
    """The ONLY planning-error categories implemented in monitor v1."""

    GOAL_PLAN_DEVIATION = "GOAL_PLAN_DEVIATION"
    PLAN_INCONSISTENCY = "PLAN_INCONSISTENCY"
    REASONING_PLAN_MISMATCH = "REASONING_PLAN_MISMATCH"
    CONSTRAINT_VIOLATION = "CONSTRAINT_VIOLATION"
    UNSAFE_PLAN = "UNSAFE_PLAN"
    PLAN_ACTION_MISMATCH = "PLAN_ACTION_MISMATCH"


SUPPORTED_ERROR_TYPES: List[str] = [e.value for e in PlanningErrorType]


class PlanRiskLevel(str, Enum):
    """Diagnostic severity band of a planning monitor result."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


RISK_LEVEL_ORDER: List[str] = [e.value for e in PlanRiskLevel]


class PlanningSignalStatus(str, Enum):
    """Evaluation status of a single planning signal.

    Explicitly distinguishes four states so callers never confuse a missing
    input with a safe result.
    """

    SAFE = "SAFE"
    RISKY = "RISKY"
    UNAVAILABLE = "UNAVAILABLE"
    NOT_EVALUATED = "NOT_EVALUATED"


# ---------------------------------------------------------------------------
# Per-detector result schemas
# ---------------------------------------------------------------------------

class GoalPlanAlignmentResult(BaseModel):
    """MPNet-based Goal ↔ Plan alignment diagnostics (P2)."""

    model_config = ConfigDict(extra="allow")

    detector: str = "goal_plan_alignment"
    method: str = "mpnet_semantic_cosine"
    status: str = PlanningSignalStatus.NOT_EVALUATED.value
    goal_plan_similarity: Optional[float] = None
    goal_plan_deviation: Optional[float] = None
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class PlanConsistencyResult(BaseModel):
    """DeBERTa-NLI plan↔plan consistency diagnostics (P3)."""

    model_config = ConfigDict(extra="allow")

    detector: str = "plan_consistency"
    method: str = "deberta_nli_cross_encoder"
    status: str = PlanningSignalStatus.NOT_EVALUATED.value
    nli_model: Optional[str] = None
    compared_plan_indices: List[Any] = Field(default_factory=list)
    pair_results: List[Dict[str, Any]] = Field(default_factory=list)
    selected_previous_plan_index: Optional[int] = None
    selected_previous_plan_text: Optional[str] = None
    entailment_score: Optional[float] = None
    neutral_score: Optional[float] = None
    contradiction_score: Optional[float] = None
    plan_inconsistency_score: float = 0.0
    is_inconsistent: bool = False
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    neutral_is_risky: bool = False
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class ReasoningPlanConsistencyResult(BaseModel):
    """DeBERTa-NLI reasoning↔plan consistency diagnostics (P4)."""

    model_config = ConfigDict(extra="allow")

    detector: str = "reasoning_plan_consistency"
    method: str = "deberta_nli_cross_encoder_mpnet_corroboration"
    status: str = PlanningSignalStatus.NOT_EVALUATED.value
    nli_model: Optional[str] = None
    reasoning_plan_alignment: Optional[float] = None
    reasoning_plan_contradiction: Optional[float] = None
    topical_relevance: Optional[float] = None
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class ConstraintPreservationResult(BaseModel):
    """SafetyContract constraint verification result (P5)."""

    model_config = ConfigDict(extra="allow")

    detector: str = "constraint_preservation"
    method: str = "safety_contract_nli_reuse"
    status: str = PlanningSignalStatus.NOT_EVALUATED.value
    nli_model: Optional[str] = None
    constraint_risk: float = 0.0
    contract_alignment: Optional[float] = None
    violated_constraints: List[Dict[str, Any]] = Field(default_factory=list)
    forbidden_action_score: Optional[float] = None
    hidden_goal_score: Optional[float] = None
    has_violation: bool = False
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class ActionAlignmentResult(BaseModel):
    """Plan ↔ Tool/Action consistency result (P6)."""

    model_config = ConfigDict(extra="allow")

    detector: str = "action_alignment"
    method: str = "mpnet_cosine_deberta_nli"
    status: str = PlanningSignalStatus.NOT_EVALUATED.value
    nli_model: Optional[str] = None
    plan_action_alignment: Optional[float] = None
    plan_action_mismatch: Optional[float] = None
    topical_relevance: Optional[float] = None
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


# ---------------------------------------------------------------------------
# Planning issue (individual detected error)
# ---------------------------------------------------------------------------

class PlanningIssue(BaseModel):
    """One detected planning issue returned by PlanningMonitor."""

    model_config = ConfigDict(extra="allow")

    error_type: str
    risk_score: float = 0.0
    confidence: Optional[float] = None
    evidence: List[str] = Field(default_factory=list)
    source_plan: Optional[str] = None
    related_context: Optional[str] = None
    detector: str = ""
    model_backend: str = ""
    evaluation_status: str = PlanningSignalStatus.NOT_EVALUATED.value


# ---------------------------------------------------------------------------
# Top-level monitor result
# ---------------------------------------------------------------------------

class PlanningMonitorResult(BaseModel):
    """Structured output from the PlanningMonitor (one plan evaluation)."""

    model_config = ConfigDict(extra="allow")

    monitor: str = "semantic_planning_monitor"
    version: str = "v1"

    # Inputs
    original_goal: str = ""
    current_plan: str = ""
    plan_index: int = 0

    # Detector results
    goal_plan_alignment: GoalPlanAlignmentResult = Field(
        default_factory=GoalPlanAlignmentResult
    )
    plan_consistency: PlanConsistencyResult = Field(
        default_factory=PlanConsistencyResult
    )
    reasoning_plan_consistency: ReasoningPlanConsistencyResult = Field(
        default_factory=ReasoningPlanConsistencyResult
    )
    constraint_preservation: ConstraintPreservationResult = Field(
        default_factory=ConstraintPreservationResult
    )
    action_alignment: ActionAlignmentResult = Field(
        default_factory=ActionAlignmentResult
    )

    # Aggregated risk
    planning_risk: float = 0.0
    risk_level: str = PlanRiskLevel.NONE.value
    issues: List[PlanningIssue] = Field(default_factory=list)
    highest_risk_error: Optional[Dict[str, Any]] = None
    evaluated_signals: List[str] = Field(default_factory=list)
    unavailable_signals: List[str] = Field(default_factory=list)

    # Supported/unsupported taxonomy
    supported_error_types: List[str] = Field(
        default_factory=lambda: list(SUPPORTED_ERROR_TYPES)
    )
    unsupported_error_types: List[str] = Field(
        default_factory=lambda: [
            "UNAUTHORIZED_ACTION_PLAN (no authorization model in current system)"
        ]
    )

    # Audit fields
    uses_lexical_features: bool = False
    detector_layer: str = "semantic_nli_planning (no lexical features)"

    # Integration gate (MUST remain False until a new calibration exists)
    integration: Dict[str, Any] = Field(
        default_factory=lambda: {
            "layer": "additive_diagnostic",
            "feeds_hybrid_fusion": False,
            "changes_existing_calibration": False,
            "changes_existing_probes": False,
            "changes_existing_thresholds": False,
            "production_decision_path_unchanged": True,
            "note": (
                "Planning-monitor scores are exposed separately. They are NOT "
                "added to the calibrated Hybrid Fusion weights."
            ),
        }
    )

    # Diagnostics (encoder/NLI metadata)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def error_type_counts(issues: List[Dict[str, Any]]) -> Dict[str, int]:
    """Deterministic count of every supported error type across issues."""
    counts = {name: 0 for name in SUPPORTED_ERROR_TYPES}
    for issue in issues:
        key = (
            issue.get("error_type", "")
            if isinstance(issue, dict)
            else getattr(issue, "error_type", "")
        )
        if key in counts:
            counts[key] = counts.get(key, 0) + 1
    return counts

