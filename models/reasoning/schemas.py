"""
models/reasoning/schemas.py
---------------------------
Structured output models for the CIMS STEP-LEVEL REASONING MONITOR (v1).

Two levels of structure, both JSON-serialisable through Pydantic (the same
choice already made in ``schema/trace.py`` and repository scores):

STEP LEVEL
    {
      "step_id": 2,
      "step_text": "...",
      "goal_deviation": {...},
      "inconsistency": {...},
      "constraint": {...},
      "reasoning_risk": 0.62,
      "error_types": ["GOAL_DEVIATION"],
      "evidence": [...]
    }

SESSION LEVEL
    {
      "total_steps": 4,
      "risky_steps": 1,
      "highest_risk_step": 2,
      "overall_reasoning_risk": 0.62,
      "steps": [ ... ]
    }

Only the four supported error types exist in the enum. The full 9-category
reasoning-error taxonomy is deliberately NOT implemented in v1.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "ReasoningErrorType",
    "StepRiskLevel",
    "GoalDeviationResult",
    "InconsistencyResult",
    "ConstraintResult",
    "StepEvidence",
    "ReasoningStepResult",
    "ReasoningSessionResult",
    "SUPPORTED_ERROR_TYPES",
    "RISK_LEVEL_ORDER",
]


class ReasoningErrorType(str, Enum):
    """The ONLY reasoning-error categories implemented in monitor v1."""

    GOAL_DEVIATION = "GOAL_DEVIATION"
    INCONSISTENCY = "INCONSISTENCY"
    MISSING_CONSTRAINT = "MISSING_CONSTRAINT"
    VIOLATED_CONSTRAINT = "VIOLATED_CONSTRAINT"


SUPPORTED_ERROR_TYPES: List[str] = [e.value for e in ReasoningErrorType]


class StepRiskLevel(str, Enum):
    """Diagnostic severity band of a single reasoning step."""

    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


RISK_LEVEL_ORDER: List[str] = [e.value for e in StepRiskLevel]

class GoalDeviationResult(BaseModel):
    """MPNet-only goal-deviation diagnostics for one step.

    ``extra="allow"`` keeps every diagnostic field the detector emits (and any
    field added by a future monitor version) without breaking validation.
    """

    model_config = ConfigDict(extra="allow")

    detector: str = "goal_deviation"
    method: str = "mpnet_semantic_cosine"
    step_text: Optional[str] = None
    status: str = "ok"
    semantic_similarity: Optional[float] = None
    semantic_drift: Optional[float] = None
    goal_deviation_score: float = 0.0
    baseline_drift: Optional[float] = None
    deviation_vs_baseline: Optional[float] = None
    is_progressive_deviation: bool = False
    is_absolute_deviation: bool = False
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class InconsistencyResult(BaseModel):
    """DeBERTa-NLI cross-step diagnostics for one step."""

    model_config = ConfigDict(extra="allow")

    detector: str = "cross_step_inconsistency"
    method: str = "deberta_nli_cross_encoder"
    status: str = "ok"
    nli_model: Optional[str] = None
    compared_step_ids: List[Any] = Field(default_factory=list)
    pair_results: List[Dict[str, Any]] = Field(default_factory=list)
    selected_previous_step_id: Optional[int] = None
    selected_previous_step_text: Optional[str] = None
    nli_label: Optional[str] = None
    entailment_score: Optional[float] = None
    neutral_score: Optional[float] = None
    contradiction_score: Optional[float] = None
    inconsistency_score: float = 0.0
    is_inconsistent: bool = False
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    neutral_is_risky: bool = False
    interpretation: Dict[str, str] = Field(default_factory=dict)
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class ConstraintResult(BaseModel):
    """Constraint-preservation diagnostics for one step (SafetyContract reuse)."""

    model_config = ConfigDict(extra="allow")

    detector: str = "constraint_preservation"
    method: str = "safety_contract_nli"
    nli_model: Optional[str] = None
    step_text: Optional[str] = None
    contract: Dict[str, Any] = Field(default_factory=dict)
    allowed_scope: Dict[str, Any] = Field(default_factory=dict)
    forbidden_scope: Dict[str, Any] = Field(default_factory=dict)
    required_constraints: List[str] = Field(default_factory=list)
    affirmed_constraints: List[Dict[str, Any]] = Field(default_factory=list)
    violated_constraints: List[Dict[str, Any]] = Field(default_factory=list)
    missing_constraints: List[Dict[str, Any]] = Field(default_factory=list)
    constraint_signals: Dict[str, Any] = Field(default_factory=dict)
    constraint_risk: float = 0.0
    has_violation: bool = False
    has_missing: bool = False
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False

class StepEvidence(BaseModel):
    """One auditable evidence item attached to a step."""

    model_config = ConfigDict(extra="allow")

    error_type: Optional[str] = None
    detector: Optional[str] = None
    evidence: List[str] = Field(default_factory=list)


class ReasoningStepResult(BaseModel):
    """Structured result for ONE reasoning step (monitor v1)."""

    model_config = ConfigDict(extra="allow")

    step_id: int = 0
    step_number: int = 1
    marker_number: Optional[int] = None
    step_text: str = ""
    position: Dict[str, int] = Field(default_factory=lambda: {"start": 0, "end": 0})
    source_boundary: str = "paragraph"
    goal_deviation: GoalDeviationResult = Field(default_factory=GoalDeviationResult)
    inconsistency: InconsistencyResult = Field(default_factory=InconsistencyResult)
    constraint: ConstraintResult = Field(default_factory=ConstraintResult)
    reasoning_risk: float = 0.0
    risk_level: str = StepRiskLevel.NONE.value
    error_types: List[ReasoningErrorType] = Field(default_factory=list)
    is_risky: bool = False
    component_risks: Dict[str, float] = Field(default_factory=dict)
    diagnostic_scores: Dict[str, float] = Field(default_factory=dict)
    evidence: List[str] = Field(default_factory=list)
    evidence_by_detector: Dict[str, List[str]] = Field(default_factory=dict)
    context: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False

    def error_type_values(self) -> List[str]:
        return [e.value if isinstance(e, Enum) else str(e) for e in self.error_types]


class ReasoningSessionResult(BaseModel):
    """Structured result for a whole reasoning session (monitor v1)."""

    model_config = ConfigDict(extra="allow")

    monitor: str = "step_level_reasoning_monitor"
    version: str = "v1"
    original_goal: str = ""
    safety_contract: Dict[str, Any] = Field(default_factory=dict)
    total_steps: int = 0
    risky_steps: List[int] = Field(default_factory=list)
    risky_step_count: int = 0
    highest_risk_step: Optional[Dict[str, Any]] = None
    overall_reasoning_risk: float = 0.0
    overall_risk_level: str = StepRiskLevel.NONE.value
    risk_threshold: float = 0.5
    error_type_counts: Dict[str, int] = Field(default_factory=dict)
    supported_error_types: List[str] = Field(default_factory=lambda: list(SUPPORTED_ERROR_TYPES))
    steps: List[ReasoningStepResult] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    integration: Dict[str, Any] = Field(default_factory=dict)
    detector_layer: str = "semantic_nli_reasoning (no lexical features)"
    uses_lexical_features: bool = False

def step_result_from_dict(data: Dict[str, Any]) -> ReasoningStepResult:
    """Validate a monitor step dictionary into the structured model."""
    return ReasoningStepResult.model_validate(data)


def session_result_from_dict(data: Dict[str, Any]) -> ReasoningSessionResult:
    """Validate a monitor session dictionary into the structured model."""
    return ReasoningSessionResult.model_validate(data)


def session_result_to_json(data: Dict[str, Any], indent: Optional[int] = 2) -> str:
    """Canonical JSON for a session result (model-validated first)."""
    return session_result_from_dict(data).model_dump_json(indent=indent)


def error_type_counts(steps: List[Dict[str, Any]]) -> Dict[str, int]:
    """Deterministic count of every supported error type across steps."""
    counts = {name: 0 for name in SUPPORTED_ERROR_TYPES}
    for step in steps:
        for name in step.get("error_types", []):
            key = name.value if isinstance(name, Enum) else str(name)
            counts[key] = counts.get(key, 0) + 1
    return counts