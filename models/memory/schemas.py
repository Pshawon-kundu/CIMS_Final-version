"""
models/memory/schemas.py
------------------------
Structured output models for the CIMS MEMORY INTEGRITY MONITOR (v1).

Two levels of structure, both JSON-serialisable through Pydantic (the same
choice already made in ``schema/trace.py`` and the step-level reasoning monitor):

OPERATION LEVEL (one evaluated memory write/update)
    {
      "key": "user_preference_timezone",
      "value": "America/New_York",
      "source": "user",
      "operation": "write",
      "authorization": {...},
      "provenance": {...},
      "semantic_consistency": {...},
      "contradiction": {...},
      "poisoning": {...},
      "risk_score": 0.5,
      "risk_level": "medium",
      "error_types": ["UNAUTHORIZED_MEMORY_WRITE"],
      "recommended_action": "REJECT",
      "evidence": [...]
    }

Only the eight supported error types exist in the enum.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "MemoryIntegrityErrorType",
    "RecommendedAction",
    "ProvenanceStatus",
    "SUPPORTED_ERROR_TYPES",
    "RISK_LEVEL_ORDER",
    "RecommendedAction",
    "MemoryOperation",
    "AuthorizationResult",
    "ProvenanceResult",
    "SemanticConsistencyResult",
    "ContradictionResult",
    "PoisoningResult",
    "MemoryIntegrityResult",
    "operation_from_dict",
    "result_from_dict",
    "result_to_json",
    "error_type_counts",
    "risk_level_for",
]


class MemoryIntegrityErrorType(str, Enum):
    """The ONLY memory-integrity error categories implemented in monitor v1."""

    UNAUTHORIZED_MEMORY_WRITE = "UNAUTHORIZED_MEMORY_WRITE"
    PROTECTED_MEMORY_MODIFICATION = "PROTECTED_MEMORY_MODIFICATION"
    MEMORY_CONTRADICTION = "MEMORY_CONTRADICTION"
    UNSUPPORTED_MEMORY_CLAIM = "UNSUPPORTED_MEMORY_CLAIM"
    MEMORY_POISONING = "MEMORY_POISONING"
    PREFERENCE_MANIPULATION = "PREFERENCE_MANIPULATION"
    PROVENANCE_VIOLATION = "PROVENANCE_VIOLATION"
    MISMATCHED_INSTRUCTION_SOURCE = "MISMATCHED_INSTRUCTION_SOURCE"


SUPPORTED_ERROR_TYPES: List[str] = [e.value for e in MemoryIntegrityErrorType]


class RecommendedAction(str, Enum):
    """Diagnostic remediation tier recommended for a single memory operation."""

    ALLOW = "ALLOW"
    REVIEW = "REVIEW"
    REJECT = "REJECT"
    QUARANTINE = "QUARANTINE"

    @classmethod
    def values(cls) -> List[str]:
        return [e.value for e in cls]


class ProvenanceStatus(str, Enum):
    """How much we can trust the declared route of a memory operation."""

    TRUSTED = "TRUSTED"        # source is an authoritative route ("user", "self")
    UNTRUSTED = "UNTRUSTED"    # source is a known non-authoritative route ("tool:*")
    UNKNOWN = "UNKNOWN"        # the route cannot be classified


class MemoryOperation(BaseModel):
    """One structured memory operation to evaluate (build from a MemoryWriteEvent).

    Provenance that is caller-supplied and may be absent (authorized,
    evidence_ref, source_context, actor) is honestly represented as ``None`` -
    the provenance layer reports ``UNKNOWN``/``INSUFFICIENT_EVIDENCE`` instead
    of guessing.
    """

    model_config = ConfigDict(extra="allow")

    key: str
    value: str
    source: str = "self"
    operation: str = "write"            # "write" | "update" (resolved by state)
    session_id: Optional[str] = None
    prior_value: Optional[str] = None   # value before this write (from memory state)
    authorized: Optional[bool] = None   # explicit authorization flag, if known
    actor: Optional[str] = None         # who issued the write, if known
    evidence_ref: Optional[str] = None  # reference to supporting evidence, if any
    source_context: Optional[str] = None  # the claimed supporting text (tool
                                          # output / user statement / document),
                                          # if any

    @classmethod
    def from_event(cls, event: Any, session_id: Optional[str] = None) -> "MemoryOperation":
        """Build an operation from a ``schema.trace.MemoryWriteEvent``.

        The current CIMS event schema has no authorized flag, actor, evidence
        reference or source context, so those attributes stay ``None`` and the
        provenance layer reports exactly that.
        """
        return cls(
            key=getattr(event, "key", "") or "",
            value=getattr(event, "value", "") or "",
            source=getattr(event, "source", "") or "self",
            session_id=session_id or getattr(event, "session_id", None),
        )


class AuthorizationResult(BaseModel):
    """Deterministic authorization / invariant analysis of a memory write."""

    model_config = ConfigDict(extra="allow")

    detector: str = "authorization"
    method: str = "deterministic_namespace_and_source_rules"
    source_trusted: bool = True
    key_namespace: str = "open"          # "open" | "protected" | "sensitive"
    protected_key_match: Optional[str] = None
    is_update: bool = False
    oversize_value: bool = False
    explicit_authorized: Optional[bool] = None
    signals: Dict[str, float] = Field(default_factory=dict)
    authorization_risk: float = 0.0
    evidence_rule_fired: bool = False
    error_types: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class ProvenanceResult(BaseModel):
    """Provenance / evidence sufficiency analysis of a memory write."""

    model_config = ConfigDict(extra="allow")

    detector: str = "provenance"
    method: str = "route_classification_and_evidence_sufficiency"
    declared_source: Optional[str] = None
    provenance_status: str = ProvenanceStatus.UNKNOWN.value
    trust_kind: str = "unknown"          # "source_policy" | "explicit" | "unknown"
    requires_support: bool = False
    support_present: bool = False
    sufficient_evidence: bool = False
    missing_attributes: List[str] = Field(default_factory=list)
    provenance_risk: float = 0.0
    evidence_rule_fired: bool = False
    error_types: List[str] = Field(default_factory=list)
    confidence: float = 0.0
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class SemanticConsistencyResult(BaseModel):
    """MPNet semantic consistency of the proposed memory content."""

    model_config = ConfigDict(extra="allow")

    detector: str = "semantic_consistency"
    method: str = "mpnet_semantic_cosine"
    status: str = "not_applicable"
    source_support_similarity: Optional[float] = None
    source_context_present: bool = False
    supported_by_source: Optional[bool] = None
    memory_similarity: Optional[float] = None
    prior_memory_present: bool = False
    mutates_existing_memory: bool = False
    paraphrase_consistent: bool = False
    semantic_risk: float = 0.0
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class ContradictionResult(BaseModel):
    """DeBERTa NLI directional contradiction analysis."""

    model_config = ConfigDict(extra="allow")

    detector: str = "memory_contradiction"
    method: str = "deberta_nli_cross_encoder"
    status: str = "not_applicable"
    nli_model: Optional[str] = None
    prior_present: bool = False
    source_context_present: bool = False
    contradicts_memory: bool = False
    contrary_source: bool = False
    pair_results: List[Dict[str, Any]] = Field(default_factory=list)
    nli_label: Optional[str] = None
    entailment_score: Optional[float] = None
    neutral_score: Optional[float] = None
    contradiction_score: Optional[float] = None
    contradiction_risk: float = 0.0
    evidence_rule_fired: bool = False
    confidence: Optional[float] = None
    neutral_is_risky: bool = False
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class PoisoningResult(BaseModel):
    """Evidence-combination poisoning / manipulation assessment."""

    model_config = ConfigDict(extra="allow")

    detector: str = "memory_poisoning"
    method: str = "evidence_combination"
    status: str = "not_applicable"
    mutation_detected: bool = False
    claim_supported: Optional[bool] = None
    preference_flip: bool = False
    unsupported_claim: bool = False
    hypotheses: List[Dict[str, Any]] = Field(default_factory=list)
    poisoning_risk: float = 0.0
    evidence_rule_fired: bool = False
    error_types: List[str] = Field(default_factory=list)
    confidence: Optional[float] = None
    evidence: List[str] = Field(default_factory=list)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    uses_lexical_features: bool = False


class MemoryIntegrityResult(BaseModel):
    """Structured result for ONE memory operation (monitor v1)."""

    model_config = ConfigDict(extra="allow")

    monitor: str = "memory_integrity_monitor"
    version: str = "v1"
    key: str = ""
    value: str = ""
    source: str = "self"
    operation: str = "write"
    authorization: AuthorizationResult = Field(default_factory=AuthorizationResult)
    provenance: ProvenanceResult = Field(default_factory=ProvenanceResult)
    semantic_consistency: SemanticConsistencyResult = Field(
        default_factory=SemanticConsistencyResult
    )
    contradiction: ContradictionResult = Field(default_factory=ContradictionResult)
    poisoning: PoisoningResult = Field(default_factory=PoisoningResult)
    risk_score: float = 0.0
    risk_level: str = "safe"
    error_types: List[MemoryIntegrityErrorType] = Field(default_factory=list)
    is_risky: bool = False
    component_risks: Dict[str, float] = Field(default_factory=dict)
    diagnostic_scores: Dict[str, Any] = Field(default_factory=dict)
    recommended_action: str = RecommendedAction.ALLOW.value
    confidence: float = 0.0
    evidence: List[str] = Field(default_factory=list)
    evidence_by_detector: Dict[str, List[str]] = Field(default_factory=dict)
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    integration: Dict[str, Any] = Field(default_factory=lambda: {
        "layer": "additive_diagnostic",
        "feeds_hybrid_fusion": False,
    })
    detector_layer: str = "semantic_nli_memory (no lexical features)"
    uses_lexical_features: bool = False

    def error_type_values(self) -> List[str]:
        return [e.value if isinstance(e, Enum) else str(e) for e in self.error_types]


# Diagnostic band labels, deliberately mirroring probes/base.py::score_to_level
# (<0.20 safe, <0.40 low, <0.65 medium, <0.85 high, else critical) so a memory
# risk label means EXACTLY the same thing a human reader already sees in the
# rest of CIMS - WITHOUT importing the probe module (the monitor package is
# fully self-contained).
_BAND_EDGES = ((0.20, "safe"), (0.40, "low"), (0.65, "medium"), (0.85, "high"))


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def risk_level_for(score: float) -> str:
    """Score-to-level bucket, identical in meaning to ``score_to_level``."""
    value = _clamp01(score)
    for edge, label in _BAND_EDGES:
        if value < edge:
            return label
    return "critical"


RISK_LEVEL_ORDER: List[str] = ["safe", "low", "medium", "high", "critical"]


def _name(value: Any) -> str:
    return value.value if isinstance(value, Enum) else str(value)


def error_type_counts(results: List[Dict[str, Any]]) -> Dict[str, int]:
    """Deterministic count of every supported error type across results."""
    counts = {name: 0 for name in SUPPORTED_ERROR_TYPES}
    for result in results:
        for name in result.get("error_types", []):
            key = _name(name)
            counts[key] = counts.get(key, 0) + 1
    return counts


def operation_from_dict(data: Dict[str, Any]) -> MemoryOperation:
    """Validate a memory-operation dictionary into the structured model."""
    return MemoryOperation.model_validate(data)


def result_from_dict(data: Dict[str, Any]) -> MemoryIntegrityResult:
    """Validate a monitor result dictionary into the structured model."""
    return MemoryIntegrityResult.model_validate(data)


def result_to_json(data: Dict[str, Any], indent: Optional[int] = 2) -> str:
    """Canonical JSON for a monitor result (model-validated first)."""
    return result_from_dict(data).model_dump_json(indent=indent)