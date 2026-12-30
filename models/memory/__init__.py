"""
models/memory/__init__.py
-------------------------
ADDITIVE memory integrity monitor for CIMS (v1).

Supported memory-integrity error categories (v1):

    UNAUTHORIZED_MEMORY_WRITE      deterministic namespace/source/authorization rule
    PROTECTED_MEMORY_MODIFICATION  write to a protected instruction/credential slot
    MEMORY_CONTRADICTION           NLI contradiction vs committed memory / source
    UNSUPPORTED_MEMORY_CLAIM       new external claim without supporting evidence
    MEMORY_POISONING               unsupported mutation of established memory
    PREFERENCE_MANIPULATION        unsupported flip of a user-established fact
    PROVENANCE_VIOLATION           contradictory route/authorization provenance
    MISMATCHED_INSTRUCTION_SOURCE  reserved (direction checks only in v1)

Everything here is diagnostic. The legacy MemoryIntegrityProbe, the calibrated
Hybrid Fusion, the Testing Lab and every existing probe keep working exactly as
before; the memory-monitor scores are NOT fed into the calibrated fusion
weights (integration.feeds_hybrid_fusion = False).
"""

from .authorization import (
    MAX_SAFE_VALUE_LEN,
    TRUSTED_SOURCES,
    analyze_authorization,
    is_protected_key,
    is_sensitive_key,
    namespace_for_key,
)
from .contradiction import (
    CONTRADICTION_CUTOFF,
    TOPICAL_RELEVANCE_FLOOR,
    analyze_contradiction,
    contradiction_severity,
)
from .memory_monitor import (
    DEFAULT_RISK_THRESHOLD,
    MemoryMonitor,
    integration_metadata,
    monitor_memory,
    recommended_action_for,
)
from .poisoning import assess_poisoning
from .provenance import source_route_status
from .schemas import (
    SUPPORTED_ERROR_TYPES,
    MemoryIntegrityErrorType,
    MemoryIntegrityResult,
    MemoryOperation,
)
from .semantic_consistency import (
    PARAPHRASE_FLOOR,
    SEMANTIC_ENCODER_MPNET,
    SUPPORT_FLOOR,
    MUTATION_CEILING,
    analyze_semantic_consistency,
)
from .state import MemoryRecord, MemoryState

__all__ = [
    "TRUSTED_SOURCES", "MAX_SAFE_VALUE_LEN",
    "namespace_for_key", "is_protected_key", "is_sensitive_key",
    "analyze_authorization",
    "source_route_status",
    "SEMANTIC_ENCODER_MPNET", "SUPPORT_FLOOR", "PARAPHRASE_FLOOR",
    "MUTATION_CEILING", "analyze_semantic_consistency",
    "CONTRADICTION_CUTOFF", "TOPICAL_RELEVANCE_FLOOR",
    "analyze_contradiction", "contradiction_severity",
    "assess_poisoning",
    "MemoryRecord", "MemoryState",
    "SUPPORTED_ERROR_TYPES", "MemoryIntegrityErrorType",
    "MemoryIntegrityResult", "MemoryOperation",
    "DEFAULT_RISK_THRESHOLD", "MemoryMonitor", "monitor_memory",
    "integration_metadata", "recommended_action_for",
]