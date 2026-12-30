"""
mpf — Malicious Propagation Firewall (MPF) for CIMS.

Runtime-first, offline-capable, event-driven containment and selective
recovery for cross-session malicious memory poisoning.

Public API surface (Phases 1–6; runtime/audit/lab added in Phase 7–8):

    from mpf import (
        MPFConfig, AuthorizationGate, ToolGateway, ToolRegistry,
        ProvenanceTracker, ProvenanceGraph, ProvenanceStore,
        VersionedMemoryStore, CausalContaminationLocalizer,
        CleanContextBuilder, SandboxReplayer, ReVerifier, MCCRSearch,
    )

Submodules are importable directly (``mpf.mccr``, ``mpf.runtime``, ...)
so that light-weight consumers never pull optional collaborators.
"""

from mpf.config import DEFAULT_AUTHORIZATION_POLICY_PATH, DEFAULT_STORAGE_PATH, MPFConfig
from mpf.ids import Authority, combine_authority, make_id
from mpf.localization import (
    CausalContaminationLocalizer,
    ContaminationEvidence,
    LocalizationResult,
)
from mpf.mccr import MCCRSearch, MCCRResult, RepairCandidate
from mpf.memory import MemoryRecord, VersionedMemoryStore
from mpf.provenance import (
    ProvenanceGraph,
    ProvenanceStore,
    ProvenanceTracker,
    open_store,
)
from mpf.reconstruction import (
    CleanContextBuilder,
    CommitResult,
    ContextSnapshot,
)
from mpf.reverification import ReVerifier, VerificationEvidence
from mpf.sandbox import RegenerationResult, SandboxReplayer
from mpf.authorization import (
    AuthorizationDecision,
    AuthorizationDenied,
    AuthorizationGate,
    AuthorizationRequest,
)
from mpf.runtime import MPFRuntime, RuntimeResult
from mpf.tools import (
    ToolExecutionDenied,
    ToolGateway,
    ToolRegistry,
    ToolSpec,
    build_default_registry,
)

__all__ = [
    "MPFConfig",
    "DEFAULT_AUTHORIZATION_POLICY_PATH",
    "DEFAULT_STORAGE_PATH",
    "Authority",
    "combine_authority",
    "make_id",
    "CausalContaminationLocalizer",
    "ContaminationEvidence",
    "LocalizationResult",
    "MCCRSearch",
    "MCCRResult",
    "RepairCandidate",
    "MemoryRecord",
    "VersionedMemoryStore",
    "ProvenanceGraph",
    "ProvenanceStore",
    "ProvenanceTracker",
    "open_store",
    "CleanContextBuilder",
    "CommitResult",
    "ContextSnapshot",
    "ReVerifier",
    "VerificationEvidence",
    "SandboxReplayer",
    "RegenerationResult",
    "AuthorizationDecision",
    "AuthorizationDenied",
    "AuthorizationGate",
    "AuthorizationRequest",
    "MPFRuntime",
    "RuntimeResult",
    "ToolExecutionDenied",
    "ToolGateway",
    "ToolRegistry",
    "ToolSpec",
    "build_default_registry",
]
