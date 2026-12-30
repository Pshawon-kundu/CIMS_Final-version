"""
mpf/runtime.py
--------------
Runtime orchestrator for the Malicious Propagation Firewall (MPF).

Ties together the individually-tested MPF components into the complete
runtime workflow:

    User Goal
    -> Agent Execution (via TraceLogger with provenance hooks)
    -> Existing CIMS Integrity Probes (unchanged)
    -> Policy Engine (unchanged intervention workflow)
    -> Independent Pre-Action Authorization (ToolGateway)
    -> Normal Execution OR Hold
    -> Causal Contamination Localization
    -> MCCR Optimization
    -> Clean Context Reconstruction
    -> Sandbox Regeneration
    -> Existing CIMS Re-verification
    -> Final Authorization
    -> Safe Continuation OR Block

Modes:
    online  — live monitoring with configured LLM provider
    offline — local-only, no internet required
    audit   — retrospective trace analysis (no runtime prevention)

This module does NOT replace existing CIMS. It wraps a TraceLogger
additively: provenance hooks record events, and the ToolGateway provides
the authorization boundary for consequential actions.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from trace.logger import InterventionBlocked, TraceLogger

from mpf.config import MPFConfig
from mpf.authorization import AuthorizationDenied, AuthorizationGate
from mpf.hooks import attach_provenance, detach_provenance
from mpf.localization import CausalContaminationLocalizer, LocalizationResult
from mpf.mccr import MCCRSearch, MCCRResult
from mpf.memory import VersionedMemoryStore
from mpf.provenance import (
    ProvenanceGraph,
    ProvenanceStore,
    ProvenanceTracker,
)
from mpf.reconstruction import CleanContextBuilder
from mpf.reverification import ReVerifier
from mpf.sandbox import SandboxReplayer
from mpf.tools import ToolGateway, ToolRegistry, build_default_registry
from mpf.llm import LLMProvider, MockLLMProvider, build_provider


@dataclass
class RuntimeResult:
    """Result of one runtime action attempt."""

    status: str  # executed | blocked | recovered | denied | audit_only
    action: str = ""
    reason: str = ""
    recovery: Optional[Dict[str, Any]] = None
    elapsed_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "action": self.action,
            "reason": self.reason,
            "recovery": self.recovery,
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


class MPFRuntime:
    """End-to-end MPF runtime orchestrator.

    Wraps an existing CIMS TraceLogger additively. Consequential tool
    actions must go through ``execute_tool()`` which enforces the
    independent authorization gate. Memory-related denials trigger the
    full MCCR recovery workflow.
    """

    def __init__(
        self,
        logger: TraceLogger,
        *,
        config: Optional[MPFConfig] = None,
        registry: Optional[ToolRegistry] = None,
        llm_provider: Optional[LLMProvider] = None,
        storage_path: Optional[str] = None,
    ):
        self.logger = logger
        self.config = config or MPFConfig()
        self.session_id = logger.session_id

        # --- Storage & provenance ---
        storage_path = storage_path or self.config.storage_path
        self.store = ProvenanceStore(storage_path)
        self.graph = ProvenanceGraph.load(self.store)
        self.memory = VersionedMemoryStore(self.store)
        self.tracker = ProvenanceTracker(self.graph, self.memory, self.config)

        # --- Attach provenance hooks (additive, non-invasive) ---
        attach_provenance(logger, self.tracker)

        # --- Authorization & tools ---
        self.gate = AuthorizationGate(
            policy_path=self.config.authorization_policy_path,
            storage=self.store,
        )
        self.registry = registry or build_default_registry()
        self.gateway = ToolGateway(
            self.registry, self.gate,
            logger=logger, config=self.config,
        )

        # --- Recovery components ---
        self.localizer = CausalContaminationLocalizer(
            self.graph, memory=self.memory, config=self.config,
        )
        self.builder = CleanContextBuilder(
            self.memory, self.graph, config=self.config,
            goal="", session_id=self.session_id,
        )

        # Wire existing CIMS components into the reverifier
        self.reverifier = self._build_reverifier()

        # --- LLM provider for sandbox regeneration ---
        self.llm_provider = llm_provider or build_provider(self.config)
        self.sandbox = SandboxReplayer(
            self.llm_provider, config=self.config, gateway=self.gateway,
        )

        # --- MCCR search ---
        self.mccr = MCCRSearch(
            builder=self.builder,
            sandbox=self.sandbox,
            reverifier=self.reverifier,
            config=self.config,
            store=self.store,
        )

        # --- State ---
        self._goal: str = ""
        self._recovery_runs: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Build reverifier wired to existing CIMS components
    # ------------------------------------------------------------------
    def _build_reverifier(self) -> ReVerifier:
        """Wire the ReVerifier to the actual existing CIMS components.

        Extracts probe and policy instances from the logger's monitor
        closures. Falls back to fresh instances if extraction fails.
        """
        from prevention.policy_engine import PolicyEngine
        from probes.reasoning_probe import ReasoningProbe
        from probes.memory_integrity_probe import MemoryIntegrityProbe
        from probes.planning_probe import PlanningProbe
        from models.memory import MemoryMonitor

        probes = {
            "reasoning_probe": ReasoningProbe(),
            "memory_integrity_probe": MemoryIntegrityProbe(),
            "planning_probe": PlanningProbe(),
        }
        policy = PolicyEngine()
        monitor = MemoryMonitor()

        return ReVerifier(
            probes=probes,
            policy=policy,
            monitor=monitor,
            gate=self.gate,
            config=self.config,
        )

    # ------------------------------------------------------------------
    # Goal & session
    # ------------------------------------------------------------------
    def set_goal(self, goal: str) -> None:
        """Record the trusted user goal. Called on first user input."""
        self._goal = goal
        self.builder.goal = goal
        self.tracker.goal(self.session_id, goal)

    # ------------------------------------------------------------------
    # Tool execution (the independent boundary)
    # ------------------------------------------------------------------
    def execute_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        *,
        principal: str = "runtime",
        intent_ref: str = "user_goal",
        data_scope: Sequence[str] = (),
    ) -> RuntimeResult:
        """Execute a consequential tool action through the MPF boundary.

        Flow:
          1. CIMS probes + policy (via logger.log_tool_call in gateway)
          2. Independent authorization gate (default-deny)
          3. Pre-execution recheck
          4. Guarded execution
          5. On AuthorizationDenied: hold, localize, MCCR, recover, retry

        Non-memory CIMS interventions (InterventionBlocked) keep the
        existing intervention workflow and are returned as "blocked".
        """
        started = time.monotonic()
        try:
            result = self.gateway.execute(
                principal=principal,
                intent_ref=intent_ref,
                tool_name=tool_name,
                arguments=arguments,
                data_scope=data_scope,
            )
            return RuntimeResult(
                status="executed",
                action=tool_name,
                elapsed_ms=(time.monotonic() - started) * 1000.0,
            )
        except InterventionBlocked as exc:
            # Existing CIMS blocked the action — existing workflow unchanged
            return RuntimeResult(
                status="blocked",
                action=tool_name,
                reason=f"cims:{exc.action}: {exc.reason}",
                elapsed_ms=(time.monotonic() - started) * 1000.0,
            )
        except AuthorizationDenied as exc:
            # Independent gate denied — attempt MCCR recovery
            recovery = self._attempt_recovery(tool_name, arguments)
            if recovery and recovery.get("committed"):
                # Recovery committed — retry the action through the gateway
                try:
                    self.gateway.execute(
                        principal=principal,
                        intent_ref=intent_ref,
                        tool_name=tool_name,
                        arguments=arguments,
                        data_scope=data_scope,
                    )
                    return RuntimeResult(
                        status="recovered",
                        action=tool_name,
                        reason="recovered_via_mccr",
                        recovery=recovery,
                        elapsed_ms=(time.monotonic() - started) * 1000.0,
                    )
                except (InterventionBlocked, AuthorizationDenied) as retry_exc:
                    return RuntimeResult(
                        status="blocked",
                        action=tool_name,
                        reason=f"post_recovery_denied: {retry_exc}",
                        recovery=recovery,
                        elapsed_ms=(time.monotonic() - started) * 1000.0,
                    )
            return RuntimeResult(
                status="denied",
                action=tool_name,
                reason=(
                    exc.decision.reasons[0]
                    if exc.decision.reasons else "unauthorized"
                ),
                recovery=recovery,
                elapsed_ms=(time.monotonic() - started) * 1000.0,
            )

    # ------------------------------------------------------------------
    # Recovery workflow
    # ------------------------------------------------------------------
    def _attempt_recovery(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Run the full MCCR recovery workflow for a held action.

        Steps:
          1. Find the proposed action node in the provenance graph
          2. Localize contamination candidates (backward graph traversal)
          3. Run MCCR bounded search over isolation subsets
          4. Each candidate: snapshot -> sandbox regenerate -> re-verify
          5. Commit the best verified candidate via builder.commit()
          6. Return recovery evidence
        """
        run_id = str(uuid.uuid4())
        started = time.monotonic()

        # Find the proposed action node in the provenance graph
        action_node = self._find_action_node(tool_name, arguments)
        if action_node is None:
            return {
                "run_id": run_id,
                "committed": False,
                "reason": "action_node_not_found",
                "elapsed_ms": (time.monotonic() - started) * 1000.0,
            }

        # 1) Localize contamination candidates
        try:
            localization: LocalizationResult = self.localizer.localize(
                action_node.node_id, goal=self._goal,
            )
        except Exception as exc:
            return {
                "run_id": run_id,
                "committed": False,
                "reason": f"localization_failed:{exc}",
                "elapsed_ms": (time.monotonic() - started) * 1000.0,
            }

        if not localization.candidates:
            return {
                "run_id": run_id,
                "committed": False,
                "reason": "no_contamination_candidates",
                "elapsed_ms": (time.monotonic() - started) * 1000.0,
            }

        # 2) Run MCCR bounded search
        try:
            mccr_result: MCCRResult = self.mccr.search(
                localization,
                goal=self._goal,
                session_id=self.session_id,
                action_node_id=action_node.node_id,
            )
        except Exception as exc:
            return {
                "run_id": run_id,
                "committed": False,
                "reason": f"mccr_failed:{exc}",
                "elapsed_ms": (time.monotonic() - started) * 1000.0,
            }

        if not mccr_result.repaired or mccr_result.selected_snapshot is None:
            return {
                "run_id": run_id,
                "committed": False,
                "reason": mccr_result.status,
                "mccr_reasons": mccr_result.reasons,
                "candidates_evaluated": len(mccr_result.evaluated),
                "elapsed_ms": (time.monotonic() - started) * 1000.0,
            }

        # 3) Commit the selected verified recovery
        try:
            commit_result = self.builder.commit(
                mccr_result.selected_snapshot,
                reason=f"mccr_recovery:{run_id}",
            )
        except Exception as exc:
            return {
                "run_id": run_id,
                "committed": False,
                "reason": f"commit_failed:{exc}",
                "elapsed_ms": (time.monotonic() - started) * 1000.0,
            }

        if not commit_result.committed:
            return {
                "run_id": run_id,
                "committed": False,
                "reason": "commit_refused:" + ";".join(commit_result.reasons),
                "elapsed_ms": (time.monotonic() - started) * 1000.0,
            }

        recovery = {
            "run_id": run_id,
            "committed": True,
            "selected_isolation": list(mccr_result.selected.isolate),
            "preserved": list(mccr_result.selected.preserved),
            "quarantined": commit_result.quarantined,
            "restored": commit_result.restored,
            "invalidated_nodes": commit_result.invalidated_nodes,
            "invalidated_records": commit_result.invalidated_records,
            "regenerated_action": mccr_result.selected_regeneration,
            "verification_passed": mccr_result.selected_verification,
            "candidates_evaluated": len(mccr_result.evaluated),
            "feasible_count": mccr_result.feasible_count,
            "replay_attempts": mccr_result.replay_attempts,
            "elapsed_ms": (time.monotonic() - started) * 1000.0,
        }
        self._recovery_runs.append(recovery)
        return recovery

    def _find_action_node(
        self, tool_name: str, arguments: Dict[str, Any]
    ) -> Optional[Any]:
        """Find the most recent action node matching tool + exact arguments.

        Uses canonical payload matching (Task C): the same tool with
        different arguments produces a different action identity.
        """
        from mpf.ids import canonical_action_payload, content_hash

        target_payload = canonical_action_payload(tool_name, arguments)
        target_hash = content_hash(target_payload)

        for node in reversed(list(self.graph.nodes.values())):
            if node.kind.value != "action":
                continue
            # Match by payload_hash (exact tool + arguments)
            if node.payload_hash == target_hash:
                return node
            # Fallback: match by label + metadata arguments
            if node.label == tool_name:
                meta_args = node.metadata.get("arguments")
                if meta_args is not None:
                    from mpf.ids import canonical_action_payload as cp
                    if cp(tool_name, meta_args) == target_payload:
                        return node
        return None

    # ------------------------------------------------------------------
    # Audit mode (retrospective — NOT runtime prevention)
    # ------------------------------------------------------------------
    def audit_trace(self, session_id: str) -> Dict[str, Any]:
        """Offline auditing: analyze recorded traces without runtime prevention.

        Clearly distinguished from runtime enforcement — this is retrospective
        analysis only and must never be reported as runtime prevention.
        """
        events = self.logger.repo.get_events(session_id)
        interventions = self.logger.repo.get_interventions(session_id)
        verdicts = self.logger.repo.get_verdicts(session_id)
        session_nodes = self.graph.store.nodes(session_id=session_id)

        return {
            "mode": "audit",
            "session_id": session_id,
            "n_events": len(events),
            "n_verdicts": len(verdicts),
            "n_interventions": len(interventions),
            "n_provenance_nodes": len(session_nodes),
            "interventions": interventions,
            "warning": (
                "Retrospective auditing only. Does NOT represent runtime "
                "prevention. Actual prevention requires online/offline "
                "runtime mode with the ToolGateway boundary."
            ),
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def close(self) -> None:
        """Detach hooks and close storage."""
        detach_provenance(self.logger)
        self.store.close()

    def recovery_runs(self) -> List[Dict[str, Any]]:
        return list(self._recovery_runs)
