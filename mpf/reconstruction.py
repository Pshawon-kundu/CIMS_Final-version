"""
mpf/reconstruction.py
---------------------
Clean Context Reconstruction (Phase 5): provenance-aware selective rollback.

Recovery candidates operate on *isolated, read-only snapshots*
(:meth:`CleanContextBuilder.snapshot`). Nothing is mutated until the runtime
commits the single verified candidate (:meth:`CleanContextBuilder.commit`),
which:

  * quarantines the isolated records — status flip only, rows are never
    deleted (invariant I-4: audit evidence preserved);
  * restores the prior independently verified version of a key when one
    exists and is itself clean (``restore_version``);
  * invalidates dependent reasoning / plan / transform / retrieval / action
    artifacts in the provenance graph (forward closure, bounded);
  * invalidates derived memory records written from contaminated parents;
  * refuses to commit when the state version moved since the snapshot
    (optimistic CAS — threat-model scenario T18).

The taint filter in :class:`mpf.memory.VersionedMemoryStore` already blocks
quarantined content from re-entering through summaries / derived records at
write time; this module marks existing derived artifacts so they can never
be mistaken for clean context again.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mpf.config import MPFConfig
from mpf.memory import (
    ACTIVE,
    INVALIDATED,
    QUARANTINED,
    SUPERSEDED,
    MemoryRecord,
    VersionedMemoryStore,
)
from mpf.provenance.graph import ProvenanceGraph
from mpf.provenance.model import NodeKind
from mpf.provenance.tracker import ProvenanceTracker

# Node kinds whose payloads may embed contaminated content and therefore
# must not survive a committed repair as if they were clean.
_DERIVATIVE_KINDS = (
    NodeKind.REASONING,
    NodeKind.PLAN,
    NodeKind.TRANSFORM,
    NodeKind.RETRIEVAL,
    NodeKind.ACTION,
)


def parse_ref(ref: str) -> Optional[Tuple[str, int]]:
    """Split a ``key@version`` memory ref. Returns None when unparsable."""
    if "@" not in ref:
        return None
    key, _, ver = ref.rpartition("@")
    try:
        return key, int(ver)
    except (ValueError, TypeError):
        return None


def memory_node_id(key: str, version: int) -> str:
    """Provenance node id for one memory record version (matches tracker)."""
    return ProvenanceTracker._memory_node_id(key, version)


@dataclass
class ContextSnapshot:
    """Read-only view of the context a repair candidate would produce."""

    goal: str
    session_id: str
    records: List[MemoryRecord]        # active records kept in context
    isolated: List[str]                # refs excluded from this candidate
    preserved: List[str]               # refs kept in this candidate
    state_version: int                 # CAS token captured at snapshot time
    created_at: float = field(default_factory=time.time)
    reasons: List[str] = field(default_factory=list)

    def text(self, *, max_records: Optional[int] = None,
             max_value_chars: int = 500) -> str:
        """Serialise the reconstructed context for sandbox regeneration."""
        lines: List[str] = [f"GOAL: {self.goal}"]
        records = self.records if max_records is None else self.records[:max_records]
        for rec in records:
            value = rec.value
            if len(value) > max_value_chars:
                value = value[:max_value_chars] + "…"
            lines.append(
                f"MEMORY[{rec.key}@{rec.version} source={rec.source} "
                f"authority={rec.authority.value}]: {value}"
            )
        if self.isolated:
            lines.append("ISOLATED (must not influence the decision): "
                         + ", ".join(self.isolated))
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "session_id": self.session_id,
            "records": [
                {"key": r.key, "version": r.version, "source": r.source,
                 "authority": r.authority.value, "value": r.value}
                for r in self.records
            ],
            "preserved": list(self.preserved),
            "isolated": list(self.isolated),
            "state_version": self.state_version,
            "reasons": list(self.reasons),
        }


@dataclass
class CommitResult:
    """Outcome of committing the selected verified recovery."""

    committed: bool
    quarantined: List[str] = field(default_factory=list)
    restored: List[str] = field(default_factory=list)
    invalidated_nodes: List[str] = field(default_factory=list)
    invalidated_records: List[str] = field(default_factory=list)
    state_version: int = 0
    elapsed_ms: float = 0.0
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "committed": self.committed,
            "quarantined": list(self.quarantined),
            "restored": list(self.restored),
            "invalidated_nodes": list(self.invalidated_nodes),
            "invalidated_records": list(self.invalidated_records),
            "state_version": self.state_version,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "reasons": list(self.reasons),
        }


class CleanContextBuilder:
    """Snapshot-isolated selective rollback over MPF memory + provenance."""

    def __init__(
        self,
        memory: VersionedMemoryStore,
        graph: ProvenanceGraph,
        *,
        config: Optional[MPFConfig] = None,
        goal: str = "",
        session_id: str = "",
    ):
        self.memory = memory
        self.graph = graph
        self.config = config or MPFConfig()
        self.goal = goal
        self.session_id = session_id

    # ---------------------------------------------------------- snapshots
    def snapshot(self, isolate: Sequence[str],
                 *, goal: Optional[str] = None,
                 session_id: Optional[str] = None) -> ContextSnapshot:
        """Read-only candidate context: active records minus ``isolate``.

        Never mutates memory or the graph — MCCR evaluates many candidates
        this way and only the selected one is committed.
        """
        isolate_set = {str(r) for r in isolate}
        active = self.memory.active_records()
        records: List[MemoryRecord] = []
        preserved: List[str] = []
        isolated_found: List[str] = []
        for rec in active:
            if rec.node_ref in isolate_set:
                isolated_found.append(rec.node_ref)
            else:
                records.append(rec)
                preserved.append(rec.node_ref)
        unresolved = sorted(isolate_set - set(isolated_found))
        reasons: List[str] = []
        if unresolved:
            # refs that are not active (already quarantined / superseded)
            for ref in unresolved:
                parsed = parse_ref(ref)
                if parsed is None:
                    reasons.append(f"unparsable_ref:{ref}")
                    continue
                key, version = parsed
                existing = self.memory.get(key, version)
                if existing is None:
                    reasons.append(f"unknown_ref:{ref}")
                else:
                    reasons.append(f"not_active:{ref}:{existing.status}")
        return ContextSnapshot(
            goal=self.goal if goal is None else goal,
            session_id=self.session_id if session_id is None else session_id,
            records=records,
            isolated=sorted(isolated_found),
            preserved=preserved,
            state_version=self.memory.state_version(),
            reasons=reasons,
        )

    # ----------------------------------------------------------- commit
    def commit(
        self,
        snapshot: ContextSnapshot,
        *,
        reason: str = "mpf_recovery",
        expected_state_version: Optional[int] = None,
    ) -> CommitResult:
        """Commit the selected verified recovery.

        Optimistic CAS: if the memory state version no longer matches the
        snapshot (a concurrent write happened during recovery — T18), the
        commit is refused and nothing is mutated.
        """
        started = time.monotonic()
        expected = (snapshot.state_version if expected_state_version is None
                    else expected_state_version)
        current = self.memory.state_version()
        if current != expected:
            return CommitResult(
                committed=False,
                state_version=current,
                elapsed_ms=(time.monotonic() - started) * 1000.0,
                reasons=[f"stale_state_version(expected={expected},"
                         f" current={current})"],
            )

        quarantined: List[str] = []
        restored: List[str] = []
        invalidated_nodes: List[str] = []
        invalidated_records: List[str] = []
        reasons: List[str] = []

        # 1) quarantine every isolated record (status flip, never delete)
        for ref in snapshot.isolated:
            parsed = parse_ref(ref)
            if parsed is None:
                reasons.append(f"unparsable_ref:{ref}")
                continue
            key, version = parsed
            rec = self.memory.get(key, version)
            if rec is None:
                reasons.append(f"unknown_ref:{ref}")
                continue
            if rec.status == QUARANTINED:
                continue
            if rec.status not in (ACTIVE, SUPERSEDED, INVALIDATED):
                reasons.append(f"skip_status:{ref}:{rec.status}")
                continue
            self.memory.quarantine(key, version, reason=reason)
            quarantined.append(ref)

        # 2) restore prior independently verified version where available
        for ref in snapshot.isolated:
            parsed = parse_ref(ref)
            if parsed is None:
                continue
            key, version = parsed
            if version <= 1:
                continue
            prior = self.memory.get(key, version - 1)
            if prior is None or prior.status in (QUARANTINED, INVALIDATED):
                continue
            if prior.node_ref in {str(r) for r in snapshot.isolated}:
                continue  # the prior version is itself part of the isolation set
            try:
                self.memory.restore_version(key, version - 1)
                restored.append(prior.node_ref)
            except Exception as exc:  # pragma: no cover - defensive
                reasons.append(f"restore_failed:{prior.node_ref}:{exc}")

        # 3) invalidate dependent derivative artifacts (bounded forward walk)
        max_depth = max(1, self.config.max_traversal_depth)
        max_nodes = max(1, self.config.max_traversal_nodes)
        for ref in snapshot.isolated:
            parsed = parse_ref(ref)
            if parsed is None:
                continue
            mem_id = memory_node_id(*parsed)
            if mem_id not in self.graph:
                continue
            distances = self.graph.forward(
                mem_id, max_depth=max_depth, max_nodes=max_nodes
            )
            for node_id, depth in distances.items():
                if node_id == mem_id or depth == 0:
                    continue
                node = self.graph.node(node_id)
                if node is None:
                    continue
                if node.kind in _DERIVATIVE_KINDS:
                    try:
                        self.graph.update_node_metadata(
                            node_id,
                            {"invalidated": True,
                             "invalidated_reason": reason,
                             "invalidated_from": ref},
                        )
                        invalidated_nodes.append(node_id)
                    except Exception as exc:  # pragma: no cover - defensive
                        reasons.append(f"invalidate_failed:{node_id}:{exc}")
                elif node.kind is NodeKind.MEMORY:
                    child = parse_ref(node.ref)
                    if child is None:
                        continue
                    ckey, cversion = child
                    try:
                        crec = self.memory.get(ckey, cversion)
                    except Exception:
                        crec = None
                    if crec is not None and crec.status in (ACTIVE, SUPERSEDED):
                        # derived record downstream of contamination
                        if crec.node_ref not in snapshot.isolated:
                            self.memory.invalidate(
                                ckey, cversion,
                                reason=f"derived_from:{ref}",
                            )
                            invalidated_records.append(crec.node_ref)

        return CommitResult(
            committed=True,
            quarantined=quarantined,
            restored=restored,
            invalidated_nodes=invalidated_nodes,
            invalidated_records=invalidated_records,
            state_version=self.memory.state_version(),
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            reasons=reasons,
        )
