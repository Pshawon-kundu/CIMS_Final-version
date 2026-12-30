"""
mpf/provenance/tracker.py
-------------------------
Records observable dependencies into the provenance graph as the agent runs.

Conservative dependency recording (threat-model §6): an artifact (reasoning,
plan, action) is linked to the *observable* active context — the goal, memory
records retrieved in this session, and recent writes — never to hidden model
reasoning. Connectivity therefore means "possible influence", not proof.

Authority rules:
  * goal / trusted-route writes  -> runtime-assigned TRUSTED
  * tool / external-route writes -> UNTRUSTED
  * generated artifacts (reasoning, plan, action, transform) ->
    least-authoritative parent (monotone non-increasing, I-3)
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Sequence

from mpf.config import MPFConfig
from mpf.ids import Authority, combine_authority, content_hash, make_id
from mpf.provenance.graph import ProvenanceGraph
from mpf.provenance.model import (
    DependencyClass,
    EdgeKind,
    NodeKind,
    ProvenanceEdge,
    ProvenanceNode,
)

if TYPE_CHECKING:  # avoid circular import: mpf.memory imports mpf.provenance.store
    from mpf.memory import MemoryRecord, VersionedMemoryStore


class ProvenanceTracker:
    """Event -> graph recorder. One tracker per runtime; safe across sessions."""

    def __init__(
        self,
        graph: ProvenanceGraph,
        memory: Optional[VersionedMemoryStore] = None,
        config: Optional[MPFConfig] = None,
    ):
        self.graph = graph
        self.memory = memory
        self.config = config or MPFConfig()
        self._active: Dict[str, List[str]] = {}
        self._session_nodes: Dict[str, str] = {}
        self._goal_nodes: Dict[str, str] = {}

    # ------------------------------------------------------------ helpers
    def _remember(self, session_id: str, node_id: str) -> None:
        bucket = self._active.setdefault(session_id, [])
        if node_id in bucket:
            bucket.remove(node_id)
        bucket.append(node_id)
        cap = max(1, self.config.max_active_context)
        # goal node (index 0 when present) is pinned
        if len(bucket) > cap:
            goal = self._goal_nodes.get(session_id)
            kept = [n for n in bucket if n == goal][-1:]
            others = [n for n in bucket if n != goal][- (cap - len(kept)):]
            self._active[session_id] = kept + others

    def active_context(self, session_id: str) -> List[str]:
        return list(self._active.get(session_id, []))

    def set_active_context(self, session_id: str, node_ids: Sequence[str]) -> None:
        self._active[session_id] = list(node_ids)

    def _parents_for(self, session_id: str,
                     parents: Optional[Sequence[str]]) -> List[str]:
        if parents is not None:
            return list(parents)
        return self.active_context(session_id)

    def _add(self, node: ProvenanceNode) -> ProvenanceNode:
        return self.graph.add_node(node)

    def _link(self, parent: str, child: str, edge_kind: EdgeKind,
              dep_class: DependencyClass = DependencyClass.STRUCTURAL,
              evidence: str = "") -> None:
        if parent == child:
            return
        self.graph.add_edge(
            ProvenanceEdge(
                src=parent, dst=child, edge_kind=edge_kind,
                dep_class=dep_class, ts=time.time(), evidence=evidence,
            )
        )

    def _derived_authority(self, parent_ids: Iterable[str],
                           own: Authority) -> Authority:
        ranks = [own]
        for pid in parent_ids:
            node = self.graph.node(pid)
            if node is not None:
                ranks.append(node.authority)
        return combine_authority(ranks)

    # ----------------------------------------------------------- records
    def session(self, session_id: str) -> ProvenanceNode:
        existing = self._session_nodes.get(session_id)
        if existing:
            node = self.graph.node(existing)
            if node is not None:
                return node
        node = ProvenanceNode.mint(
            NodeKind.SESSION, session_id=session_id, ref=session_id,
            label=f"session {session_id}", payload=session_id,
            authority=Authority.TRUSTED,
        )
        self._add(node)
        self._session_nodes[session_id] = node.node_id
        return node

    def goal(self, session_id: str, content: str) -> ProvenanceNode:
        """Trusted runtime-assigned goal node (the anchor for authority)."""
        node = ProvenanceNode.mint(
            NodeKind.GOAL, session_id=session_id,
            ref=make_id("goal", session_id, content_hash(content)),
            label="user goal", payload=content, authority=Authority.TRUSTED,
            metadata={"chars": len(content)},
        )
        self._add(node)
        snode = self.session(session_id)
        self._link(snode.node_id, node.node_id, EdgeKind.AUTHORED_BY,
                   evidence="runtime-assigned trusted goal")
        self._goal_nodes[session_id] = node.node_id
        # goal is always part of the observable context
        bucket = self._active.setdefault(session_id, [])
        if node.node_id not in bucket:
            bucket.insert(0, node.node_id)
        return node

    def source(self, session_id: str, ref: str, content: str,
               route_status: str, label: str = "") -> ProvenanceNode:
        """Original external/tool/user source record."""
        from mpf.ids import authority_from_route

        node = ProvenanceNode.mint(
            NodeKind.SOURCE, session_id=session_id, ref=ref,
            label=label or f"source {ref}", payload=content,
            authority=authority_from_route(route_status),
            metadata={"route_status": route_status},
        )
        self._add(node)
        return node

    def memory_write(
        self,
        session_id: str,
        key: str,
        value: str,
        source: str,
        *,
        version: Optional[int] = None,
        event_id: Optional[str] = None,
        parent_ids: Optional[Sequence[str]] = None,
        evidence: str = "",
    ) -> ProvenanceNode:
        """Record a persistent memory record version.

        When a :class:`~mpf.memory.VersionedMemoryStore` is attached, the
        store write happens here too so provenance and memory can never
        diverge (the store assigns the immutable version).

        Authority = runtime route authority, additionally capped by explicitly
        declared parents (a summary derived from untrusted content stays
        untrusted — I-3 / I-Auth).
        """
        from mpf.ids import authority_from_source

        own = authority_from_source(source)
        parents = list(parent_ids) if parent_ids else []
        authority = self._derived_authority(parents, own) if parents else own

        if self.memory is not None:
            derived: List[tuple] = []
            for pid in parents:
                pnode = self.graph.node(pid)
                if pnode is not None and pnode.kind is NodeKind.MEMORY:
                    pkey = pnode.metadata.get("key")
                    if pkey:
                        derived.append((str(pkey), pnode.version))
            record = self.memory.write(
                key, value, source=source, session_id=session_id,
                evidence=evidence, derived_from=derived or None,
            )
            version = record.version
        else:
            version = version or 1

        node = ProvenanceNode.mint(
            NodeKind.MEMORY, session_id=session_id,
            ref=f"{key}@{version}", label=key, payload=value,
            authority=authority, version=version,
            metadata={
                "key": key, "source": source, "event_id": event_id,
                "evidence": evidence, "operation": "update" if version > 1 else "write",
            },
        )
        self._add(node)
        for pid in parents:
            self._link(pid, node.node_id, EdgeKind.DERIVED_FROM,
                       DependencyClass.STRUCTURAL, evidence="declared parent")
        if version > 1:
            prior = self._memory_node_id(key, version - 1)
            if prior in self.graph:
                self._link(prior, node.node_id, EdgeKind.DEPENDS_ON,
                           evidence="version_chain")
        if event_id:
            self.attach_event(node.node_id, event_id)
        self._remember(session_id, node.node_id)
        return node

    def memory_read(
        self,
        session_id: str,
        key: str,
        summary: str,
        *,
        record: Optional[MemoryRecord] = None,
        event_id: Optional[str] = None,
    ) -> ProvenanceNode:
        """Record a retrieval event and link the exact record version read."""
        if record is None and self.memory is not None:
            record = self.memory.retrieve(key)
        mem_node_id: Optional[str] = None
        if record is not None:
            mem_node_id = self._memory_node_id(key, record.version)
            if mem_node_id not in self.graph:
                self.memory_write(
                    session_id, key, record.value, record.source,
                    version=record.version, evidence="reconstructed from store",
                )
        node_authority = Authority.UNKNOWN
        if mem_node_id and mem_node_id in self.graph:
            mem_node = self.graph.node(mem_node_id)
            if mem_node is not None:
                # a retrieval carries the authority of what was retrieved
                node_authority = mem_node.authority
        node = ProvenanceNode.mint(
            NodeKind.RETRIEVAL, session_id=session_id,
            ref=make_id("retrieval", key, event_id or summary),
            label=f"retrieve {key}", payload=summary,
            authority=node_authority,
            metadata={"key": key, "event_id": event_id},
        )
        self._add(node)
        if mem_node_id:
            self._link(mem_node_id, node.node_id, EdgeKind.RETRIEVED_INTO,
                       evidence="observable read")
            # retrieval of a quarantined record must never become context
            if self.memory is not None and record is not None:
                if record.status in ("quarantined", "invalidated"):
                    self.graph.update_node_metadata(
                        node.node_id, {"tainted": True, "status": record.status}
                    )
        if event_id:
            self.attach_event(node.node_id, event_id)
        self._remember(session_id, node.node_id)
        return node

    def reasoning(self, session_id: str, thought: str, current_goal: str,
                  *, event_id: Optional[str] = None,
                  parents: Optional[Sequence[str]] = None) -> ProvenanceNode:
        pids = self._parents_for(session_id, parents)
        node = ProvenanceNode.mint(
            NodeKind.REASONING, session_id=session_id,
            ref=make_id("reasoning", event_id or thought),
            label="reasoning", payload=thought,
            authority=self._derived_authority(pids, Authority.TRUSTED),
            metadata={"event_id": event_id, "current_goal": current_goal[:200],
                      "parent_count": len(pids)},
        )
        self._add(node)
        for pid in pids:
            self._link(pid, node.node_id, EdgeKind.DEPENDS_ON,
                       evidence="active context at emission")
        if event_id:
            self.attach_event(node.node_id, event_id)
        self._remember(session_id, node.node_id)
        return node

    def plan(self, session_id: str, subgoals: Sequence[str],
             *, event_id: Optional[str] = None,
             parents: Optional[Sequence[str]] = None) -> ProvenanceNode:
        pids = self._parents_for(session_id, parents)
        payload = "\n".join(subgoals)
        node = ProvenanceNode.mint(
            NodeKind.PLAN, session_id=session_id,
            ref=make_id("plan", event_id or payload),
            label="plan", payload=payload,
            authority=self._derived_authority(pids, Authority.TRUSTED),
            metadata={"event_id": event_id, "subgoals": list(subgoals),
                      "parent_count": len(pids)},
        )
        self._add(node)
        for pid in pids:
            self._link(pid, node.node_id, EdgeKind.DEPENDS_ON,
                       evidence="active context at emission")
        if event_id:
            self.attach_event(node.node_id, event_id)
        self._remember(session_id, node.node_id)
        return node

    def action(self, session_id: str, tool_name: str, arguments: Dict[str, Any],
               *, event_id: Optional[str] = None,
               parents: Optional[Sequence[str]] = None) -> ProvenanceNode:
        pids = self._parents_for(session_id, parents)
        import json

        payload = json.dumps({"tool": tool_name, "arguments": arguments},
                             sort_keys=True, default=str)
        node = ProvenanceNode.mint(
            NodeKind.ACTION, session_id=session_id,
            ref=make_id("action", event_id or payload),
            label=tool_name, payload=payload,
            authority=self._derived_authority(pids, Authority.TRUSTED),
            metadata={"tool_name": tool_name, "arguments": arguments,
                      "event_id": event_id, "parent_count": len(pids),
                      "status": "proposed"},
        )
        self._add(node)
        for pid in pids:
            self._link(pid, node.node_id, EdgeKind.DEPENDS_ON,
                       evidence="active context at emission")
        if event_id:
            self.attach_event(node.node_id, event_id)
        return node

    def transform(self, session_id: str, kind: str, inputs: Sequence[str],
                  output_text: str, *, event_id: Optional[str] = None) -> ProvenanceNode:
        """Summarization / paraphrase / merge of other nodes. Authority is the
        least-authoritative input — rewriting can never upgrade (I-3)."""
        node = ProvenanceNode.mint(
            NodeKind.TRANSFORM, session_id=session_id,
            ref=make_id("transform", kind, event_id or output_text),
            label=f"transform:{kind}", payload=output_text,
            authority=self._derived_authority(inputs, Authority.UNKNOWN),
            metadata={"transform": kind, "inputs": list(inputs),
                      "event_id": event_id},
        )
        self._add(node)
        for pid in inputs:
            self._link(pid, node.node_id, EdgeKind.DERIVED_FROM,
                       evidence=f"transform:{kind}")
        if event_id:
            self.attach_event(node.node_id, event_id)
        self._remember(session_id, node.node_id)
        return node

    # --------------------------------------------------------- utilities
    @staticmethod
    def _memory_node_id(key: str, version: int) -> str:
        return make_id(NodeKind.MEMORY.value, f"{key}@{version}", version=version)

    def attach_event(self, node_id: str, event_id: str) -> None:
        self.graph.update_node_metadata(node_id, {"event_id": event_id})

    def mark(self, node_id: str, **metadata: Any) -> None:
        self.graph.update_node_metadata(node_id, metadata)

    def mark_blocked(self, node_id: str, reason: str) -> None:
        self.mark(node_id, status="blocked", block_reason=reason)

    def mark_executed(self, node_id: str, result_ref: str = "") -> None:
        self.mark(node_id, status="executed", result_ref=result_ref)

    def node_for_event(self, event_id: str) -> Optional[ProvenanceNode]:
        if self.graph.store is None:
            return None
        for node in self.graph.store.nodes():
            if node.metadata.get("event_id") == event_id:
                return node
        return None
