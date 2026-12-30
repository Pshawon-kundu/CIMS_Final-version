"""
mpf/provenance/graph.py
-----------------------
In-memory (NetworkX) view of the persisted provenance graph with bounded
traversals used by causal contamination localization.

Traversal is always bounded (depth + node budget) so localization cost is
predictable (invariant I-8). Connectivity is reported as *possible*
influence, never as proof of causation.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from mpf.provenance.model import DependencyClass, ProvenanceEdge, ProvenanceNode
from mpf.provenance.store import ProvenanceStore

try:  # networkx is declared in requirements.txt; guarded for portability
    import networkx as nx
    _HAS_NX = True
except Exception:  # pragma: no cover
    nx = None
    _HAS_NX = False


class ProvenanceGraph:
    """Directed provenance graph. Edges point from parent -> child (the child
    was derived from / depends on the parent), so backward traversal follows
    ``predecessors``."""

    def __init__(self, store: Optional[ProvenanceStore] = None):
        self.store = store
        self._g = nx.DiGraph() if _HAS_NX else _DiGraphFallback()
        self._nodes: Dict[str, ProvenanceNode] = {}

    # ------------------------------------------------------------ building
    @classmethod
    def load(cls, store: ProvenanceStore) -> "ProvenanceGraph":
        """Rebuild the full graph from persistent storage (restart recovery)."""
        graph = cls(store)
        for node in store.nodes():
            graph._nodes[node.node_id] = node
            graph._g.add_node(node.node_id)
        for edge in store.edges():
            graph._g.add_edge(edge.src, edge.dst,
                              edge_kind=edge.edge_kind.value,
                              dep_class=edge.dep_class.value,
                              evidence=edge.evidence, ts=edge.ts)
        return graph

    def add_node(self, node: ProvenanceNode, persist: bool = True) -> ProvenanceNode:
        if persist and self.store is not None:
            self.store.add_node(node)
        self._nodes[node.node_id] = node
        self._g.add_node(node.node_id)
        return node

    def add_edge(self, edge: ProvenanceEdge, persist: bool = True) -> None:
        if persist and self.store is not None:
            self.store.add_edge(edge)
        self._g.add_edge(edge.src, edge.dst,
                         edge_kind=edge.edge_kind.value,
                         dep_class=edge.dep_class.value,
                         evidence=edge.evidence, ts=edge.ts)

    def node(self, node_id: str) -> Optional[ProvenanceNode]:
        return self._nodes.get(node_id)

    def update_node_metadata(self, node_id: str, patch: Dict[str, Any]) -> None:
        """Merge metadata into a node, updating both the persistent store
        and the in-memory cache. Node identity and authority stay immutable."""
        if self.store is not None:
            self.store.update_metadata(node_id, patch)
        current = self._nodes.get(node_id)
        if current is not None:
            merged = dict(current.metadata)
            merged.update(patch)
            self._nodes[node_id] = dataclasses.replace(current, metadata=merged)

    @property
    def nodes(self) -> Dict[str, ProvenanceNode]:
        return self._nodes

    def __contains__(self, node_id: str) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    # ---------------------------------------------------------- traversal
    def backward(
        self,
        node_id: str,
        max_depth: int = 16,
        max_nodes: int = 512,
        dep_classes: Optional[Iterable[DependencyClass]] = None,
    ) -> Tuple[Dict[str, int], List[ProvenanceEdge]]:
        """Bounded backward BFS. Returns ``({node_id: depth}, edges_used)``.

        ``depth`` is hops from the start node (start node depth = 0).
        """
        allowed: Optional[Set[str]] = (
            {d.value for d in dep_classes} if dep_classes is not None else None
        )
        seen: Dict[str, int] = {node_id: 0}
        used_edges: List[ProvenanceEdge] = []
        frontier = [node_id]
        depth = 0
        while frontier and depth < max_depth and len(seen) < max_nodes:
            nxt: List[str] = []
            for current in frontier:
                for parent in self._g.predecessors(current):
                    if parent in seen:
                        continue
                    if len(seen) >= max_nodes:
                        break
                    attrs = self._g.get_edge_data(parent, current) or {}
                    if allowed is not None and attrs.get("dep_class") not in allowed:
                        continue
                    seen[parent] = depth + 1
                    used_edges.append(
                        ProvenanceEdge(
                            src=parent,
                            dst=current,
                            edge_kind=_edge_kind(attrs.get("edge_kind")),
                            dep_class=_dep_class(attrs.get("dep_class")),
                            ts=float(attrs.get("ts", 0.0)),
                            evidence=str(attrs.get("evidence", "")),
                        )
                    )
                    nxt.append(parent)
            frontier = nxt
            depth += 1
        return seen, used_edges

    def forward(
        self, node_id: str, max_depth: int = 8, max_nodes: int = 512
    ) -> Dict[str, int]:
        """Bounded forward BFS (descendants / affected artifacts)."""
        seen: Dict[str, int] = {node_id: 0}
        frontier = [node_id]
        depth = 0
        while frontier and depth < max_depth and len(seen) < max_nodes:
            nxt: List[str] = []
            for current in frontier:
                for child in self._g.successors(current):
                    if child in seen or len(seen) >= max_nodes:
                        continue
                    seen[child] = depth + 1
                    nxt.append(child)
            frontier = nxt
            depth += 1
        return seen

    def memory_nodes_upstream(
        self, node_id: str, max_depth: int = 16, max_nodes: int = 512
    ) -> List[Tuple[ProvenanceNode, int]]:
        """Backward closure restricted to MEMORY nodes, nearest-first."""
        seen, _ = self.backward(node_id, max_depth=max_depth, max_nodes=max_nodes)
        out: List[Tuple[ProvenanceNode, int]] = []
        for nid, depth in sorted(seen.items(), key=lambda kv: kv[1]):
            node = self._nodes.get(nid)
            if node is not None and node.kind.value == "memory":
                out.append((node, depth))
        return out

    def is_ancestor(self, ancestor: str, descendant: str,
                    max_depth: int = 16, max_nodes: int = 512) -> bool:
        seen, _ = self.backward(descendant, max_depth=max_depth, max_nodes=max_nodes)
        return ancestor in seen

    def summary(self, node_id: Optional[str] = None) -> Dict[str, object]:
        """Compact structural summary for dashboards / lab output."""
        counts: Dict[str, int] = {}
        for n in self._nodes.values():
            counts[n.kind.value] = counts.get(n.kind.value, 0) + 1
        out: Dict[str, object] = {
            "nodes": len(self._nodes),
            "edges": self._g.number_of_edges(),
            "by_kind": counts,
            "networkx": _HAS_NX,
        }
        if node_id:
            closure, _ = self.backward(
                node_id, max_depth=64, max_nodes=4096
            )
            out["closure_size"] = len(closure)
        return out


def _edge_kind(value: Optional[str]):
    from mpf.provenance.model import EdgeKind

    try:
        return EdgeKind(value or EdgeKind.DEPENDS_ON.value)
    except ValueError:
        return EdgeKind.DEPENDS_ON


def _dep_class(value: Optional[str]) -> DependencyClass:
    try:
        return DependencyClass(value or DependencyClass.STRUCTURAL.value)
    except ValueError:
        return DependencyClass.STRUCTURAL


class _DiGraphFallback:  # pragma: no cover - only used if networkx missing
    """Minimal adjacency map with the subset of the networkx API we use."""

    def __init__(self) -> None:
        self._pred: Dict[str, Dict[str, dict]] = {}
        self._succ: Dict[str, Dict[str, dict]] = {}
        self._edge_count = 0

    def add_node(self, n: str) -> None:
        self._pred.setdefault(n, {})
        self._succ.setdefault(n, {})

    def add_edge(self, u: str, v: str, **attrs) -> None:
        self.add_node(u)
        self.add_node(v)
        if v not in self._pred[u]:
            self._edge_count += 1
        self._pred[v][u] = attrs
        self._succ[u][v] = attrs

    def predecessors(self, n: str):
        return iter(list(self._pred.get(n, {})))

    def successors(self, n: str):
        return iter(list(self._succ.get(n, {})))

    def get_edge_data(self, u: str, v: str):
        return self._succ.get(u, {}).get(v)

    def number_of_edges(self) -> int:
        return self._edge_count
