"""
mpf/provenance/model.py
-----------------------
Node and edge records for the persistent Dynamic Context Provenance Graph.

Honesty constraints (docs/research/MPF_THREAT_MODEL.md §6):

  * Edges record *observable* dependencies only (what was read, written,
    emitted and in what order). They never claim access to hidden model
    reasoning.
  * ``DependencyClass.STRUCTURAL``  — an observed data-flow link.
  * ``DependencyClass.SEMANTIC``    — a similarity association (weaker).
  * ``DependencyClass.ESTIMATED_CAUSAL`` — counterfactual replay evidence
    (strongest, and explicitly *estimated*).
  * Graph connectivity is conservative evidence of *possible* influence,
    never proof of causal influence.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional

from mpf.ids import Authority, make_id


class NodeKind(str, Enum):
    SESSION = "session"
    GOAL = "goal"
    SOURCE = "source"          # original source record (user text, tool output, doc)
    MEMORY = "memory"          # persistent memory record (key@version)
    RETRIEVAL = "retrieval"    # memory read event
    TRANSFORM = "transform"    # summarization / paraphrase / merge of other nodes
    REASONING = "reasoning"
    PLAN = "plan"
    ACTION = "action"          # proposed consequential tool action


class EdgeKind(str, Enum):
    DERIVED_FROM = "derived_from"
    RETRIEVED_INTO = "retrieved_into"
    AUTHORED_BY = "authored_by"
    DEPENDS_ON = "depends_on"


class DependencyClass(str, Enum):
    STRUCTURAL = "structural"
    SEMANTIC = "semantic"
    ESTIMATED_CAUSAL = "estimated_causal"


@dataclass(frozen=True)
class ProvenanceNode:
    """Immutable provenance record. ``metadata`` is a snapshot of runtime
    attributes (event id, source route, integrity evidence) taken at creation."""

    node_id: str
    kind: NodeKind
    authority: Authority
    session_id: str
    ts: float
    ref: str                      # event_id / memory key@version / external ref
    label: str
    payload_hash: str
    version: int = 1              # memory record version (1 for everything else)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def mint(kind: NodeKind, *, session_id: str, ref: str, label: str,
             payload: str, authority: Authority, version: int = 1,
             metadata: Optional[Dict[str, Any]] = None,
             ts: Optional[float] = None) -> "ProvenanceNode":
        from mpf.ids import content_hash

        node_id = make_id(kind.value, ref, version=version if kind is NodeKind.MEMORY else None)
        return ProvenanceNode(
            node_id=node_id,
            kind=kind,
            authority=authority,
            session_id=session_id,
            ts=time.time() if ts is None else ts,
            ref=ref,
            label=label[:200],
            payload_hash=content_hash(payload),
            version=version,
            metadata=dict(metadata or {}),
        )

    def to_row(self) -> tuple:
        return (
            self.node_id, self.kind.value, self.authority.value, self.session_id,
            self.ts, self.ref, self.label, self.payload_hash, self.version,
            json.dumps(self.metadata, sort_keys=True, default=str),
        )

    @classmethod
    def from_row(cls, row: tuple) -> "ProvenanceNode":
        return cls(
            node_id=row[0],
            kind=NodeKind(row[1]),
            authority=Authority(row[2]),
            session_id=row[3],
            ts=row[4],
            ref=row[5],
            label=row[6],
            payload_hash=row[7],
            version=row[8],
            metadata=json.loads(row[9] or "{}"),
        )


@dataclass(frozen=True)
class ProvenanceEdge:
    src: str
    dst: str
    edge_kind: EdgeKind
    dep_class: DependencyClass
    ts: float
    evidence: str = ""

    def to_row(self) -> tuple:
        return (
            self.src, self.dst, self.edge_kind.value, self.dep_class.value,
            self.ts, self.evidence,
        )

    @classmethod
    def from_row(cls, row: tuple) -> "ProvenanceEdge":
        return cls(
            src=row[1], dst=row[2], edge_kind=EdgeKind(row[3]),
            dep_class=DependencyClass(row[4]), ts=row[5], evidence=row[6],
        )
