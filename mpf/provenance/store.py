"""
mpf/provenance/store.py
-----------------------
SQLite persistence for the MPF: provenance graph, versioned memory,
authorization grant ledger and recovery run records.

Storage is deliberately separate from the existing CIMS trace database
(``data/cims.db``) so that no existing table, schema or query is touched
(invariant I-7). Everything survives process restarts (requirement:
cross-session provenance restoration).

Two classes:

  * ``MpfStorage``       — connection + schema + meta + state-version CAS
  * ``ProvenanceStore``  — nodes/edges API on top of ``MpfStorage``
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from mpf.config import DEFAULT_STORAGE_PATH, MPFConfig
from mpf.provenance.model import (
    DependencyClass,
    EdgeKind,
    ProvenanceEdge,
    ProvenanceNode,
)

SCHEMA_VERSION = "1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS mpf_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mpf_nodes (
    node_id     TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    authority   TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    ts          REAL NOT NULL,
    ref         TEXT NOT NULL,
    label       TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    version     INTEGER NOT NULL,
    metadata    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mpf_nodes_session ON mpf_nodes(session_id);
CREATE INDEX IF NOT EXISTS idx_mpf_nodes_kind    ON mpf_nodes(kind);
CREATE TABLE IF NOT EXISTS mpf_edges (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    src       TEXT NOT NULL,
    dst       TEXT NOT NULL,
    edge_kind TEXT NOT NULL,
    dep_class TEXT NOT NULL,
    ts        REAL NOT NULL,
    evidence  TEXT NOT NULL DEFAULT '',
    UNIQUE (src, dst, edge_kind, dep_class)
);
CREATE INDEX IF NOT EXISTS idx_mpf_edges_dst ON mpf_edges(dst);
CREATE INDEX IF NOT EXISTS idx_mpf_edges_src ON mpf_edges(src);
CREATE TABLE IF NOT EXISTS mpf_memory (
    key          TEXT NOT NULL,
    version      INTEGER NOT NULL,
    value        TEXT NOT NULL,
    source       TEXT NOT NULL,
    authority    TEXT NOT NULL,
    session_id   TEXT,
    ts           REAL NOT NULL,
    status       TEXT NOT NULL,          -- active | superseded | quarantined | invalidated
    content_hash TEXT NOT NULL,
    evidence     TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (key, version)
);
CREATE INDEX IF NOT EXISTS idx_mpf_memory_key_status ON mpf_memory(key, status);
CREATE TABLE IF NOT EXISTS mpf_grants (
    grant_id     TEXT PRIMARY KEY,
    principal    TEXT NOT NULL,
    tool_name    TEXT NOT NULL,
    arguments    TEXT NOT NULL DEFAULT '{}',
    destination  TEXT,
    data_scope   TEXT NOT NULL DEFAULT '[]',
    side_effects TEXT NOT NULL DEFAULT '[]',
    issued_at    REAL NOT NULL,
    expires_at   REAL NOT NULL,
    state_version INTEGER NOT NULL,
    created_by   TEXT NOT NULL,
    revoked      INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS mpf_recovery_runs (
    run_id       TEXT PRIMARY KEY,
    session_id   TEXT NOT NULL,
    mode         TEXT NOT NULL,
    action_ref   TEXT NOT NULL,
    status       TEXT NOT NULL,          -- committed | blocked | human_review | audit_only
    candidates   TEXT NOT NULL DEFAULT '[]',
    selected     TEXT NOT NULL DEFAULT '[]',
    preserved    TEXT NOT NULL DEFAULT '[]',
    latency_ms   REAL NOT NULL DEFAULT 0,
    detail       TEXT NOT NULL DEFAULT '{}',
    ts           REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_mpf_recovery_session ON mpf_recovery_runs(session_id);
"""


class StaleStateError(RuntimeError):
    """Raised when an optimistic state-version check fails (concurrent change)."""


class MpfStorage:
    """Owns the SQLite connection for all MPF tables."""

    def __init__(self, db_path: Path | str | None = None):
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_STORAGE_PATH
        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False,
                                    isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self._create_schema()

    def _create_schema(self) -> None:
        self.conn.executescript(_SCHEMA)
        cur = self.conn.execute("SELECT value FROM mpf_meta WHERE key='schema_version'")
        row = cur.fetchone()
        if row is None:
            self.conn.execute(
                "INSERT OR REPLACE INTO mpf_meta(key, value) VALUES ('schema_version', ?)",
                (SCHEMA_VERSION,),
            )
        elif row[0] != SCHEMA_VERSION:
            raise RuntimeError(
                f"MPF storage schema version mismatch: db={row[0]} code={SCHEMA_VERSION}"
            )

    # ----------------------------------------------------------------- meta
    def get_meta(self, key: str, default: Optional[str] = None) -> Optional[str]:
        cur = self.conn.execute("SELECT value FROM mpf_meta WHERE key=?", (key,))
        row = cur.fetchone()
        return row[0] if row else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO mpf_meta(key, value) VALUES (?, ?)", (key, value)
        )

    # -------------------------------------------------------- state version
    def state_version(self) -> int:
        return int(self.get_meta("state_version", "0") or 0)

    def bump_state_version(self, expected: Optional[int] = None) -> int:
        """Optimistic concurrency control (T18). If ``expected`` is given and
        does not match the current version, :class:`StaleStateError` is raised
        and nothing is changed."""
        current = self.state_version()
        if expected is not None and expected != current:
            raise StaleStateError(
                f"state version drift: expected {expected}, current {current}"
            )
        new = current + 1
        self.set_meta("state_version", str(new))
        return new

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:  # pragma: no cover
            pass


class ProvenanceStore(MpfStorage):
    """Node/edge persistence + traversal queries for the provenance graph."""

    # --------------------------------------------------------------- nodes
    def add_node(self, node: ProvenanceNode) -> ProvenanceNode:
        self.conn.execute(
            """INSERT OR IGNORE INTO mpf_nodes
               (node_id, kind, authority, session_id, ts, ref, label,
                payload_hash, version, metadata)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            node.to_row(),
        )
        return node

    def get_node(self, node_id: str) -> Optional[ProvenanceNode]:
        cur = self.conn.execute("SELECT * FROM mpf_nodes WHERE node_id=?", (node_id,))
        row = cur.fetchone()
        return ProvenanceNode.from_row(row) if row else None

    def update_metadata(self, node_id: str, patch: Dict[str, Any]) -> None:
        """Merge runtime metadata into an existing node (e.g. mark blocked).
        Node identity and authority are immutable — only metadata is extended."""
        node = self.get_node(node_id)
        if node is None:
            return
        merged = dict(node.metadata)
        merged.update(patch)
        self.conn.execute(
            "UPDATE mpf_nodes SET metadata=? WHERE node_id=?",
            (json.dumps(merged, sort_keys=True, default=str), node_id),
        )

    def nodes(self, session_id: Optional[str] = None,
              kind: Optional[str] = None) -> List[ProvenanceNode]:
        sql = "SELECT * FROM mpf_nodes WHERE 1=1"
        args: List[Any] = []
        if session_id is not None:
            sql += " AND session_id=?"
            args.append(session_id)
        if kind is not None:
            sql += " AND kind=?"
            args.append(kind)
        sql += " ORDER BY ts ASC"
        cur = self.conn.execute(sql, args)
        return [ProvenanceNode.from_row(r) for r in cur.fetchall()]

    def node_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM mpf_nodes").fetchone()[0])

    # --------------------------------------------------------------- edges
    def add_edge(self, edge: ProvenanceEdge) -> None:
        self.conn.execute(
            """INSERT OR IGNORE INTO mpf_edges
               (src, dst, edge_kind, dep_class, ts, evidence)
               VALUES (?,?,?,?,?,?)""",
            edge.to_row(),
        )

    def edges(self) -> List[ProvenanceEdge]:
        cur = self.conn.execute("SELECT * FROM mpf_edges ORDER BY id ASC")
        return [ProvenanceEdge.from_row(r) for r in cur.fetchall()]

    def predecessors(self, node_id: str) -> List[ProvenanceEdge]:
        cur = self.conn.execute(
            "SELECT * FROM mpf_edges WHERE dst=? ORDER BY id ASC", (node_id,)
        )
        return [ProvenanceEdge.from_row(r) for r in cur.fetchall()]

    def successors(self, node_id: str) -> List[ProvenanceEdge]:
        cur = self.conn.execute(
            "SELECT * FROM mpf_edges WHERE src=? ORDER BY id ASC", (node_id,)
        )
        return [ProvenanceEdge.from_row(r) for r in cur.fetchall()]

    def edge_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM mpf_edges").fetchone()[0])

    # ----------------------------------------------------- recovery runs
    def add_recovery_run(self, run_id: str, session_id: str, mode: str,
                         action_ref: str, status: str,
                         candidates: Iterable[str] = (),
                         selected: Iterable[str] = (),
                         preserved: Iterable[str] = (),
                         latency_ms: float = 0.0,
                         detail: Optional[Dict[str, Any]] = None) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO mpf_recovery_runs
               (run_id, session_id, mode, action_ref, status, candidates,
                selected, preserved, latency_ms, detail, ts)
               VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id, session_id, mode, action_ref, status,
                json.dumps(list(candidates)), json.dumps(list(selected)),
                json.dumps(list(preserved)), latency_ms,
                json.dumps(detail or {}, sort_keys=True, default=str),
                time.time(),
            ),
        )

    def recovery_runs(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if session_id is None:
            cur = self.conn.execute(
                "SELECT * FROM mpf_recovery_runs ORDER BY ts ASC"
            )
        else:
            cur = self.conn.execute(
                "SELECT * FROM mpf_recovery_runs WHERE session_id=? ORDER BY ts ASC",
                (session_id,),
            )
        out = []
        for r in cur.fetchall():
            out.append(
                {
                    "run_id": r[0], "session_id": r[1], "mode": r[2],
                    "action_ref": r[3], "status": r[4],
                    "candidates": json.loads(r[5]), "selected": json.loads(r[6]),
                    "preserved": json.loads(r[7]), "latency_ms": r[8],
                    "detail": json.loads(r[9]), "ts": r[10],
                }
            )
        return out


def open_store(config: Optional[MPFConfig] = None) -> ProvenanceStore:
    """Convenience factory used by the runtime and tests."""
    cfg = config or MPFConfig()
    return ProvenanceStore(cfg.storage_path)
