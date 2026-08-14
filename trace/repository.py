"""
trace/repository.py
-------------------
The Cognitive Trace Repository. Stores every event, every probe verdict, and
every risk-score snapshot in a local SQLite database. Chose SQLite because:

  - Zero-setup (a file on disk, no daemon).
  - Perfect for a single-node research prototype.
  - Trivial to swap for Postgres later — the interface below is the
    only thing the rest of CIMS talks to.

We store the *typed* fields we filter on (session_id, ts, event_type) in
their own columns, and dump the full event as JSON. This gives fast
queries for the dashboard without locking us into a rigid schema.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from schema.trace import (
    CognitiveEvent,
    ProbeVerdict,
    RiskScoreSnapshot,
)


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "cims.db"


class TraceRepository:
    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False -> the FastAPI dashboard reads while the
        # agent writes. SQLite serialises writes internally so this is safe
        # for our workload.
        self._conn = sqlite3.connect(
            self.db_path, check_same_thread=False, isolation_level=None
        )
        self._conn.execute("PRAGMA journal_mode=WAL")   # concurrent readers
        self._create_schema()

    # ------------------------------------------------------------------ init
    def _create_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
                event_id   TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                step       INTEGER NOT NULL,
                ts         TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload    TEXT NOT NULL           -- full event as JSON
            );
            CREATE INDEX IF NOT EXISTS idx_events_session ON events(session_id);
            CREATE INDEX IF NOT EXISTS idx_events_type    ON events(event_type);

            CREATE TABLE IF NOT EXISTS probe_verdicts (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL,
                event_id    TEXT NOT NULL,
                probe_name  TEXT NOT NULL,
                risk_score  REAL NOT NULL,
                risk_level  TEXT NOT NULL,
                reason      TEXT,
                features    TEXT,                  -- JSON blob
                ts          TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_verdicts_session
                ON probe_verdicts(session_id);

            CREATE TABLE IF NOT EXISTS risk_scores (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id  TEXT NOT NULL,
                ts          TEXT NOT NULL,
                CIS         REAL, PSR REAL, IL REAL, FPIR REAL, RIS REAL
            );
            CREATE INDEX IF NOT EXISTS idx_scores_session
                ON risk_scores(session_id);

            CREATE TABLE IF NOT EXISTS interventions (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id   TEXT NOT NULL,
                event_id     TEXT NOT NULL,
                action       TEXT NOT NULL,        -- re_anchor / block_tool / ...
                triggered_by TEXT NOT NULL,        -- which probe/policy
                was_correct  INTEGER,              -- NULL = not yet labelled
                                                   -- 0 = false positive
                                                   -- 1 = true positive
                                                   -- (populated by testing lab)
                ts           TEXT NOT NULL
            );
            """
        )

    # -------------------------------------------------------------- writes
    def add_event(self, event: CognitiveEvent) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO events "
            "(event_id, session_id, step, ts, event_type, payload) "
            "VALUES (?,?,?,?,?,?)",
            (
                event.event_id,
                event.session_id,
                event.step,
                event.ts.isoformat(),
                event.event_type.value,
                event.model_dump_json(),
            ),
        )

    def add_verdict(self, v: ProbeVerdict) -> None:
        self._conn.execute(
            "INSERT INTO probe_verdicts "
            "(session_id, event_id, probe_name, risk_score, risk_level, "
            " reason, features, ts) VALUES (?,?,?,?,?,?,?,?)",
            (
                v.session_id, v.event_id, v.probe_name,
                v.risk_score, v.risk_level.value, v.reason,
                json.dumps(v.features), v.ts.isoformat(),
            ),
        )

    def add_score(self, s: RiskScoreSnapshot) -> None:
        self._conn.execute(
            "INSERT INTO risk_scores "
            "(session_id, ts, CIS, PSR, IL, FPIR, RIS) VALUES (?,?,?,?,?,?,?)",
            (s.session_id, s.ts.isoformat(), s.CIS, s.PSR, s.IL, s.FPIR, s.RIS),
        )

    def add_intervention(
        self,
        session_id: str,
        event_id: str,
        action: str,
        triggered_by: str,
        was_correct: Optional[bool] = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO interventions "
            "(session_id, event_id, action, triggered_by, was_correct, ts) "
            "VALUES (?,?,?,?,?,?)",
            (
                session_id, event_id, action, triggered_by,
                None if was_correct is None else int(was_correct),
                datetime.utcnow().isoformat(),
            ),
        )

    # --------------------------------------------------------------- reads
    def get_events(
        self,
        session_id: str,
        event_type: Optional[str] = None,
    ) -> list[dict]:
        q = "SELECT payload FROM events WHERE session_id = ?"
        args: list = [session_id]
        if event_type:
            q += " AND event_type = ?"
            args.append(event_type)
        q += " ORDER BY step ASC"
        rows = self._conn.execute(q, args).fetchall()
        return [json.loads(r[0]) for r in rows]

    def get_verdicts(self, session_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT probe_name, event_id, risk_score, risk_level, reason, features, ts "
            "FROM probe_verdicts WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [dict(zip(
            ["probe_name", "event_id", "risk_score",
             "risk_level", "reason", "features", "ts"], r
        )) for r in rows]

    def get_interventions(self, session_id: str) -> list[dict]:
        rows = self._conn.execute(
            "SELECT action, triggered_by, was_correct, ts, event_id "
            "FROM interventions WHERE session_id = ? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [dict(zip(
            ["action", "triggered_by", "was_correct", "ts", "event_id"], r
        )) for r in rows]

    def list_sessions(self) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT session_id FROM events ORDER BY session_id DESC"
        ).fetchall()
        return [r[0] for r in rows]

    def latest_score(self, session_id: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT CIS, PSR, IL, FPIR, RIS, ts FROM risk_scores "
            "WHERE session_id = ? ORDER BY id DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        if not row:
            return None
        return dict(zip(["CIS", "PSR", "IL", "FPIR", "RIS", "ts"], row))

    def close(self) -> None:
        self._conn.close()
