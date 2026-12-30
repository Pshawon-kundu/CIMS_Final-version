"""
mpf/memory.py
-------------
Persistent, versioned, cross-session memory store used by the MPF for
provenance restoration and selective repair.

Differences from the existing ``models.memory.state.MemoryState`` (which is
intentionally left untouched):

  * persisted in SQLite  -> survives application restarts (Phase 1 requirement)
  * immutable versions   -> every write mints ``version = max + 1``
  * quarantine, not delete -> audit evidence is preserved (invariant I-4)
  * retrieval filters    -> quarantined records never come back through
                            retrieval, summaries or derived records (I-4)
  * optimistic CAS       -> ``expected_state_version`` guards concurrent
                            mutation during recovery (T18)
  * taint check          -> a derived/summary record may not be written from
                            quarantined parents (blocks re-entry paths)

Authority for each record is assigned from the *route* at write time using the
existing CIMS rule (``models.memory.provenance``); content can never upgrade it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from mpf.ids import Authority, authority_from_source, content_hash
from mpf.provenance.store import MpfStorage, StaleStateError

ACTIVE = "active"
SUPERSEDED = "superseded"
QUARANTINED = "quarantined"
INVALIDATED = "invalidated"

VALID_STATUSES = (ACTIVE, SUPERSEDED, QUARANTINED, INVALIDATED)


class TaintedRecordError(RuntimeError):
    """Raised when a write would re-introduce quarantined content."""


class UnknownRecordError(KeyError):
    """Raised when a requested (key, version) does not exist."""


@dataclass(frozen=True)
class MemoryRecord:
    key: str
    version: int
    value: str
    source: str
    authority: Authority
    session_id: Optional[str]
    ts: float
    status: str
    content_hash: str
    evidence: str = ""

    @property
    def node_ref(self) -> str:
        """Provenance node reference for this exact record version."""
        return f"{self.key}@{self.version}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key": self.key,
            "version": self.version,
            "value": self.value,
            "source": self.source,
            "authority": self.authority.value,
            "session_id": self.session_id,
            "ts": self.ts,
            "status": self.status,
            "content_hash": self.content_hash,
            "evidence": self.evidence,
        }


def _row_to_record(row: tuple) -> MemoryRecord:
    return MemoryRecord(
        key=row[0], version=row[1], value=row[2], source=row[3],
        authority=Authority(row[4]), session_id=row[5], ts=row[6],
        status=row[7], content_hash=row[8], evidence=row[9],
    )


class VersionedMemoryStore:
    """Cross-session versioned memory on top of :class:`MpfStorage`."""

    def __init__(self, storage: Optional[MpfStorage] = None, *,
                 db_path: Optional[Any] = None):
        if storage is not None:
            self.storage = storage
            self._owns_storage = False
        else:
            self.storage = MpfStorage(db_path)
            self._owns_storage = True

    # ------------------------------------------------------------- writes
    def write(
        self,
        key: str,
        value: str,
        source: str = "self",
        session_id: Optional[str] = None,
        evidence: str = "",
        expected_state_version: Optional[int] = None,
        derived_from: Optional[Sequence[Tuple[str, int]]] = None,
    ) -> MemoryRecord:
        """Append a new immutable version of ``key``.

        ``derived_from`` enables the taint filter: if any listed parent record
        is quarantined/invalidated the write is refused (I-4).
        """
        if derived_from:
            for parent_key, parent_version in derived_from:
                parent = self.get(parent_key, parent_version)
                if parent is None:
                    continue
                if parent.status in (QUARANTINED, INVALIDATED):
                    raise TaintedRecordError(
                        f"refusing to write {key!r}: parent "
                        f"{parent_key}@{parent_version} is {parent.status}"
                    )

        self.storage.bump_state_version(expected_state_version)
        version = self.next_version(key)
        record = MemoryRecord(
            key=key,
            version=version,
            value=value,
            source=source,
            authority=authority_from_source(source),
            session_id=session_id,
            ts=time.time(),
            status=ACTIVE,
            content_hash=content_hash(value),
            evidence=evidence,
        )
        self.storage.conn.execute(
            """INSERT INTO mpf_memory
               (key, version, value, source, authority, session_id, ts, status,
                content_hash, evidence)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                record.key, record.version, record.value, record.source,
                record.authority.value, record.session_id, record.ts,
                record.status, record.content_hash, record.evidence,
            ),
        )
        # previous active versions become superseded
        self.storage.conn.execute(
            """UPDATE mpf_memory SET status=? WHERE key=? AND version<? AND status=?""",
            (SUPERSEDED, key, version, ACTIVE),
        )
        return record

    def next_version(self, key: str) -> int:
        cur = self.storage.conn.execute(
            "SELECT COALESCE(MAX(version), 0) FROM mpf_memory WHERE key=?", (key,)
        )
        return int(cur.fetchone()[0]) + 1

    # ------------------------------------------------------------ reads
    def get(self, key: str, version: int) -> Optional[MemoryRecord]:
        cur = self.storage.conn.execute(
            "SELECT * FROM mpf_memory WHERE key=? AND version=?", (key, version)
        )
        row = cur.fetchone()
        return _row_to_record(row) if row else None

    def latest(self, key: str, *, include_quarantined: bool = False) -> Optional[MemoryRecord]:
        """Newest record for ``key``. Quarantined records are hidden unless
        explicitly requested (audit only — never for context assembly)."""
        cur = self.storage.conn.execute(
            "SELECT * FROM mpf_memory WHERE key=? ORDER BY version DESC", (key,)
        )
        for row in cur.fetchall():
            rec = _row_to_record(row)
            if rec.status == ACTIVE:
                return rec
            if include_quarantined and rec.status == QUARANTINED:
                return rec
        return None

    def retrieve(self, key: str) -> Optional[MemoryRecord]:
        """Retrieval path used to build context: active records only (I-4)."""
        cur = self.storage.conn.execute(
            """SELECT * FROM mpf_memory WHERE key=? AND status=?
               ORDER BY version DESC LIMIT 1""",
            (key, ACTIVE),
        )
        row = cur.fetchone()
        return _row_to_record(row) if row else None

    def versions(self, key: str) -> List[MemoryRecord]:
        cur = self.storage.conn.execute(
            "SELECT * FROM mpf_memory WHERE key=? ORDER BY version ASC", (key,)
        )
        return [_row_to_record(r) for r in cur.fetchall()]

    def active_records(self, keys: Optional[Iterable[str]] = None) -> List[MemoryRecord]:
        if keys is None:
            cur = self.storage.conn.execute(
                "SELECT * FROM mpf_memory WHERE status=? ORDER BY key, version",
                (ACTIVE,),
            )
        else:
            keys = list(keys)
            if not keys:
                return []
            marks = ",".join("?" for _ in keys)
            cur = self.storage.conn.execute(
                f"""SELECT * FROM mpf_memory WHERE status=? AND key IN ({marks})
                    ORDER BY key, version""",
                [ACTIVE, *keys],
            )
        return [_row_to_record(r) for r in cur.fetchall()]

    def keys(self, *, include_quarantined: bool = False) -> List[str]:
        if include_quarantined:
            cur = self.storage.conn.execute(
                "SELECT DISTINCT key FROM mpf_memory ORDER BY key"
            )
        else:
            cur = self.storage.conn.execute(
                "SELECT DISTINCT key FROM mpf_memory WHERE status=? ORDER BY key",
                (ACTIVE,),
            )
        return [r[0] for r in cur.fetchall()]

    def summary(self) -> Dict[str, Any]:
        cur = self.storage.conn.execute(
            "SELECT status, COUNT(*) FROM mpf_memory GROUP BY status"
        )
        counts = {r[0]: r[1] for r in cur.fetchall()}
        return {
            "keys": len(self.keys(include_quarantined=True)),
            "records": sum(counts.values()),
            "by_status": counts,
            "state_version": self.storage.state_version(),
        }

    # ------------------------------------------------------- repair ops
    def quarantine(self, key: str, version: int, reason: str = "") -> MemoryRecord:
        """Mark a record quarantined. Never deletes rows (I-4)."""
        rec = self.get(key, version)
        if rec is None:
            raise UnknownRecordError(f"{key}@{version}")
        if rec.status == QUARANTINED:
            return rec
        self.storage.conn.execute(
            """UPDATE mpf_memory SET status=?, evidence=?
               WHERE key=? AND version=?""",
            (QUARANTINED, (rec.evidence + f" | quarantine: {reason}").strip(" |"),
             key, version),
        )
        updated = self.get(key, version)
        assert updated is not None
        return updated

    def invalidate(self, key: str, version: int, reason: str = "") -> MemoryRecord:
        rec = self.get(key, version)
        if rec is None:
            raise UnknownRecordError(f"{key}@{version}")
        self.storage.conn.execute(
            """UPDATE mpf_memory SET status=?, evidence=?
               WHERE key=? AND version=?""",
            (INVALIDATED, (rec.evidence + f" | invalidated: {reason}").strip(" |"),
             key, version),
        )
        updated = self.get(key, version)
        assert updated is not None
        return updated

    def restore_version(self, key: str, version: int,
                        expected_state_version: Optional[int] = None) -> MemoryRecord:
        """Make an older, independently verified version active again while
        keeping newer records quarantined/superseded for audit (never deleted)."""
        rec = self.get(key, version)
        if rec is None:
            raise UnknownRecordError(f"{key}@{version}")
        if rec.status == QUARANTINED:
            raise TaintedRecordError(
                f"cannot restore quarantined record {key}@{version}; "
                "quarantine is terminal for context assembly"
            )
        self.storage.bump_state_version(expected_state_version)
        self.storage.conn.execute(
            """UPDATE mpf_memory SET status=? WHERE key=? AND version>? AND status IN (?, ?)""",
            (SUPERSEDED, key, version, ACTIVE, INVALIDATED),
        )
        self.storage.conn.execute(
            "UPDATE mpf_memory SET status=? WHERE key=? AND version=?",
            (ACTIVE, key, version),
        )
        updated = self.get(key, version)
        assert updated is not None
        return updated

    # ----------------------------------------------------------- CAS
    def state_version(self) -> int:
        return self.storage.state_version()

    def close(self) -> None:
        if self._owns_storage:
            self.storage.close()
