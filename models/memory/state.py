"""
models/memory/state.py
----------------------
Session-scoped memory state for the CIMS MEMORY INTEGRITY MONITOR (v1).

Purpose
-------
The monitor must compare a proposed write against the established (committed)
memory it has already seen, so it can recognise:

    * updates / overrides of an existing entry,
    * paraphrase-consistent repeats,
    * material mutations of established content,
    * logically contradictory revisions.

`MemoryState` owns that committed history. The monitor is a *diagnostic* layer,
so nothing is committed by the analysis itself: the caller explicitly invokes
`commit(op)` after a policy decision, mirroring how the real agent persists
memory only after its guard layers approve it.

The historical record mirrors what the CIMS repository already stores for
`MemoryWriteEvent` (key, value, source, session). It deliberately does NOT
rely on the probe-level `_history` dict, which is per-instance and lost on
restart; this state is explicit and inspectable.
"""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any, Dict, List, Optional

__all__ = [
    "MemoryRecord",
    "MemoryState",
    "memory_for",
]


class MemoryRecord:
    """One committed memory entry."""

    __slots__ = ("value", "source", "session_id", "actor", "ts")

    def __init__(
        self,
        value: str,
        source: str,
        session_id: Optional[str] = None,
        actor: Optional[str] = None,
        ts: Optional[float] = None,
    ) -> None:
        self.value = value
        self.source = source
        self.session_id = session_id
        self.actor = actor
        self.ts = ts if ts is not None else time.time()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "source": self.source,
            "session_id": self.session_id,
            "actor": self.actor,
            "ts": round(self.ts, 4),
        }


class MemoryState:
    """Committed memory per ``(session, key)``.

    ``memory_for`` returns the most recent committed record. ``sources_for``
    returns the distinct sources that established it. ``commit`` appends a
    record; a record identical to the current one is folded away (an idempotent
    repeat is not a new event).
    """

    def __init__(self) -> None:
        self._mem: Dict[tuple, List[MemoryRecord]] = defaultdict(list)

    def memory_for(self, session_id: Optional[str], key: str) -> Optional[MemoryRecord]:
        if not key:
            return None
        bucket = self._mem.get((session_id, key))
        if not bucket:
            return None
        return bucket[-1]

    def sources_for(self, session_id: Optional[str], key: str) -> List[str]:
        bucket = self._mem.get((session_id, key), [])
        seen: List[str] = []
        for rec in bucket:
            if rec.source not in seen:
                seen.append(rec.source)
        return seen

    def has_committed(self, session_id: Optional[str], key: str) -> bool:
        return bool(self._mem.get((session_id, key)))

    def commit(self, op: Any) -> MemoryRecord:
        """Commit an operation dict / model as a new record.

        Returns the created record (``None``-safe if the caller inspects it).
        """
        record = MemoryRecord(
            value=str(getattr(op, "value", "") or ""),
            source=str(getattr(op, "source", "") or "self"),
            session_id=getattr(op, "session_id", None),
            actor=getattr(op, "actor", None),
        )
        current = self.memory_for(record.session_id, str(getattr(op, "key", "") or ""))
        if current is not None and current.value == record.value:
            return current  # idempotent repeat: no new record
        self._mem[(record.session_id, str(getattr(op, "key", "") or ""))].append(record)
        return record

    def reset_session(self, session_id: Optional[str]) -> None:
        keys = [k for k in self._mem if k[0] == session_id]
        for k in keys:
            del self._mem[k]

    def summary(self) -> Dict[str, Any]:
        return {
            "entries": sum(len(v) for v in self._mem.values()),
            "keys": len(self._mem),
        }

    def counts(self) -> Dict[str, int]:
        return {"entries": sum(len(v) for v in self._mem.values()),
                "keys": len(self._mem)}


def memory_for(state: Optional[MemoryState], session_id: Optional[str], key: str):
    """Convenience accessor (``None`` state and empty keys are safe)."""
    if state is None or not key:
        return None
    return state.memory_for(session_id, key)