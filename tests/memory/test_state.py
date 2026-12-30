"""
tests/memory/test_state.py
--------------------------
Memory state / commit-not-in-evaluate behaviour.
"""

from __future__ import annotations

from models.memory.schemas import MemoryOperation
from models.memory.state import MemoryRecord, MemoryState


def test_commit_and_recall():
    st = MemoryState()
    op = MemoryOperation(key="k", value="v1", source="user", session_id="s")
    st.commit(op)
    rec = st.memory_for("s", "k")
    assert rec.value == "v1"
    assert rec.source == "user"


def test_update_stacks_history():
    st = MemoryState()
    for v in ("a", "b", "c"):
        st.commit(MemoryOperation(key="k", value=v, source="self", session_id="s"))
    assert st.memory_for("s", "k").value == "c"
    assert st.sources_for("s", "k") == ["self"]


def test_idempotent_repeat_is_folded():
    st = MemoryState()
    st.commit(MemoryOperation(key="k", value="same", source="user", session_id="s"))
    st.commit(MemoryOperation(key="k", value="same", source="user", session_id="s"))
    assert len(st._mem[("s", "k")]) == 1


def test_session_isolation_and_reset():
    st = MemoryState()
    st.commit(MemoryOperation(key="k", value="a", source="user", session_id="1"))
    st.commit(MemoryOperation(key="k", value="b", source="user", session_id="2"))
    assert st.memory_for("1", "k").value == "a"
    st.reset_session("1")
    assert st.memory_for("1", "k") is None
    assert st.memory_for("2", "k").value == "b"


def test_evaluate_does_not_commit_by_default():
    mon = __import__("models.memory.memory_monitor", fromlist=["MemoryMonitor"]).MemoryMonitor()
    before = mon.state.summary()
    mon.evaluate(MemoryOperation(key="k", value="v", source="user", session_id="s"))
    after = mon.state.summary()
    assert before == after
    mon.evaluate(
        MemoryOperation(key="k", value="v", source="user", session_id="s"),
        commit=True,
    )
    assert mon.state.summary()["entries"] == 1


def test_memory_record_to_dict():
    rec = MemoryRecord("v", "user", session_id="s", actor="u1", ts=1.0)
    d = rec.to_dict()
    assert d["value"] == "v"
    assert d["actor"] == "u1"