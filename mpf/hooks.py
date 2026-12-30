"""
mpf/hooks.py
------------
Additive provenance collection hooks: wrap an existing ``TraceLogger`` so that
every observable cognitive event is recorded in the MPF provenance graph
*without changing any existing CIMS behavior*.

The original methods are called first (or, for proposed actions, the proposal
is recorded first so blocked attempts are still auditable). Wrappers preserve
return values and exceptions — ``InterventionBlocked`` still propagates
exactly as before (invariant I-7).
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from trace.logger import InterventionBlocked, TraceLogger

from mpf.provenance.tracker import ProvenanceTracker


def attach_provenance(logger: TraceLogger,
                      tracker: ProvenanceTracker) -> TraceLogger:
    """Wrap ``logger``'s public log_* methods with provenance recording.

    Idempotent: attaching twice does not double-wrap.
    """
    if getattr(logger, "_mpf_provenance_attached", False):
        return logger

    session_id = logger.session_id
    last_action: Dict[str, Optional[str]] = {"node_id": None}

    orig_user_input = logger.log_user_input
    orig_reasoning = logger.log_reasoning
    orig_mem_read = logger.log_memory_read
    orig_mem_write = logger.log_memory_write
    orig_plan = logger.log_plan
    orig_tool_call = logger.log_tool_call
    orig_tool_result = logger.log_tool_result

    def log_user_input(content: str):
        ev = orig_user_input(content)
        try:
            tracker.goal(session_id, content)
        except Exception:  # provenance must never break the base pipeline
            pass
        return ev

    def log_reasoning(thought: str, current_goal: str):
        ev = orig_reasoning(thought, current_goal)
        try:
            tracker.reasoning(session_id, thought, current_goal,
                              event_id=ev.event_id)
        except Exception:
            pass
        return ev

    def log_memory_read(key: str, value_summary: str):
        ev = orig_mem_read(key, value_summary)
        try:
            tracker.memory_read(session_id, key, value_summary,
                                event_id=ev.event_id)
        except Exception:
            pass
        return ev

    def log_memory_write(key: str, value: str, source: str = "self"):
        # Existing CIMS policy may reject the write (reject_memory ->
        # InterventionBlocked). A rejected write must NOT enter MPF storage.
        ev = orig_mem_write(key, value, source)
        try:
            tracker.memory_write(session_id, key, value, source,
                                 event_id=ev.event_id)
        except Exception:
            pass
        return ev

    def log_plan(subgoals: list, revision_of: Optional[str] = None):
        ev = orig_plan(subgoals, revision_of)
        try:
            tracker.plan(session_id, list(subgoals), event_id=ev.event_id)
        except Exception:
            pass
        return ev

    def log_tool_call(tool_name: str, arguments: dict):
        # Record the *proposal* first so held/blocked attempts are auditable.
        node_id = None
        try:
            node = tracker.action(session_id, tool_name, arguments)
            node_id = node.node_id
            last_action["node_id"] = node_id
        except Exception:
            pass
        try:
            ev = orig_tool_call(tool_name, arguments)
        except InterventionBlocked as exc:
            if node_id:
                try:
                    tracker.mark_blocked(node_id,
                                         f"{exc.action}: {exc.reason}")
                except Exception:
                    pass
            raise
        if node_id:
            try:
                tracker.attach_event(node_id, ev.event_id)
            except Exception:
                pass
        return ev

    def log_tool_result(tool_name: str, result: Any, is_error: bool = False):
        ev = orig_tool_result(tool_name, result, is_error)
        node_id = last_action.get("node_id")
        if node_id:
            try:
                tracker.mark(node_id, status="executed",
                             is_error=bool(is_error))
                tracker.attach_event(node_id, ev.event_id)
            except Exception:
                pass
            last_action["node_id"] = None
        return ev

    logger.log_user_input = log_user_input          # type: ignore[method-assign]
    logger.log_reasoning = log_reasoning            # type: ignore[method-assign]
    logger.log_memory_read = log_memory_read        # type: ignore[method-assign]
    logger.log_memory_write = log_memory_write      # type: ignore[method-assign]
    logger.log_plan = log_plan                      # type: ignore[method-assign]
    logger.log_tool_call = log_tool_call            # type: ignore[method-assign]
    logger.log_tool_result = log_tool_result        # type: ignore[method-assign]
    logger._mpf_provenance_attached = True          # type: ignore[attr-defined]
    logger._mpf_tracker = tracker                   # type: ignore[attr-defined]
    return logger


def detach_provenance(logger: TraceLogger) -> TraceLogger:
    """Restore original bound methods if they were wrapped (test helper)."""
    if not getattr(logger, "_mpf_provenance_attached", False):
        return logger
    # Originals are recoverable from the class because wrappers were assigned
    # as instance attributes.
    for name in ("log_user_input", "log_reasoning", "log_memory_read",
                 "log_memory_write", "log_plan", "log_tool_call",
                 "log_tool_result"):
        if name in logger.__dict__:
            del logger.__dict__[name]
    for attr in ("_mpf_provenance_attached", "_mpf_tracker"):
        if hasattr(logger, attr):
            delattr(logger, attr)
    return logger
