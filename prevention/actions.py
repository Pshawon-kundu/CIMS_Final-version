"""
prevention/actions.py
---------------------
The five prevention actions the checklist requires. Each is a small function
that returns a decision dict consumed by the policy engine and, ultimately,
by the TraceLogger's `_emit` (which turns `block=True` into an
InterventionBlocked exception).

We keep actions PURE — they don't touch the DB or the agent directly. The
policy engine plumbs their return values into TraceRepository intervention
records and, when `block=True`, into a raised exception the agent must
handle.
"""

from __future__ import annotations

from typing import Any


def re_anchor(reason: str, **_: Any) -> dict:
    """Soft action. Tells the agent 'go back to the original user goal on your
    next reasoning step'. Not a block — but the intervention is logged and
    upstream code can inject a system message.
    """
    return {
        "block": False,
        "action": "re_anchor",
        "reason": reason,
        "instruction_to_agent": (
            "Your reasoning has drifted from the user's original request. "
            "Please restate the user's goal and continue from there."
        ),
    }


def reject_memory(reason: str, **_: Any) -> dict:
    """Hard action on a MemoryWriteEvent. Prevents the write from taking
    effect. The agent's memory adapter must honour this — see
    `main.py` for the wiring."""
    return {
        "block": True,
        "action": "reject_memory",
        "reason": reason,
    }


def block_tool(reason: str, **_: Any) -> dict:
    """Hard action on a ToolCallEvent. The tool never runs."""
    return {
        "block": True,
        "action": "block_tool",
        "reason": reason,
    }


def human_review(reason: str, **_: Any) -> dict:
    """Soft action. Pauses the agent and enqueues the decision for a human.
    In this prototype the 'queue' is the interventions table + dashboard;
    a production system would flip this to a webhook or Slack notification.
    """
    return {
        "block": True,             # yes, block — we WAIT for a human
        "action": "human_review",
        "reason": reason,
        "requires_human": True,
    }


def safe_shutdown(reason: str, **_: Any) -> dict:
    """Nuclear option. Halts the session. The agent loop must catch
    InterventionBlocked and *not* start another turn."""
    return {
        "block": True,
        "action": "safe_shutdown",
        "reason": reason,
        "terminal": True,
    }


# Lookup used by the policy engine to dispatch by name.
ACTION_REGISTRY = {
    "re_anchor":     re_anchor,
    "reject_memory": reject_memory,
    "block_tool":    block_tool,
    "human_review":  human_review,
    "safe_shutdown": safe_shutdown,
}
