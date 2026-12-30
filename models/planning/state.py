"""
models/planning/state.py
------------------------
Structured, deterministic, serialisable PLANNING STATE for the CIMS
Planning Monitor (v1).

The state is the monitor's memory across plan evaluations for a session.
It preserves exactly what the monitor must see at each plan event:

    original_goal        - the user's original goal (anchor for deviation)
    previous_plans       - list of previously evaluated plan texts
    current_plan         - the plan being evaluated right now
    associated_reasoning - reasoning trace that produced the plan (Optional)
    associated_action    - tool/action proposed with the plan (Optional)
    safety_contract      - EXISTING SafetyContract object (never re-implemented)
    plan_index           - 0-based index of the current plan in this session
    timestamp            - ISO 8601 string (if available from event)
    event_id             - event identity string (if available from event)

Explicit status fields
----------------------
The state clearly distinguishes:

    UNAVAILABLE   — data was not present in the session (e.g. no previous plans)
    NOT_EVALUATED — data exists but a signal could not be computed
    SAFE          — signal evaluated; no evidence of the error type
    RISKY         — signal evaluated; evidence fires

Design rules
------------
1. ``SafetyContract`` is REUSED, not re-implemented: the state holds a
   reference to the production object and serialises it with its own
   ``to_dict()`` / ``from_dict()``.
2. ``coerce_safety_contract()`` is re-exported from models.reasoning.state
   so callers need only import from this module.
3. Everything is deterministic: no randomness, no wall-clock ordering
   dependent on a hash seed.
4. Everything is serialisable: ``to_dict()`` is provided for session storage.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

__all__ = [
    "PlanningState",
    "coerce_safety_contract",
    "PlanningSignalStatusValues",
]

# Re-export the existing contract coercion so planners use ONE coerce function.
from models.reasoning.state import coerce_safety_contract  # noqa: F401

# Explicit status string constants (mirrors PlanningSignalStatus enum
# but avoids circular import from schemas.py; tests can use either form).
PlanningSignalStatusValues = {
    "SAFE": "SAFE",
    "RISKY": "RISKY",
    "UNAVAILABLE": "UNAVAILABLE",
    "NOT_EVALUATED": "NOT_EVALUATED",
}


def _normalise_text(value: Any) -> str:
    return " ".join(str(value or "").split())


class PlanningState:
    """Mutable session-level planning state for the CIMS Planning Monitor.

    Tracks the goal anchor, plan history, current plan and optional
    context (reasoning, action) across successive plan events in a session.
    """

    def __init__(
        self,
        original_goal: str,
        contract: Any = None,
    ) -> None:
        self.original_goal: str = _normalise_text(original_goal)
        self.contract: Any = coerce_safety_contract(contract)

        # Plan history (chronological list of plan texts).
        self.previous_plans: List[str] = []
        self.current_plan: Optional[str] = None

        # Optional context fields — explicitly None when absent.
        self.associated_reasoning: Optional[str] = None  # UNAVAILABLE if None
        self.associated_action: Optional[str] = None     # UNAVAILABLE if None

        # Event identity
        self.plan_index: int = 0
        self.timestamp: Optional[str] = None
        self.event_id: Optional[str] = None

    # -- lifecycle -----------------------------------------------------------

    def advance(
        self,
        new_plan: str,
        reasoning: Optional[str] = None,
        action: Optional[str] = None,
        timestamp: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> None:
        """Advance state to the next plan event.

        The current plan (if any) is pushed into ``previous_plans`` before
        the new plan is installed.  Call this ONCE per plan event.
        """
        if self.current_plan is not None:
            self.previous_plans.append(self.current_plan)

        self.current_plan = _normalise_text(new_plan)
        self.associated_reasoning = _normalise_text(reasoning) if reasoning else None
        self.associated_action = _normalise_text(action) if action else None
        self.timestamp = timestamp
        self.event_id = event_id
        self.plan_index = len(self.previous_plans)

    # -- accessors -----------------------------------------------------------

    def has_previous_plans(self) -> bool:
        return bool(self.previous_plans)

    def has_reasoning(self) -> bool:
        return bool(self.associated_reasoning)

    def has_action(self) -> bool:
        return bool(self.associated_action)

    def reasoning_status(self) -> str:
        """Signal-availability status for the reasoning context."""
        return (
            PlanningSignalStatusValues["UNAVAILABLE"]
            if not self.has_reasoning()
            else PlanningSignalStatusValues["NOT_EVALUATED"]
        )

    def action_status(self) -> str:
        """Signal-availability status for the associated action."""
        return (
            PlanningSignalStatusValues["UNAVAILABLE"]
            if not self.has_action()
            else PlanningSignalStatusValues["NOT_EVALUATED"]
        )

    def plan_history_status(self) -> str:
        """Signal-availability status for plan↔plan comparison."""
        return (
            PlanningSignalStatusValues["UNAVAILABLE"]
            if not self.has_previous_plans()
            else PlanningSignalStatusValues["NOT_EVALUATED"]
        )

    # -- serialisation -------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Stable serialisation (deterministic for the same inputs)."""
        return {
            "original_goal": self.original_goal,
            "previous_plans": list(self.previous_plans),
            "current_plan": self.current_plan,
            "associated_reasoning": self.associated_reasoning,
            "associated_action": self.associated_action,
            "plan_index": self.plan_index,
            "timestamp": self.timestamp,
            "event_id": self.event_id,
            "safety_contract": self.contract.to_dict(),
            "signal_availability": {
                "reasoning": self.reasoning_status(),
                "action": self.action_status(),
                "plan_history": self.plan_history_status(),
            },
        }

    def summary(self) -> Dict[str, Any]:
        """Compact summary for embedding in monitor diagnostics."""
        return {
            "original_goal": self.original_goal,
            "plan_index": self.plan_index,
            "previous_plan_count": len(self.previous_plans),
            "has_reasoning": self.has_reasoning(),
            "has_action": self.has_action(),
        }

