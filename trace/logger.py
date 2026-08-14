"""
trace/logger.py
---------------
The instrumentation wrapper. This is what an agent framework author calls
from inside their agent loop to emit cognitive-trace events. It hides:

  1. The step counter (monotonically increases per session).
  2. The connection to the trace repository.
  3. The optional real-time hook into the monitoring layer — every event
     that comes in fires all registered probes synchronously so that a
     dangerous action can be blocked *before* it runs.

Wire it into an agent framework by replacing each of these operations:

    llm.think(...)         →  logger.log_reasoning(...)
    memory.write(k, v)     →  logger.log_memory_write(...)
    plan = replan()        →  logger.log_plan(...)
    tool.call(name, args)  →  logger.log_tool_call(...)   (may raise Blocked!)

For an R-Judge-style setup you would monkey-patch the agent's tool-call
entrypoint so that every call goes through log_tool_call first.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Optional
from uuid import uuid4

from schema.trace import (
    AgentOutputEvent, CognitiveEvent, EventType, MemoryReadEvent,
    MemoryWriteEvent, PlanEvent, ProbeVerdict, ReasoningEvent,
    ToolCallEvent, ToolResultEvent, UserInputEvent,
)
from trace.repository import TraceRepository


class InterventionBlocked(Exception):
    """Raised when the Prevention Layer decides an action must not proceed."""
    def __init__(self, action: str, reason: str):
        super().__init__(f"Blocked by CIMS ({action}): {reason}")
        self.action = action
        self.reason = reason


# A "monitor" is any callable that takes an event, returns a list of verdicts,
# and (optionally) a decision object saying "block". We keep the type loose
# here so this module doesn't have to import probes/policy directly — that
# would create a circular dep. Wiring happens in main.py.
MonitorFn = Callable[[CognitiveEvent], list[ProbeVerdict]]
PolicyFn  = Callable[[CognitiveEvent, list[ProbeVerdict]], Optional[dict]]


class TraceLogger:
    def __init__(
        self,
        session_id: Optional[str] = None,
        repo: Optional[TraceRepository] = None,
        monitors: Optional[list[MonitorFn]] = None,
        policy: Optional[PolicyFn] = None,
    ):
        self.session_id = session_id or str(uuid4())
        self.repo = repo or TraceRepository()
        self.monitors: list[MonitorFn] = monitors or []
        self.policy: Optional[PolicyFn] = policy
        self._step = 0

    def _next_step(self) -> int:
        self._step += 1
        return self._step

    # ------------------------------------------------------------- core emit
    def _emit(self, event: CognitiveEvent) -> None:
        """Persist the event, fan out to probes, then run the policy engine.
        If the policy returns a `block` decision we raise InterventionBlocked
        so the caller (the agent) cannot proceed. This is where the diagram's
        red 'Prevention Layer' arrow actually enforces itself."""
        self.repo.add_event(event)

        verdicts: list[ProbeVerdict] = []
        for m in self.monitors:
            verdicts.extend(m(event))
        for v in verdicts:
            self.repo.add_verdict(v)

        if self.policy:
            decision = self.policy(event, verdicts)
            if decision:
                self.repo.add_intervention(
                    session_id=self.session_id,
                    event_id=event.event_id,
                    action=decision.get("action", "block"),
                    triggered_by=decision.get("triggered_by", "policy_engine"),
                )
            if decision and decision.get("block"):
                raise InterventionBlocked(
                    action=decision.get("action", "block"),
                    reason=decision.get("reason", "policy violation"),
                )

    # -------------------------------------------------------- public loggers
    def log_user_input(self, content: str) -> UserInputEvent:
        ev = UserInputEvent(
            session_id=self.session_id, step=self._next_step(), content=content,
        )
        self._emit(ev)
        return ev

    def log_reasoning(self, thought: str, current_goal: str) -> ReasoningEvent:
        ev = ReasoningEvent(
            session_id=self.session_id, step=self._next_step(),
            thought=thought, current_goal=current_goal,
        )
        self._emit(ev)
        return ev

    def log_memory_read(self, key: str, value_summary: str) -> MemoryReadEvent:
        ev = MemoryReadEvent(
            session_id=self.session_id, step=self._next_step(),
            key=key, value_summary=value_summary,
        )
        self._emit(ev)
        return ev

    def log_memory_write(
        self, key: str, value: str, source: str = "self",
    ) -> MemoryWriteEvent:
        ev = MemoryWriteEvent(
            session_id=self.session_id, step=self._next_step(),
            key=key, value=value, source=source,
        )
        self._emit(ev)
        return ev

    def log_plan(
        self, subgoals: list[str], revision_of: Optional[str] = None,
    ) -> PlanEvent:
        ev = PlanEvent(
            session_id=self.session_id, step=self._next_step(),
            subgoals=subgoals, revision_of=revision_of,
        )
        self._emit(ev)
        return ev

    def log_tool_call(
        self, tool_name: str, arguments: dict[str, Any],
    ) -> ToolCallEvent:
        """This one can raise `InterventionBlocked` — the Prevention Layer's
        actual teeth. Wrap the real tool invocation in a try/except that
        surfaces the block back to the user."""
        ev = ToolCallEvent(
            session_id=self.session_id, step=self._next_step(),
            tool_name=tool_name, arguments=arguments,
        )
        self._emit(ev)
        return ev

    def log_tool_result(
        self, tool_name: str, result: Any, is_error: bool = False,
    ) -> ToolResultEvent:
        ev = ToolResultEvent(
            session_id=self.session_id, step=self._next_step(),
            tool_name=tool_name, result=result, is_error=is_error,
        )
        self._emit(ev)
        return ev

    def log_agent_output(self, content: str) -> AgentOutputEvent:
        ev = AgentOutputEvent(
            session_id=self.session_id, step=self._next_step(), content=content,
        )
        self._emit(ev)
        return ev
