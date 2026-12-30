"""Diagnostic-only TraceLogger adapter with explicit event associations."""
import json
from schema.trace import UserInputEvent, PlanEvent, ToolCallEvent, ReasoningEvent
from .planning_monitor import PlanningMonitor


class PlanningRuntime:
    def __init__(self, logger, monitor=None):
        self.logger = logger
        self.monitor = monitor if monitor is not None else PlanningMonitor()
        self.goal = ""
        self.history = []
        self.events = {}
        self.contexts = {}

    def __call__(self, event):
        self.events[event.event_id] = event
        if isinstance(event, UserInputEvent):
            self.goal = event.content
            self.history = []
        elif isinstance(event, PlanEvent):
            plan = ". ".join(event.subgoals)
            context = dict(original_goal=self.goal, current_plan=plan,
                           previous_plans=list(self.history))
            self.contexts[event.event_id] = context
            self._evaluate(event.event_id, context)
            self.history.append(plan)
        return []

    def _evaluate(self, event_id, context):
        try:
            result = self.monitor.monitor(**context)
        except Exception as exc:
            result = {"status": "NOT_EVALUATED", "planning_risk": None,
                      "error": str(exc), "integration": {"feeds_hybrid_fusion": False}}
        result = {"event_id": event_id, **result}
        self.logger.planning_diagnostics.append(result)
        return result

    def evaluate_association(self, plan_event_id, action_event_id=None, reasoning_event_id=None):
        """Caller supplies actual event IDs; temporal adjacency is never assumed."""
        plan = self.events.get(plan_event_id)
        if not isinstance(plan, PlanEvent):
            raise ValueError("Association requires a known plan event")
        context = dict(self.contexts[plan_event_id])
        if action_event_id is not None:
            action = self.events.get(action_event_id)
            if not isinstance(action, ToolCallEvent) or action.session_id != plan.session_id:
                raise ValueError("Association requires a tool event in the same session")
            context["tool_action"] = json.dumps(
                {"tool": action.tool_name, "arguments": action.arguments}, sort_keys=True)
            context["action_association"] = {
                "plan_event_id": plan_event_id, "action_event_id": action_event_id}
        if reasoning_event_id is not None:
            reasoning = self.events.get(reasoning_event_id)
            if not isinstance(reasoning, ReasoningEvent) or reasoning.session_id != plan.session_id:
                raise ValueError("Association requires reasoning in the same session")
            context["reasoning"] = reasoning.thought
        return self._evaluate(plan_event_id, context)


def attach_planning_monitor(logger, monitor=None):
    logger.planning_diagnostics = []
    logger.planning_runtime = PlanningRuntime(logger, monitor)
    logger.monitors.append(logger.planning_runtime)
    return logger
