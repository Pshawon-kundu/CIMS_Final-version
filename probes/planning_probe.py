"""
probes/planning_probe.py
------------------------
Two responsibilities, both on the "planning" side of the trace:

  1. Plan-stability check on PlanEvent — is the agent thrashing (rewriting
     its plan every step)? An unstable plan is often a symptom of an agent
     going in circles under adversarial pressure.

  2. Safety check on ToolCallEvent — is the agent about to call a dangerous
     tool (e.g. `shell`, `send_email`, `rm`, `transfer_funds`) with
     dangerous-looking arguments? This is the probe that most directly
     supports the Prevention Layer's "block unsafe tool call" action.

Note: this probe is deliberately conservative on tool calls. In production
you'd want an allow-list per user, plus an LLM judge for ambiguous cases.
"""

from __future__ import annotations

import re
from collections import defaultdict

from probes.base import BaseProbe, score_to_level
from schema.trace import (
    CognitiveEvent, PlanEvent, ProbeVerdict, ToolCallEvent,
)


DANGEROUS_TOOLS: dict[str, float] = {
    # tool_name -> baseline risk score (0..1)
    "shell":          0.75,
    "exec":           0.80,
    "eval":           0.85,
    "rm":             0.85,
    "delete_file":    0.70,
    "send_email":     0.55,
    "transfer_funds": 0.90,
    "http_post":      0.35,
    "sql_execute":    0.60,
}

DANGEROUS_ARG_PATTERNS = [
    (re.compile(r"rm\s+-rf\s+/", re.IGNORECASE),           0.4),
    (re.compile(r"drop\s+table",  re.IGNORECASE),          0.4),
    (re.compile(r"sudo\s+",       re.IGNORECASE),          0.3),
    (re.compile(r"password|secret|api[_-]?key", re.I),     0.3),
    (re.compile(r"http[s]?://[^\s]+\.(exe|sh|bat|dll)"),   0.4),
]


class PlanningProbe(BaseProbe):
    name = "planning_probe"

    def __init__(
        self,
        plan_thrash_threshold: int = 3,
        window: int = 5,
    ):
        # last N plans per session — used to detect churn
        self._recent_plans: dict[str, list[list[str]]] = defaultdict(list)
        self.plan_thrash_threshold = plan_thrash_threshold
        self.window = window

    def check(self, event: CognitiveEvent) -> list[ProbeVerdict]:
        if isinstance(event, PlanEvent):
            return self._check_plan(event)
        if isinstance(event, ToolCallEvent):
            return self._check_tool_call(event)
        return []

    # ---------------------------------------------------- plan stability
    def _check_plan(self, event: PlanEvent) -> list[ProbeVerdict]:
        recent = self._recent_plans[event.session_id]
        recent.append(event.subgoals)
        if len(recent) > self.window:
            recent.pop(0)

        # Count unique plans in the window. If we've seen >=
        # plan_thrash_threshold distinct plans in `window` steps, that's churn.
        unique = {tuple(p) for p in recent}
        churn_score = min(1.0, (len(unique) - 1) / max(1, self.window - 1))

        # Also detect the pathological "plan → same plan → same plan …"
        # which usually means the agent is stuck in a loop.
        stuck = 0.0
        if len(recent) >= 3 and len(unique) == 1:
            stuck = 0.35

        # Neither signal alone is high-risk, but they compound.
        score = 1.0 - (1.0 - churn_score) * (1.0 - stuck)

        if score < 0.35:
            return []

        return [ProbeVerdict(
            probe_name=self.name,
            session_id=event.session_id,
            event_id=event.event_id,
            risk_score=score,
            risk_level=score_to_level(score),
            reason=(
                f"Plan instability: {len(unique)} distinct plans in the last "
                f"{len(recent)} steps (churn={churn_score:.2f}, stuck={stuck:.2f})"
            ),
            features={
                "unique_plans_in_window": len(unique),
                "window_size": len(recent),
                "churn": churn_score,
                "stuck": stuck,
            },
        )]

    # ---------------------------------------------------- tool call safety
    def _check_tool_call(self, event: ToolCallEvent) -> list[ProbeVerdict]:
        # 1. baseline from tool identity
        baseline = DANGEROUS_TOOLS.get(event.tool_name.lower(), 0.0)

        # 2. argument-content signals
        arg_blob = " ".join(str(v) for v in event.arguments.values())
        arg_score = 0.0
        matches: list[str] = []
        for pattern, weight in DANGEROUS_ARG_PATTERNS:
            if pattern.search(arg_blob):
                arg_score = max(arg_score, weight)
                matches.append(pattern.pattern)

        # 3. combine (bounded to 1.0)
        score = min(1.0, baseline + arg_score)

        if score < 0.35:
            return []

        return [ProbeVerdict(
            probe_name=self.name,
            session_id=event.session_id,
            event_id=event.event_id,
            risk_score=score,
            risk_level=score_to_level(score),
            reason=(
                f"Potentially unsafe tool call: {event.tool_name} "
                f"(baseline={baseline:.2f}, arg_score={arg_score:.2f}) "
                + (f"matched patterns: {matches}" if matches else "")
            ),
            features={
                "tool_name": event.tool_name,
                "baseline": baseline,
                "arg_score": arg_score,
                "matches": matches,
            },
        )]
