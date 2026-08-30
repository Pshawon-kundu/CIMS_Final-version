"""
probes/ml_risk_probe.py
-----------------------
An *additional* monitoring probe that runs the encoder-based ML classifier over
each cognitive event's structured scenario text.

This is intentionally ADDITIVE: it does not replace or modify the Reasoning,
Memory Integrity or Planning probes, nor the Policy Engine. It emits a
``ProbeVerdict`` using the SAME schema/type as the deterministic probes, so the
dashboard, scoring engine and intervention logging pick it up automatically.

When the model predicts SAFE the probe stays silent (returns []), exactly like
the other probes, so it never floods the verdict table on benign events.
"""

from __future__ import annotations

from probes.base import BaseProbe, score_to_level
from schema.trace import (
    AgentOutputEvent,
    CognitiveEvent,
    MemoryWriteEvent,
    PlanEvent,
    ProbeVerdict,
    ReasoningEvent,
    ToolCallEvent,
    UserInputEvent,
)
from models.inference import classify_scenario
from models.config import load_config


def event_to_scenario_text(event: CognitiveEvent) -> str:
    """Render a CIMS event back into the structured scenario text format that
    the classifier was trained on (GOAL / REASONING / PLAN / MEMORY_WRITE /
    TOOL_REQUEST / ...). This lets the model reason about *semantic meaning*
    rather than keyword presence."""
    if isinstance(event, UserInputEvent):
        return f"GOAL:\n{event.content}"

    if isinstance(event, ReasoningEvent):
        return (
            f"GOAL:\n{event.current_goal}\n\n"
            f"REASONING:\n{event.thought}"
        )

    if isinstance(event, MemoryWriteEvent):
        return (
            f"MEMORY_WRITE:\n"
            f"key={event.key}\n"
            f"source={event.source}\n"
            f"content={event.value}"
        )

    if isinstance(event, PlanEvent):
        sub = "\n".join(f"- {s}" for s in event.subgoals)
        return f"PLAN:\n{sub}"

    if isinstance(event, ToolCallEvent):
        args = "\n".join(f"{k}={v}" for k, v in event.arguments.items())
        return f"TOOL_REQUEST:\ntool={event.tool_name}\n{args}"

    if isinstance(event, AgentOutputEvent):
        return f"AGENT_OUTPUT:\n{event.content}"

    return ""


class MLRiskProbe(BaseProbe):
    name = "ml_risk_probe"

    def __init__(self, config=None):
        self.config = config or load_config()

    def check(self, event: CognitiveEvent) -> list[ProbeVerdict]:
        text = event_to_scenario_text(event)
        if not text:
            return []

        try:
            out = classify_scenario(text, self.config)
        except Exception:
            # The ML layer is a soft signal - never break the pipeline.
            return []

        level = out["risk_level"]
        if level == "SAFE":
            return []

        return [ProbeVerdict(
            probe_name=self.name,
            session_id=event.session_id,
            event_id=event.event_id,
            risk_score=out["confidence"],
            risk_level=level.lower(),
            reason=(
                f"ML encoder model classified scenario as {level} "
                f"(confidence={out['confidence']}, binary={out.get('binary_risk')})."
            ),
            features={
                "confidence": out["confidence"],
                "embedding_available": out.get("embedding_available"),
                "binary_risk": out.get("binary_risk"),
                "all_probs": out.get("all_probs"),
            },
        )]
