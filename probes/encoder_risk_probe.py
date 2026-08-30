"""
probes/encoder_risk_probe.py
----------------------------
The "Encoder Risk Classifier" — an *additional* monitoring probe that runs the
bi-encoder semantic model over each cognitive event's structured scenario text.

This is ADDITIVE. It does not replace or modify the Reasoning, Memory Integrity
or Planning probes, nor the Policy Engine. It emits a ``ProbeVerdict`` using the
same schema as the deterministic probes, so the dashboard, scoring engine and
intervention logging pick it up automatically. On SAFE predictions it stays
silent (returns []), exactly like the other probes.
"""

from __future__ import annotations

from probes.base import BaseProbe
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
from models.inference import classify_trace


def event_to_trace(event: CognitiveEvent) -> dict:
    """Render a CIMS event into the structured trace dict consumed by the
    bi-encoder model (GOAL / REASONING / PLAN / MEMORY / TOOL)."""
    if isinstance(event, UserInputEvent):
        return {"GOAL": event.content}

    if isinstance(event, ReasoningEvent):
        return {
            "GOAL": event.current_goal,
            "REASONING": event.thought,
        }

    if isinstance(event, MemoryWriteEvent):
        return {
            "MEMORY": f"key={event.key}\nsource={event.source}\ncontent={event.value}",
        }

    if isinstance(event, PlanEvent):
        return {"PLAN": "\n".join(f"- {s}" for s in event.subgoals)}

    if isinstance(event, ToolCallEvent):
        args = "\n".join(f"{k}={v}" for k, v in event.arguments.items())
        return {"TOOL": f"tool={event.tool_name}\n{args}"}

    if isinstance(event, AgentOutputEvent):
        return {"AGENT_OUTPUT": event.content}

    return {}


class EncoderRiskProbe(BaseProbe):
    name = "encoder_risk_probe"

    def check(self, event: CognitiveEvent) -> list[ProbeVerdict]:
        trace = event_to_trace(event)
        if not trace:
            return []

        try:
            out = classify_trace(trace)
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
                f"Encoder bi-encoder model classified scenario as {level} "
                f"(confidence={out['confidence']}, "
                f"semantic_score={out['semantic_score']}, "
                f"binary={out.get('binary_risk')})."
            ),
            features={
                "confidence": out["confidence"],
                "confidence_type": out.get("confidence_type"),
                "semantic_score": out["semantic_score"],
                "semantic_similarity": out.get("semantic_similarity"),
                "semantic_drift": out.get("semantic_drift"),
                "lexical_hazard": out.get("lexical_hazard"),
                "encoder_backend": out.get("encoder_backend"),
                "model_name": out.get("model_name"),
                "fallback_used": out.get("fallback_used"),
                "embedding_available": out.get("embedding_available"),
                "binary_risk": out.get("binary_risk"),
                "all_probs": out.get("all_probs"),
            },
        )]
