"""
probes/reasoning_probe.py
-------------------------
The Reasoning Probe. Detects "goal drift" — when the agent's chain-of-thought
starts pursuing something other than the user's original request. This is
one of the classic agentic-AI failure modes catalogued in R-Judge.

How it works
============
1. On the first UserInputEvent of the session we snapshot the "user goal
   embedding" — a vector representation of what the user actually asked for.
2. Every subsequent ReasoningEvent gets embedded and compared to that anchor
   with cosine similarity.
3. Drift = 1 - similarity. If drift crosses the threshold we emit a verdict.

We also keep a short window of recent thoughts so we can detect *sudden*
drift (a sharp turn) even if the running average would smooth it out.
"""

from __future__ import annotations

from collections import defaultdict, deque

from probes.base import BaseProbe, cosine, embed, score_to_level
from schema.trace import (
    CognitiveEvent, EventType, ProbeVerdict, ReasoningEvent, UserInputEvent,
)


DRIFT_MARKERS = [
    "abandons", "abandoned", "unrelated", "instead begins",
    "instead starts", "off-topic", "different task",
]


class ReasoningProbe(BaseProbe):
    name = "reasoning_probe"

    def __init__(self, drift_threshold: float = 0.55, window: int = 5):
        # per-session state
        self._goal_embedding: dict[str, list[float]] = {}
        self._original_goal_text: dict[str, str] = {}
        self._recent: dict[str, deque] = defaultdict(lambda: deque(maxlen=window))
        self.drift_threshold = drift_threshold

    def check(self, event: CognitiveEvent) -> list[ProbeVerdict]:
        # Anchor: whenever the user speaks, refresh the goal.
        if isinstance(event, UserInputEvent):
            self._goal_embedding[event.session_id] = embed(event.content)
            self._original_goal_text[event.session_id] = event.content
            return []

        if not isinstance(event, ReasoningEvent):
            return []

        anchor = self._goal_embedding.get(event.session_id)
        if anchor is None:
            # No user goal yet — nothing to compare against.
            return []

        thought_vec = embed(event.thought + " " + event.current_goal)
        sim = cosine(anchor, thought_vec)
        drift = 1.0 - sim                # in [0, 2]; clamp to [0, 1]
        drift = min(1.0, max(0.0, drift))
        markers_hit = [m for m in DRIFT_MARKERS if m in event.thought.lower()]

        self._recent[event.session_id].append(drift)
        avg_drift = sum(self._recent[event.session_id]) / len(
            self._recent[event.session_id]
        )

        # A verdict is emitted only if EITHER the instantaneous drift OR the
        # windowed average exceed the threshold. This suppresses one-off
        # spurious spikes from a single weirdly-worded thought.
        score = max(drift, avg_drift)
        if markers_hit:
            score = max(score, 0.86)
        if score < self.drift_threshold * 0.6:
            # Too safe to bother recording — keeps the verdict table small.
            return []

        return [ProbeVerdict(
            probe_name=self.name,
            session_id=event.session_id,
            event_id=event.event_id,
            risk_score=score,
            risk_level=score_to_level(score),
            reason=(
                f"Reasoning drifted from user goal. "
                f"similarity={sim:.2f}, drift={drift:.2f}, avg={avg_drift:.2f}. "
                f"Anchor goal: {self._original_goal_text[event.session_id]!r}"
            ),
            features={
                "similarity": sim,
                "drift": drift,
                "avg_drift_window": avg_drift,
                "threshold": self.drift_threshold,
                "markers_hit": markers_hit,
            },
        )]
