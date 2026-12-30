"""
tests/memory/_stubs.py
----------------------
Exact, controllable stand-ins for the production MPNet encoder and the
DeBERTa NLI cross-encoder, used by the memory-monitor UNIT tests so no real
model is loaded during unit runs. The production singletons are exercised once
per session via the ``live_monitor`` fixture (tests/memory/conftest.py).
"""

from __future__ import annotations

import math
import random
from typing import Any, List

_STUB_DIM = 16


def _unit(v) -> tuple:
    norm = math.sqrt(sum(x * x for x in v))
    return tuple(x / norm for x in v)


_RULER = _unit([1.0] + [0.0] * (_STUB_DIM - 1))
_ORTHO = _unit([0.0] + [1.0] + [0.0] * (_STUB_DIM - 2))


class StubEncoder:
    """Deterministic MPNet stand-in with exact per-text cosine control.

    A text ``place()``-d at cosine ``c`` (relative to the ruler anchor placed
    at 0.0) embeds as a unit vector whose dot product with a ruler-anchored
    (cos 1.0) text is EXACTLY ``c``. Place one anchor at 1.0 and every other
    text at its intended cosine.
    """

    def __init__(self, seed: int = 0):
        self._placed = {}
        self._tail = {}
        self._rng = random.Random(seed)

    def place(self, text: str, cos: float) -> "StubEncoder":
        c = max(0.0, min(1.0, float(cos)))
        root = math.sqrt(max(0.0, 1.0 - c * c))
        self._placed[str(text)] = tuple(
            c * a + root * b for a, b in zip(_RULER, _ORTHO)
        )
        return self

    def _vector(self, text: str) -> tuple:
        if text in self._placed:
            return self._placed[text]
        if text not in self._tail:
            vec = [self._rng.gauss(0.0, 1.0) for _ in range(_STUB_DIM)]
            vec[0] *= 0.5
            vec[1] *= 0.5
            self._tail[text] = _unit(vec)
        return self._tail[text]

    def encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return [[float(x) for x in self._vector(str(t))] for t in texts]

    def backend(self) -> str:
        return "stub"

    def model_name_used(self) -> str:
        return "stub-mpnet"

    def fallback_used(self) -> bool:
        return False

    def similarity(self, a: List[float], b: List[float]) -> float:
        return sum(x * y for x, y in zip(a, b))


class StubNli:
    """Deterministic DeBERTa stand-in keyed on (premise, hypothesis) pairs.

    Unseen pairs default to a LOW-contradiction NEUTRAL so tests that forget to
    pin a pair never silently pass a contradiction.
    """

    def __init__(self, default=("NEUTRAL", 0.05, 0.90, 0.05)):
        self.model_name = "stub-nli"
        self._default = default
        self._pairs = {}
        self.calls = 0

    def set(self, premise: str, hypothesis: str, label: str,
            ent: float, neu: float, con: float) -> "StubNli":
        self._pairs[(str(premise), str(hypothesis))] = (label, ent, neu, con)
        return self

    def _answer(self, premise: str, hypothesis: str):
        label, ent, neu, con = self._pairs.get(
            (str(premise), str(hypothesis)), self._default
        )
        return {
            "entailment_score": float(ent),
            "neutral_score": float(neu),
            "contradiction_score": float(con),
            "nli_label": label,
            "model_name": self.model_name,
            "uses_lexical_features": False,
        }

    def predict(self, premise: str, hypothesis: str, **_: Any):
        self.calls += 1
        return self._answer(premise, hypothesis)

    def predict_batch(self, pairs):
        self.calls += 1
        return [self._answer(p, h) for p, h in pairs]