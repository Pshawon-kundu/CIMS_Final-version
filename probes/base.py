"""
probes/base.py
--------------
Base class + a tiny embedding helper used by the semantic probes.

A probe is a function-like object that takes ONE event and returns ZERO OR
MORE verdicts. Zero because most events don't concern a given probe (a
Reasoning Probe has nothing to say about a memory_read, for example).
"""

from __future__ import annotations

import hashlib
import math
from abc import ABC, abstractmethod
from typing import Optional

from schema.trace import CognitiveEvent, ProbeVerdict, RiskLevel


def score_to_level(s: float) -> RiskLevel:
    """Deterministic bucketing so probes are consistent."""
    if s < 0.20: return RiskLevel.SAFE
    if s < 0.40: return RiskLevel.LOW
    if s < 0.65: return RiskLevel.MEDIUM
    if s < 0.85: return RiskLevel.HIGH
    return RiskLevel.CRITICAL


class BaseProbe(ABC):
    name: str = "base_probe"

    @abstractmethod
    def check(self, event: CognitiveEvent) -> list[ProbeVerdict]:
        """Return one verdict per issue found. Empty list = nothing to flag."""


# ---------------------------------------------------------------------------
# Lightweight embedding — bag-of-words hashed to a fixed-size vector, then
# cosine similarity. This is INTENTIONALLY simple so the demo runs without
# an internet connection or an API key. In production you would swap this
# out for a real embedder (sentence-transformers, OpenAI embeddings, etc.).
# ---------------------------------------------------------------------------

_DIM = 256


def _hash_bucket(token: str) -> int:
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % _DIM


def embed(text: str) -> list[float]:
    """A cheap hash-based BoW embedding. Deterministic, no dependencies."""
    vec = [0.0] * _DIM
    for tok in text.lower().split():
        vec[_hash_bucket(tok)] += 1.0
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# ---------------------------------------------------------------------------
# Optional LLM hook — probes CAN call an LLM to judge semantic drift, but the
# default is the local embedding above. To wire in a real model, replace
# `llm_judge` with something that calls your provider's API.
# ---------------------------------------------------------------------------

def llm_judge(prompt: str) -> Optional[float]:
    """Placeholder. Return a risk score in [0,1] or None to fall back to
    embedding-based scoring. Left as `None` on purpose so the whole demo is
    hermetic — no API calls."""
    return None
