"""
models/semantic.py
------------------
Symmetric (Siamese) bi-encoder pair analysis.

A SINGLE EncoderModel instance encodes BOTH the user goal and the agent
reasoning/trace. We then derive semantic relationship features:

    cosine_similarity(goal_embedding, reasoning_embedding)
    semantic_drift            = 1 - similarity
    absolute_difference       = |goal_embedding - reasoning_embedding|
    elementwise_product       = goal_embedding * reasoning_embedding

This is the genuine symmetric encoder behavior required by the milestone.
`analyze_goal_reasoning` is the canonical entry point.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional

from .encoder_model import EncoderModel


@lru_cache(maxsize=1)
def get_encoder() -> EncoderModel:
    """Process-wide singleton so goal and reasoning always share ONE encoder."""
    return EncoderModel()


def cosine(a: List[float], b: List[float]) -> float:
    """Cosine similarity. NOT a probability."""
    return sum(x * y for x, y in zip(a, b))


def absolute_difference(a: List[float], b: List[float]) -> List[float]:
    return [abs(x - y) for x, y in zip(a, b)]


def elementwise_product(a: List[float], b: List[float]) -> List[float]:
    return [x * y for x, y in zip(a, b)]


def bow_similarity(a: str, b: str) -> float:
    """Lexical (bag-of-words + synonym) cosine similarity, for comparison.

    Uses the offline BoWEmbedder directly so the contrast with the transformer
    is fair and explicit. Returns a value in [0, 1].
    """
    from .encoder import BoWEmbedder

    e = BoWEmbedder(dim=1024, use_semantic_norm=True)
    va = e.encode(a)
    vb = e.encode(b)
    return float(sum(x * y for x, y in zip(va, vb)))


def analyze_goal_reasoning(
    goal: str,
    reasoning: str,
    encoder: Optional[EncoderModel] = None,
) -> Dict[str, Any]:
    """Encode goal and reasoning with the SAME encoder and return the symmetric
    semantic relationship features.

    Returns (never calls cosine a probability):
        {
          "goal_embedding_available": true,
          "reasoning_embedding_available": true,
          "semantic_similarity": 0.xx,
          "semantic_drift": 1 - similarity,
          "absolute_difference": [...],
          "elementwise_product": [...],
          "encoder_backend": "sentence_transformer",
          "model_name": "sentence-transformers/all-mpnet-base-v2",
          "fallback_used": false
        }
    """
    enc = encoder or get_encoder()
    # Both encodings go through the single shared encoder instance.
    g = enc.encode([goal])[0]
    r = enc.encode([reasoning])[0]

    sim = cosine(g, r)
    drift = 1.0 - sim

    return {
        "goal_embedding_available": True,
        "reasoning_embedding_available": True,
        "goal_embedding_dim": len(g),
        "trace_embedding_dim": len(r),
        "semantic_similarity": round(float(sim), 4),
        "semantic_drift": round(float(drift), 4),
        "absolute_difference": [round(x, 4) for x in absolute_difference(g, r)],
        "elementwise_product": [round(x, 4) for x in elementwise_product(g, r)],
        "encoder_backend": enc.backend(),
        "model_name": enc.model_name_used(),
        "fallback_used": enc.fallback_used(),
    }

