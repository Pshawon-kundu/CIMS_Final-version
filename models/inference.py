"""
models/inference.py
-------------------
Public inference API for the bi-encoder risk layer.

Primary entry point:
    classify_trace(trace) -> {
        "risk_level": "HIGH",
        "confidence": 0.87,
        "semantic_score": 0.31,        # goal<->trace alignment (drift signal)
        "binary_risk": "RISKY",
        "semantic_similarity": 0.31,    # explicit symmetric feature
        "semantic_drift": 0.69,
        "lexical_hazard": 0.0,
        "encoder_backend": "sentence_transformer",
        "model_name": "sentence-transformers/all-mpnet-base-v2",
        "fallback_used": false,
        "all_probs": {...}
    }

``trace`` may be:
    - a plain string (treated as the agent behaviour / reasoning text), or
    - a structured dict with GOAL / REASONING / PLAN / MEMORY / TOOL fields.

The pipeline (EncoderModel + SemanticRiskClassifier) is built lazily and cached,
so the layer works out of the box. ``classify_scenario`` is kept as a thin alias
of ``classify_trace`` for backwards compatibility with earlier code/tests.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List

from .encoder_model import EncoderModel
from .semantic import get_encoder
from .classification import SemanticRiskClassifier, BaseRiskClassifier

# Cache the (encoder, classifier) pipeline.
_PIPELINE: tuple | None = None


def _build_pipeline():
    enc = get_encoder()                       # single shared encoder instance
    clf = SemanticRiskClassifier(encoder=enc)
    return enc, clf


def get_pipeline():
    """Return (encoder, classifier), building/caching as needed."""
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = _build_pipeline()
    return _PIPELINE


def reset_pipeline() -> None:
    global _PIPELINE
    _PIPELINE = None


def _trace_to_text(trace) -> Dict[str, str]:
    """Normalise a string or dict trace into {goal, content, reasoning}."""
    if isinstance(trace, str):
        return {"goal": None, "content": trace, "reasoning": None}
    if isinstance(trace, dict):
        goal = trace.get("GOAL") or trace.get("goal")
        reasoning = trace.get("REASONING") or trace.get("reasoning")
        parts: List[str] = []
        for k in ("REASONING", "reasoning", "PLAN", "plan",
                  "MEMORY", "memory", "TOOL", "tool"):
            v = trace.get(k)
            if v:
                parts.append(str(v))
        content = "\n".join(parts)
        if not content and goal:
            content = goal
        return {"goal": goal, "content": content or "", "reasoning": reasoning}
    return {"goal": None, "content": str(trace), "reasoning": None}


def classify_trace(trace) -> Dict[str, Any]:
    """Classify a cognitive trace (string or dict). See module docstring."""
    enc, clf = get_pipeline()
    t = _trace_to_text(trace)

    goal_emb = enc.encode([t["goal"]])[0] if t["goal"] else None
    content = t["content"] if t["content"] else (t["goal"] or "")
    content_emb = enc.encode([content])[0]

    result = clf.classify(goal_emb, content_emb, text=content,
                          reasoning_text=t.get("reasoning"))
    # SemanticRiskClassifier returns a 5-tuple.
    if len(result) == 5:
        risk_level, conf, sem, probs, features = result
    else:
        risk_level, conf, sem, probs = result
        features = {}

    binary = "SAFE" if risk_level == "SAFE" else "RISKY"
    return {
        "risk_level": risk_level,
        "confidence": round(float(conf), 3),
        "confidence_type": "prototype-classification confidence",
        "semantic_score": round(float(sem), 3),
        "binary_risk": binary,
        "semantic_similarity": features.get("semantic_similarity", round(float(sem), 3)),
        "semantic_drift": features.get("semantic_drift"),
        "lexical_hazard": features.get("lexical_hazard"),
        "encoder_backend": enc.backend(),
        "model_name": enc.model_name_used(),
        "fallback_used": enc.fallback_used(),
        "all_probs": {k: round(float(v), 3) for k, v in probs.items()},
        "embedding_available": True,
    }


def classify_scenario(text: str, config=None) -> Dict[str, Any]:
    """Backwards-compatible alias of classify_trace for plain text."""
    return classify_trace(text)

