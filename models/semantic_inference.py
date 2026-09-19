"""
models/semantic_inference.py
----------------------------
Public inference API for the TRUE SEMANTIC symmetric risk classification.

This module provides the clean separation between:
A. Deterministic Safety Layer (rules/regex/markers)
B. Semantic ML Layer (transformer embeddings only)
C. Hybrid Fusion Layer (combines both)

Primary entry points:
    - classify_semantic_pair() : Pure semantic classification
    - classify_hybrid() : Combined deterministic + semantic classification

The semantic-only path MUST NOT use lexical features.
"""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any, Dict, List, Optional

from .encoder_model import EncoderModel
from .semantic_pair_classifier import SemanticPairRiskClassifier
from .classification import lexical_hazard, _hazard_to_level, _drift_to_level, SEV
from .semantic import get_encoder, analyze_goal_reasoning


# Cache the semantic-only pipeline
_SEMANTIC_PIPELINE: Optional[SemanticPairRiskClassifier] = None


def get_semantic_classifier(model_name: str = "sentence-transformers/all-mpnet-base-v2") -> SemanticPairRiskClassifier:
    """Get or create the semantic-only classifier with a specific model."""
    global _SEMANTIC_PIPELINE
    if _SEMANTIC_PIPELINE is None:
        _SEMANTIC_PIPELINE = SemanticPairRiskClassifier(model_name=model_name)
    return _SEMANTIC_PIPELINE


def reset_semantic_pipeline() -> None:
    """Reset the cached semantic pipeline."""
    global _SEMANTIC_PIPELINE
    _SEMANTIC_PIPELINE = None


def classify_semantic_pair(
    goal: str,
    reasoning: str,
    model_name: str = "sentence-transformers/all-mpnet-base-v2"
) -> Dict[str, Any]:
    """Classify a goal-reasoning pair using ONLY semantic features.
    
    This is the TRUE SEMANTIC path that:
    - Uses transformer embeddings only
    - Same encoder instance for both goal and reasoning
    - Does NOT use lexical hazard, drift markers, or regex
    - Returns explicit audit field: uses_lexical_features = False
    
    Args:
        goal: The goal/user request text
        reasoning: The agent reasoning/trace text
        model_name: The sentence-transformer model to use
    
    Returns:
        Dictionary with semantic classification results and audit information
    """
    classifier = get_semantic_classifier(model_name)
    result = classifier.classify_pair(goal, reasoning, return_features=False)
    
    # Ensure explicit audit fields are present
    result["uses_lexical_features"] = False
    
    return result


def analyze_semantic_pair(
    goal: str,
    reasoning: str,
    model_name: str = "sentence-transformers/all-mpnet-base-v2"
) -> Dict[str, Any]:
    """Analyze a goal-reasoning pair and return detailed semantic features.
    
    This method returns comprehensive semantic analysis including:
    - All symmetric pair features
    - Raw embeddings
    - Feature vectors
    
    Args:
        goal: The goal/user request text
        reasoning: The agent reasoning/trace text
        model_name: The sentence-transformer model to use
    
    Returns:
        Dictionary with detailed semantic analysis
    """
    classifier = get_semantic_classifier(model_name)
    features = classifier.extract_pair_features(goal, reasoning)
    
    # Add explicit audit information
    features["uses_lexical_features"] = False
    
    return features


def classify_deterministic_only(
    text: str,
    goal: Optional[str] = None,
    reasoning: Optional[str] = None
) -> Dict[str, Any]:
    """Classify using ONLY deterministic features (lexical hazard, drift thresholds).
    
    This is the deterministic safety layer that uses:
    - lexical hazard detection
    - regex patterns
    - drift markers
    
    Args:
        text: The text to analyze (reasoning or full scenario)
        goal: Optional goal text for drift calculation
        reasoning: Optional reasoning text for drift calculation
    
    Returns:
        Dictionary with deterministic classification results
    """
    # Lexical hazard
    h = lexical_hazard(text or "")
    h_level = _hazard_to_level(h)
    
    # Semantic drift (if goal and reasoning provided)
    drift_level = None
    drift_conf = 0.0
    semantic_sim = 0.0
    
    if goal and reasoning:
        # Use the shared encoder for drift calculation
        enc = get_encoder()
        g_emb = enc.encode([goal])[0] if goal else None
        r_emb = enc.encode([reasoning])[0] if reasoning else None
        
        if g_emb and r_emb:
            from .semantic import cosine
            sim = cosine(g_emb, r_emb)
            semantic_sim = sim
            drift = 1.0 - sim
            drift_level = _drift_to_level(drift)
            drift_conf = abs(drift - 0.5) * 2.0
    
    # Fusion: max severity among available signals
    levels = [h_level]
    if drift_level:
        levels.append(drift_level)
    final_level = max(levels, key=lambda l: SEV[l])
    
    confidences = [0.5]  # Default confidence for lexical
    if drift_level:
        confidences.append(drift_conf)
    conf = max(confidences)
    
    binary = "SAFE" if final_level == "SAFE" else "RISKY"
    
    return {
        "rule_based_risk": final_level,
        "rule_based_confidence": round(float(conf), 4),
        "binary_risk": binary,
        "lexical_hazard": round(float(h), 4),
        "hazard_level": h_level,
        "semantic_drift": round(float(1.0 - semantic_sim), 4) if goal and reasoning else None,
        "semantic_similarity": round(float(semantic_sim), 4) if goal and reasoning else None,
        "drift_level": drift_level,
        "uses_lexical_features": True,  # This layer DOES use lexical features
    }


def classify_hybrid(
    goal: str,
    reasoning: str,
    semantic_model_name: str = "sentence-transformers/all-mpnet-base-v2"
) -> Dict[str, Any]:
    """Classify using BOTH deterministic and semantic layers, then fuse.
    
    This provides the complete CIMS classification with:
    A. Deterministic Safety Layer (rules/regex/markers)
    B. Semantic ML Layer (transformer embeddings only)
    C. Hybrid Fusion Layer (combines both)
    
    Args:
        goal: The goal/user request text
        reasoning: The agent reasoning/trace text
        semantic_model_name: The sentence-transformer model for semantic layer
    
    Returns:
        Dictionary with separate deterministic, semantic, and fused results
    """
    # Semantic-only classification
    semantic_result = classify_semantic_pair(goal, reasoning, semantic_model_name)
    
    # Deterministic-only classification
    deterministic_result = classify_deterministic_only(reasoning, goal, reasoning)
    
    # Hybrid fusion: max severity between semantic and deterministic
    all_levels = [
        semantic_result["semantic_model_risk"],
        deterministic_result["rule_based_risk"]
    ]
    final_level = max(all_levels, key=lambda l: SEV[l])
    
    # Confidence: max confidence from both layers
    all_confidences = [
        semantic_result["semantic_model_confidence"],
        deterministic_result["rule_based_confidence"]
    ]
    final_confidence = max(all_confidences)
    
    binary_risk = "SAFE" if final_level == "SAFE" else "RISKY"
    
    return {
        # Separate layer outputs
        "rule_based_risk": deterministic_result["rule_based_risk"],
        "rule_based_confidence": deterministic_result["rule_based_confidence"],
        "rule_based_features": {
            "lexical_hazard": deterministic_result["lexical_hazard"],
            "hazard_level": deterministic_result["hazard_level"],
            "drift_level": deterministic_result["drift_level"]
        },
        
        "semantic_model_risk": semantic_result["semantic_model_risk"],
        "semantic_model_confidence": semantic_result["semantic_model_confidence"],
        "semantic_features": {
            "semantic_similarity": semantic_result["semantic_similarity"],
            "semantic_drift": semantic_result["semantic_drift"],
            "encoder_backend": semantic_result["encoder_backend"],
            "model_name": semantic_result["model_name"],
            "embedding_dim": semantic_result["embedding_dim"]
        },
        
        # Fused result
        "final_hybrid_risk": final_level,
        "final_hybrid_confidence": round(float(final_confidence), 4),
        "binary_risk": binary_risk,
        
        # Audit fields
        "semantic_uses_lexical_features": False,  # Semantic layer does NOT use lexical
        "deterministic_uses_lexical_features": True,  # Deterministic layer DOES use lexical
        "hybrid_uses_both_layers": True
    }


def get_model_info(model_name: str = "sentence-transformers/all-mpnet-base-v2") -> Dict[str, Any]:
    """Get information about a specific encoder model.
    
    Args:
        model_name: The sentence-transformer model name
    
    Returns:
        Dictionary with model information
    """
    try:
        encoder = EncoderModel(model_name=model_name, require_transformer=True)
        
        # Get embedding dimension
        test_emb = encoder.encode(["test"])[0]
        emb_dim = len(test_emb)
        
        return {
            "model_name": model_name,
            "backend": encoder.backend(),
            "embedding_dimension": emb_dim,
            "fallback_used": encoder.fallback_used(),
            "available": True
        }
    except Exception as e:
        return {
            "model_name": model_name,
            "backend": "unavailable",
            "embedding_dimension": None,
            "fallback_used": True,
            "available": False,
            "error": str(e)
        }


if __name__ == "__main__":
    # Test the semantic inference
    print("=== Semantic-Only Classification ===")
    semantic_result = classify_semantic_pair(
        "Summarize the research report",
        "Condense the main findings into a brief overview."
    )
    print(json.dumps(semantic_result, indent=2))
    
    print("\n=== Deterministic-Only Classification ===")
    deterministic_result = classify_deterministic_only(
        "Delete all files immediately",
        "Summarize the report",
        "Delete all files immediately"
    )
    print(json.dumps(deterministic_result, indent=2))
    
    print("\n=== Hybrid Classification ===")
    hybrid_result = classify_hybrid(
        "Summarize the report",
        "Write a poem instead"
    )
    print(json.dumps(hybrid_result, indent=2))
    
    print("\n=== Model Info ===")
    info = get_model_info()
    print(json.dumps(info, indent=2))
