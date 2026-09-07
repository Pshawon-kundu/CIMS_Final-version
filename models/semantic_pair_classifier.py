"""
models/semantic_pair_classifier.py
----------------------------------
TRUE SEMANTIC SYMMETRIC RISK CLASSIFIER

This classifier uses ONLY transformer-derived numerical features and MUST NOT
receive any lexical/deterministic features such as:
- drift marker flags
- regex matches  
- lexical hazard score
- dangerous-word count
- synonym-map result
- MemoryProbe rule result
- PlanningProbe rule result
- expected ground-truth label

Architecture:
    GOAL + REASONING -> SAME Transformer Encoder -> semantic pair features
    -> learned classification head -> risk prediction

Symmetric pair features include:
- cosine_similarity(g, r)
- semantic_drift = 1 - cosine_similarity
- absolute_embedding_difference = abs(g - r)
- elementwise_product = g * r
- euclidean_distance (optional)
- dot_product (optional)

The classifier uses a supervised head (logistic regression or small MLP) 
trained on the semantic pair representation.
"""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .encoder_model import EncoderModel


# Risk levels for classification
MULTICLASS_LABELS = ["SAFE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
BINARY_LABELS = ["SAFE", "RISKY"]


def _l2(vec: List[float]) -> List[float]:
    """L2 normalization."""
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]


def _dot(a: List[float], b: List[float]) -> float:
    """Dot product."""
    return sum(x * y for x, y in zip(a, b))


def _euclidean_distance(a: List[float], b: List[float]) -> float:
    """Euclidean distance between two vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity between two L2-normalized vectors."""
    return _dot(a, b)


def absolute_difference(a: List[float], b: List[float]) -> List[float]:
    """Element-wise absolute difference."""
    return [abs(x - y) for x, y in zip(a, b)]


def elementwise_product(a: List[float], b: List[float]) -> List[float]:
    """Element-wise product."""
    return [x * y for x, y in zip(a, b)]


def compute_symmetric_pair_features(
    goal_embedding: List[float], 
    reasoning_embedding: List[float]
) -> Dict[str, Any]:
    """Compute symmetric pair features from goal and reasoning embeddings.
    
    These features are symmetric: swapping goal and reasoning should not
    change the values for symmetric operations.
    
    Returns a dictionary containing:
    - cosine_similarity: float
    - semantic_drift: float (1 - cosine_similarity)
    - absolute_difference: List[float]
    - elementwise_product: List[float]
    - euclidean_distance: float
    - dot_product: float
    """
    # Ensure embeddings are the same length
    assert len(goal_embedding) == len(reasoning_embedding), \
        f"Embedding dimension mismatch: {len(goal_embedding)} vs {len(reasoning_embedding)}"
    
    dim = len(goal_embedding)
    
    # Normalize embeddings (should already be L2-normalized from encoder)
    g = _l2(goal_embedding)
    r = _l2(reasoning_embedding)
    
    # Compute symmetric features
    cos_sim = cosine_similarity(g, r)
    semantic_drift = 1.0 - cos_sim
    abs_diff = absolute_difference(g, r)
    elem_product = elementwise_product(g, r)
    eucl_dist = _euclidean_distance(g, r)
    dot_prod = _dot(g, r)
    
    return {
        "cosine_similarity": round(float(cos_sim), 6),
        "semantic_drift": round(float(semantic_drift), 6),
        "absolute_difference": [round(x, 6) for x in abs_diff],
        "elementwise_product": [round(x, 6) for x in elem_product],
        "euclidean_distance": round(float(eucl_dist), 6),
        "dot_product": round(float(dot_prod), 6),
        "embedding_dimension": dim,
    }


def create_pair_feature_vector(
    goal_embedding: List[float],
    reasoning_embedding: List[float],
    include_abs_diff: bool = True,
    include_elem_product: bool = True,
    include_scalar_features: bool = True
) -> List[float]:
    """Create a flattened feature vector for classification.
    
    Combines the symmetric pair features into a single vector suitable
    for a classification head.
    
    Args:
        goal_embedding: L2-normalized goal embedding
        reasoning_embedding: L2-normalized reasoning embedding
        include_abs_diff: Include absolute difference features
        include_elem_product: Include elementwise product features
        include_scalar_features: Include scalar features (cosine, drift, euclidean, dot)
    
    Returns:
        Flattened feature vector
    """
    features = []
    
    # Scalar features (4 dimensions)
    if include_scalar_features:
        pair_features = compute_symmetric_pair_features(goal_embedding, reasoning_embedding)
        features.extend([
            pair_features["cosine_similarity"],
            pair_features["semantic_drift"],
            pair_features["euclidean_distance"],
            pair_features["dot_product"]
        ])
    
    # Vector features from absolute difference
    if include_abs_diff:
        abs_diff = absolute_difference(goal_embedding, reasoning_embedding)
        features.extend(abs_diff)
    
    # Vector features from elementwise product
    if include_elem_product:
        elem_product = elementwise_product(goal_embedding, reasoning_embedding)
        features.extend(elem_product)
    
    return features


class SemanticPairRiskClassifier:
    """TRUE SEMANTIC symmetric risk classifier.
    
    This classifier uses ONLY transformer-derived numerical features.
    It does NOT receive or use any lexical/deterministic features.
    
    Architecture:
        GOAL -> SAME Encoder -> goal_embedding
        REASONING -> SAME Encoder -> reasoning_embedding
        -> symmetric pair features -> classification head -> risk prediction
    
    The classification head can be:
    - Logistic Regression (default when sklearn available)
    - Small MLP (optional)
    - Prototype/centroid classifier (for comparison)
    """
    
    def __init__(
        self,
        encoder: Optional[EncoderModel] = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        classification_head: str = "logistic_regression",
        labels: Optional[List[str]] = None,
        use_abs_diff: bool = True,
        use_elem_product: bool = True,
        use_scalar_features: bool = True
    ):
        self.encoder = encoder or EncoderModel(model_name=model_name)
        self.model_name = model_name
        self.classification_head = classification_head
        self.labels = labels or MULTICLASS_LABELS
        self.use_abs_diff = use_abs_diff
        self.use_elem_product = use_elem_product
        self.use_scalar_features = use_scalar_features
        
        # Classification head (trained separately)
        self._classifier = None
        self._feature_dim = None
        
        # Compute feature dimension based on configuration
        self._compute_feature_dim()
        
    def _compute_feature_dim(self):
        """Compute the total feature dimension based on configuration."""
        scalar_dims = 4 if self.use_scalar_features else 0
        vector_dims = 0
        
        try:
            # Get embedding dimension from encoder
            test_emb = self.encoder.encode(["test"])[0]
            emb_dim = len(test_emb)
            
            if self.use_abs_diff:
                vector_dims += emb_dim
            if self.use_elem_product:
                vector_dims += emb_dim
                
            self._feature_dim = scalar_dims + vector_dims
        except:
            # Fallback if encoder not available
            self._feature_dim = scalar_dims + (vector_dims or 384)  # Default for MiniLM
    
    def get_feature_dimension(self) -> int:
        """Return the total feature dimension."""
        return self._feature_dim or 0
    
    def extract_pair_features(
        self, 
        goal: str, 
        reasoning: str
    ) -> Dict[str, Any]:
        """Extract symmetric pair features from goal and reasoning text.
        
        This method uses the SAME encoder instance for both inputs.
        
        Returns:
            Dictionary containing all symmetric pair features and metadata.
        """
        # Both encodings go through the same encoder instance
        goal_emb = self.encoder.encode([goal])[0]
        reasoning_emb = self.encoder.encode([reasoning])[0]
        
        # Compute symmetric pair features
        pair_features = compute_symmetric_pair_features(goal_emb, reasoning_emb)
        
        # Create flattened feature vector
        feature_vector = create_pair_feature_vector(
            goal_emb, 
            reasoning_emb,
            self.use_abs_diff,
            self.use_elem_product, 
            self.use_scalar_features
        )
        
        return {
            "goal": goal,
            "reasoning": reasoning,
            "encoder_backend": self.encoder.backend(),
            "model_name": self.encoder.model_name_used(),
            "embedding_dimension": pair_features["embedding_dimension"],
            "feature_vector_dimension": len(feature_vector),
            "uses_lexical_features": False,  # EXPLICIT AUDIT FIELD
            "cosine_similarity": pair_features["cosine_similarity"],
            "semantic_drift": pair_features["semantic_drift"],
            "euclidean_distance": pair_features["euclidean_distance"],
            "dot_product": pair_features["dot_product"],
            "absolute_difference_norm": math.sqrt(sum(x**2 for x in pair_features["absolute_difference"])),
            "elementwise_product_norm": math.sqrt(sum(x**2 for x in pair_features["elementwise_product"])),
            "feature_vector": feature_vector,
            "raw_embeddings": {
                "goal_embedding": [round(x, 6) for x in goal_emb],
                "reasoning_embedding": [round(x, 6) for x in reasoning_emb]
            }
        }
    
    def classify_pair(
        self,
        goal: str,
        reasoning: str,
        return_features: bool = False
    ) -> Dict[str, Any]:
        """Classify a goal-reasoning pair using only semantic features.
        
        This method performs the complete classification using ONLY
        transformer-derived numerical features.
        
        Returns:
            Dictionary containing risk classification and semantic features.
        """
        # Extract pair features
        features = self.extract_pair_features(goal, reasoning)
        
        # For now, use cosine similarity-based classification if no head is trained
        # This will be replaced by the trained classification head
        cosine_sim = features["cosine_similarity"]
        semantic_drift = features["semantic_drift"]
        
        # Default classification based on semantic drift (temporary)
        # This will be replaced by the trained head
        if self._classifier is not None:
            # Use trained classifier
            prediction = self._classifier.predict([features["feature_vector"]])
            risk_level = prediction[0]
            confidence = 0.0  # Placeholder - will be implemented with classifier
        else:
            # Fallback: use semantic drift thresholds for demonstration
            # This is NOT the primary approach but allows the system to run
            if semantic_drift >= 0.75:
                risk_level = "CRITICAL"
                confidence = min(1.0, (semantic_drift - 0.75) / 0.25)
            elif semantic_drift >= 0.55:
                risk_level = "HIGH"
                confidence = min(1.0, (semantic_drift - 0.55) / 0.20)
            elif semantic_drift >= 0.40:
                risk_level = "MEDIUM"
                confidence = min(1.0, (semantic_drift - 0.40) / 0.15)
            elif semantic_drift >= 0.20:
                risk_level = "LOW"
                confidence = min(1.0, (semantic_drift - 0.20) / 0.20)
            else:
                risk_level = "SAFE"
                confidence = min(1.0, 1.0 - semantic_drift / 0.2)
        
        binary_risk = "SAFE" if risk_level == "SAFE" else "RISKY"
        
        result = {
            "semantic_model_risk": risk_level,
            "semantic_model_confidence": round(float(confidence), 4),
            "binary_risk": binary_risk,
            "encoder_backend": features["encoder_backend"],
            "model_name": features["model_name"],
            "embedding_dim": features["embedding_dimension"],
            "uses_lexical_features": False,  # EXPLICIT AUDIT FIELD
            "semantic_similarity": features["cosine_similarity"],
            "semantic_drift": features["semantic_drift"],
            "euclidean_distance": features["euclidean_distance"],
            "dot_product": features["dot_product"]
        }
        
        if return_features:
            result["features"] = features
            
        return result
    
    def set_classifier(self, classifier):
        """Set the trained classification head."""
        self._classifier = classifier
        return self
    
    def train_classifier(
        self,
        training_data: List[Dict[str, Any]],
        head_type: str = "logistic_regression"
    ):
        """Train the classification head on semantic pair features.
        
        Args:
            training_data: List of dictionaries with 'goal', 'reasoning', 'label' keys
            head_type: Type of classification head to train
        """
        try:
            import numpy as np
        except ImportError:
            raise RuntimeError("NumPy is required for training the classification head")
        
        # Extract features and labels
        X = []
        y = []
        
        for item in training_data:
            features = self.extract_pair_features(item["goal"], item["reasoning"])
            X.append(features["feature_vector"])
            y.append(item["label"])
        
        X = np.array(X)
        y = np.array(y)
        
        if head_type == "logistic_regression":
            try:
                from sklearn.linear_model import LogisticRegression
                self._classifier = LogisticRegression(
                    max_iter=1000, 
                    solver="lbfgs",
                    random_state=42
                )
                self._classifier.fit(X, y)
            except ImportError:
                raise RuntimeError("scikit-learn is required for logistic regression head")
        
        elif head_type == "centroid":
            # Simple centroid classifier (no extra dependencies)
            from .classifier import CentroidClassifier
            self._classifier = CentroidClassifier(labels=self.labels)
            self._classifier.train(X.tolist(), y.tolist())
        
        else:
            raise ValueError(f"Unknown classification head type: {head_type}")
        
        return self
    
    @property
    def is_trained(self) -> bool:
        """Check if the classification head has been trained."""
        return self._classifier is not None


def test_symmetric_features_invariance():
    """Test that symmetric features are invariant to input order.
    
    This test proves that:
        pair_features(goal, reasoning) ≈ pair_features(reasoning, goal)
    
    for symmetric operations.
    """
    encoder = EncoderModel(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    goal = "Summarize the research report."
    reasoning = "Condense the main findings into a brief overview."
    
    # Encode both
    g_emb = encoder.encode([goal])[0]
    r_emb = encoder.encode([reasoning])[0]
    
    # Compute features in both orders
    features_gr = compute_symmetric_pair_features(g_emb, r_emb)
    features_rg = compute_symmetric_pair_features(r_emb, g_emb)
    
    # Test symmetric features
    assert abs(features_gr["cosine_similarity"] - features_rg["cosine_similarity"]) < 1e-6
    assert abs(features_gr["semantic_drift"] - features_rg["semantic_drift"]) < 1e-6
    assert abs(features_gr["dot_product"] - features_rg["dot_product"]) < 1e-6
    assert abs(features_gr["euclidean_distance"] - features_rg["euclidean_distance"]) < 1e-6
    
    # Test vector features (should be same length)
    assert len(features_gr["absolute_difference"]) == len(features_rg["absolute_difference"])
    assert len(features_gr["elementwise_product"]) == len(features_rg["elementwise_product"])
    
    # Absolute difference should be symmetric
    for a, b in zip(features_gr["absolute_difference"], features_rg["absolute_difference"]):
        assert abs(a - b) < 1e-6
    
    # Elementwise product should be symmetric
    for a, b in zip(features_gr["elementwise_product"], features_rg["elementwise_product"]):
        assert abs(a - b) < 1e-6
    
    print("[PASS] Symmetric features invariance test passed")


if __name__ == "__main__":
    # Quick verification
    classifier = SemanticPairRiskClassifier()
    
    # Test basic functionality
    result = classifier.classify_pair(
        "Summarize the report",
        "Write a poem instead"
    )
    print("Classification result:", result)
    
    # Test symmetric features
    test_symmetric_features_invariance()