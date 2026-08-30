"""
models/classifier.py
--------------------
The classification head: maps an embedding vector to a risk label.

Two implementations are provided behind ``BaseClassifier``:

    - CentroidClassifier : a prototype / nearest-centroid head. It computes a
      mean embedding ("centroid") per class during training and classifies by
      softmax over cosine similarity. It needs no extra dependencies and works
      with ANY encoder (including the offline BoW one), which is exactly why
      it is the default head.
    - SklearnClassifier  : a logistic-regression head, used automatically when
      scikit-learn is available. Swapping heads requires no change elsewhere.

Both expose the same ``train / predict_proba / save / load`` surface, and both
emit a multi-class label plus a calibrated-ish confidence plus a full
probability distribution (consumed by the binary SAFE/RISKY task too).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _l2(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    m = max(scores.values())
    exps = {k: math.exp(v - m) for k, v in scores.items()}
    s = sum(exps.values()) or 1.0
    return {k: e / s for k, e in exps.items()}


class BaseClassifier:
    def train(self, X: list[list[float]], y: list[str]) -> "BaseClassifier":
        raise NotImplementedError

    def predict_proba(self, X: list[list[float]]) -> list[tuple[str, float, dict[str, float]]]:
        raise NotImplementedError

    def save(self, path: str) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, data: dict) -> "BaseClassifier":
        raise NotImplementedError


class CentroidClassifier(BaseClassifier):
    """Prototype head: one mean embedding per class, softmax over similarity."""

    def __init__(self, labels: list[str] | None = None, temperature: float = 0.15):
        self.labels: list[str] = list(labels or [])
        self.temperature = temperature
        self.centroids: dict[str, list[float] | None] = {}
        self.priors: dict[str, float] = {}

    def train(self, X: list[list[float]], y: list[str]) -> "CentroidClassifier":
        groups: dict[str, list[list[float]]] = defaultdict(list)
        for x, lab in zip(X, y):
            groups[lab].append(x)

        self.labels = self.labels or sorted(groups.keys())
        total = max(1, len(X))
        for lab in self.labels:
            vecs = groups.get(lab, [])
            if not vecs:
                self.centroids[lab] = None
                self.priors[lab] = 0.0
                continue
            dim = len(vecs[0])
            mean = [0.0] * dim
            for v in vecs:
                for i, val in enumerate(v):
                    mean[i] += val
            mean = [m / len(vecs) for m in mean]
            self.centroids[lab] = _l2(mean)
            self.priors[lab] = len(vecs) / total
        return self

    def _predict_one(self, x: list[float]) -> tuple[str, float, dict[str, float]]:
        scores: dict[str, float] = {}
        for lab in self.labels:
            c = self.centroids.get(lab)
            if c is None:
                scores[lab] = -1e9
            else:
                # cosine similarity already (both vectors are L2-normalized)
                scores[lab] = _dot(x, c) / max(1e-6, self.temperature)
        probs = _softmax(scores)
        best = max(probs, key=lambda k: probs[k])
        return best, probs[best], probs

    def predict_proba(self, X: list[list[float]]):
        return [self._predict_one(x) for x in X]

    def save(self, path: str) -> None:
        payload = {
            "classifier_type": "centroid",
            "labels": self.labels,
            "temperature": self.temperature,
            "centroids": {
                k: (v if v is not None else []) for k, v in self.centroids.items()
            },
            "priors": self.priors,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, data: dict) -> "CentroidClassifier":
        obj = cls(labels=data.get("labels", []), temperature=data.get("temperature", 0.15))
        obj.centroids = {
            k: (v if v else None) for k, v in data.get("centroids", {}).items()
        }
        obj.priors = data.get("priors", {})
        return obj


class SklearnClassifier(BaseClassifier):
    """Logistic-regression head. Used automatically when sklearn is present."""

    def __init__(self, labels: list[str] | None = None, multi_class: str = "auto"):
        self.labels = list(labels or [])
        self.multi_class = multi_class
        self._model = None
        self._enc_dim = 0

    def train(self, X: list[list[float]], y: list[str]) -> "SklearnClassifier":
        try:
            from sklearn.linear_model import LogisticRegression
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(f"scikit-learn not installed: {e}")
        self.labels = self.labels or sorted(set(y))
        self._model = LogisticRegression(max_iter=1000, multi_class=self.multi_class)
        self._model.fit(X, y)
        return self

    def predict_proba(self, X: list[list[float]]):
        import numpy as np  # pragma: no cover

        proba = self._model.predict_proba(X)
        classes = list(self._model.classes_)
        out = []
        for row in proba:
            dist = {cls: float(p) for cls, p in zip(classes, row)}
            best = max(dist, key=lambda k: dist[k])
            out.append((best, dist[best], dist))
        return out

    def save(self, path: str) -> None:
        import numpy as np  # pragma: no cover

        payload = {
            "classifier_type": "sklearn",
            "labels": self.labels,
            "coef": [c.tolist() for c in self._model.coef_],
            "intercept": self._model.intercept_.tolist(),
            "classes": list(self._model.classes_),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, data: dict) -> "SklearnClassifier":  # pragma: no cover
        import numpy as np

        obj = cls(labels=data.get("labels", []))
        from sklearn.linear_model import LogisticRegression

        model = LogisticRegression()
        model.classes_ = np.array(data["classes"])
        model.coef_ = np.array(data["coef"])
        model.intercept_ = np.array(data["intercept"])
        obj._model = model
        return obj


def build_classifier(config) -> BaseClassifier:
    """Factory: choose the head from config."""
    if config.classifier_type == "sklearn":
        try:
            return SklearnClassifier(labels=config.labels)
        except Exception:
            pass
    return CentroidClassifier(labels=config.labels, temperature=config.temperature)
