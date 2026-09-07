"""
models/config.py
----------------
Configuration for the encoder-based risk classification layer.

This module centralises every tunable knob so the encoder, the classification
head and the dataset/artifact paths can all be swapped without touching code
elsewhere. ``ModelConfig`` is the single source of truth that ``encoder.py``,
``classifier.py`` and ``inference.py`` read from.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Project layout anchors. The project must be run from the CIMS package root
# (the directory that also contains ``trace/`` and ``probes/``) so that the
# local packages shadow stdlib names correctly.
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent          # .../cims
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_DATASET = DATA_DIR / "scenario_dataset.json"
DEFAULT_ARTIFACT = MODELS_DIR / "artifacts" / "classifier.json"
DEFAULT_CONFIG_FILE = MODELS_DIR / "model_config.json"

# ---------------------------------------------------------------------------
# Label vocabulary. The multi-class task uses five ordered risk levels.
# The binary task collapses everything except SAFE into RISKY.
# ---------------------------------------------------------------------------
MULTICLASS_LABELS = ["SAFE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
BINARY_LABELS = ["SAFE", "RISKY"]

# Severity ordering used by the hybrid decision layer.
SEVERITY = {"SAFE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}


@dataclass
class ModelConfig:
    """All knobs for the ML risk layer in one place."""

    # Which encoder implementation to instantiate.
    #   "sentence_transformer" -> sentence-transformers model (PREFERRED; active path)
    #   "bow"                -> offline hashed bag-of-words + semantic normalization (fallback)
    #   "hf"                 -> HuggingFace AutoModel encoder (BERT/RoBERTa)
    # NOTE: models/encoder_model.py.EncoderModel always *prefers* the real
    # Sentence-Transformer and only uses "bow" as an explicit fallback.
    encoder_name: str = "sentence_transformer"

    # Model id/path used only when the encoder needs one (ST / HF).
    # Supported models: sentence-transformers/all-MiniLM-L6-v2, sentence-transformers/all-mpnet-base-v2
    model_name_or_path: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Embedding dimensionality for the BoW encoder.
    embedding_dim: int = 1024

    # Classification head. "centroid" = prototype classifier (works with any
    # encoder, no extra deps); "sklearn" = logistic regression (if installed).
    classifier_type: str = "centroid"

    labels: list[str] = field(default_factory=lambda: list(MULTICLASS_LABELS))

    # Softmax temperature for centroid confidence. Lower -> sharper confidence.
    temperature: float = 0.15

    # Whether the BoW encoder applies the domain synonym/lemma map.
    use_semantic_norm: bool = True

    dataset_path: str = str(DEFAULT_DATASET)
    artifact_path: str = str(DEFAULT_ARTIFACT)

    # Below this model confidence we defer to the deterministic rule engine.
    confidence_floor: float = 0.5

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    @classmethod
    def load(cls, path=None) -> "ModelConfig":
        p = Path(path) if path else DEFAULT_CONFIG_FILE
        if p.exists():
            try:
                return cls.from_dict(json.loads(p.read_text()))
            except Exception:
                return cls()
        return cls()

    def save(self, path=None) -> None:
        p = Path(path) if path else DEFAULT_CONFIG_FILE
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2))


def load_config(path=None) -> ModelConfig:
    """Convenience wrapper around ``ModelConfig.load``."""
    return ModelConfig.load(path)
