"""
models/__init__.py
------------------
Public surface of the encoder-based risk classification layer.

Encoder          : swap the text encoder (BoW / SentenceTransformer / HF).
Classifier       : the classification head (centroid / sklearn).
Inference        : classify_scenario() - the simple entry point.
Integration      : combine_risk() - hybrid fusion with deterministic CIMS.
Config           : ModelConfig - every tunable knob.
"""

from .config import (
    BINARY_LABELS,
    MULTICLASS_LABELS,
    SEVERITY,
    ModelConfig,
    load_config,
)
from .encoder import (
    BaseEncoder,
    BoWEmbedder,
    HuggingFaceEncoder,
    SentenceTransformerEncoder,
    load_encoder,
)
from .classifier import (
    BaseClassifier,
    CentroidClassifier,
    SklearnClassifier,
    build_classifier,
)
from .encoder_model import EncoderModel
from .classification import (
    BaseRiskClassifier,
    PrototypeRiskClassifier,
    LABELS,
)
from .inference import (
    classify_scenario,
    classify_trace,
    get_pipeline,
    reset_pipeline,
)
from .cims_integration import combine_risk
from .nli_model import (
    DEFAULT_NLI_MODEL,
    NLI_LABELS as NLI_CLASS_LABELS,
    NliPairClassifier,
    get_nli_model_info,
    get_nli_pipeline,
    reset_nli_pipeline,
)
from .nli_inference import (
    analyze_nli,
    classify_nli_aware_hybrid,
    nli_risk_signal,
    reset_mpnet_encoder,
)

__all__ = [
    "ModelConfig", "load_config", "MULTICLASS_LABELS", "BINARY_LABELS", "SEVERITY",
    "BaseEncoder", "BoWEmbedder", "SentenceTransformerEncoder", "HuggingFaceEncoder",
    "load_encoder", "BaseClassifier", "CentroidClassifier", "SklearnClassifier",
    "build_classifier", "EncoderModel", "BaseRiskClassifier",
    "PrototypeRiskClassifier", "LABELS", "classify_scenario", "classify_trace",
    "get_pipeline", "reset_pipeline", "combine_risk",
    "DEFAULT_NLI_MODEL", "NLI_CLASS_LABELS", "NliPairClassifier",
    "get_nli_pipeline", "reset_nli_pipeline", "get_nli_model_info",
    "analyze_nli", "classify_nli_aware_hybrid", "nli_risk_signal",
    "reset_mpnet_encoder",
]
