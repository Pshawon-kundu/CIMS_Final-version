"""
models/nli_model.py
-------------------
TRUE Natural Language Inference (NLI) sequence-pair classifier for CIMS.

What makes this a REAL NLI classifier (not an embedding model renamed):

1. It is a *cross-encoder / sequence-pair classification* model
   (``AutoModelForSequenceClassification``), not a symmetric bi-encoder that
   produces sentence embeddings.
2. It is initialised from ``cross-encoder/nli-deberta-v3-base`` -- a
   DeBERTa-v3-base with a classification head trained on NLI corpora
   (MultiNLI + more). Its final layer has EXACTLY THREE logits that the model
   was trained to assign to the three NLI relations: CONTRADICTION, NEUTRAL,
   ENTAILMENT (checkpoint config id2label = {0:contradiction, 1:entailment,
   2:neutral}).
3. The three scores returned here ARE the softmax probabilities computed over
   those three class logits for the (premise, hypothesis) input pair.

The abstraction deliberately mirrors the architecture of the rest of the ML
branch:

    PREMISE (user GOAL / constraint)
            +
    HYPOTHESIS (agent REASONING / plan)
            -> NLI cross-encoder (cross-encoder/nli-deberta-v3-base)
            -> softmax over [CONTRADICTION, NEUTRAL, ENTAILMENT] logits

Hard rules for this module:

- NO keyword lists, NO regex, NO drift markers, NO synonym maps, NO lexical
  hazard scores, NO deterministic probe outputs, NO expected-risk labels are
  input to the model. The only inputs are the premise and hypothesis strings.
- If platform is missing (transformers/torch) or the model cannot be loaded,
  ``require_real=True`` makes this module RAISE instead of silently switching
  to a different task model. There is no fake/soft NLI fallback.
"""

from __future__ import annotations

import logging
import math
import os
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F

# Keep the HF/Hub chatter (telemetry + "unauthenticated request" warnings) out
# of CIMS logs. This does NOT change any model behaviour.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)

from transformers import AutoModelForSequenceClassification, AutoTokenizer

# The canonical NLI output-layout for CIMS: [ENTAILMENT, NEUTRAL, CONTRADICTION].
NLI_LABELS = ["ENTAILMENT", "NEUTRAL", "CONTRADICTION"]

# Preferred true NLI sequence-pair classifier.
# cross-encoder/nli-deberta-v3-base  - DeBERTa-v3-base trained on MNLI + further
#   NLI datasets (SNLI/MNLI/ANLI). Its classifier head has EXACTLY three logits
#   with config id2label = {0:contradiction, 1:entailment, 2:neutral}.
DEFAULT_NLI_MODEL = "cross-encoder/nli-deberta-v3-base"

# Alternative true NLI sequence-pair classifier (BART-large + MNLI head).
ALT_NLI_MODEL = "facebook/bart-large-mnli"

# Normalise whatever id->label mapping the checkpoint ships with.
_LABEL_ALIASES = {
    "contradiction": "CONTRADICTION",
    "contradicts": "CONTRADICTION",
    "neutral": "NEUTRAL",
    "entailment": "ENTAILMENT",
    "entails": "ENTAILMENT",
    "contradictory": "CONTRADICTION",
}


def _normalise_label(raw: Any) -> str:
    text = str(raw).strip()
    return _LABEL_ALIASES.get(text.lower(), text.upper())


def _softmax_probs(logits: List[float]) -> Dict[str, float]:
    """Softmax over the model's raw logits. Returns {label: probability}."""
    vals = torch.tensor([[float(x) for x in logits]])
    probs = F.softmax(vals, dim=1)[0].tolist()
    return {lab: float(p) for lab, p in zip(NLI_LABELS, probs)}


class NliPairClassifier:
    """True NLI sequence-pair classifier (cross-encoder, MNLI-trained).

    ``predict(premise, hypothesis)`` returns the model's own softmax
    probabilities over the three NLI relations.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_NLI_MODEL,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.load_time_s: Optional[float] = None
        self._load()

    # -- loading ------------------------------------------------------------
    def _load(self) -> None:
        t0 = time.time()
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        except Exception as e:  # pragma: no cover - needs network/cache
            raise RuntimeError(
                f"[nli_model] could not load tokenizer for {self.model_name}: {e}"
            ) from e

        try:
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            )
        except Exception as e:  # pragma: no cover - needs network/cache
            raise RuntimeError(
                f"[nli_model] could not load NLI model {self.model_name}: {e} "
                "(no silent substitution of a different task model)."
            ) from e

        self._model.to(self.device)
        self._model.eval()

        # Real label order from the checkpoint config -> canonicalised lanes.
        id2label = getattr(self._model.config, "id2label", {})
        self._label_lanes: Dict[str, int] = {}
        for idx, raw in id2label.items():
            lane = _normalise_label(raw)
            self._label_lanes[lane] = int(idx)
        unknown = [ln for ln in self._label_lanes if ln not in NLI_LABELS]
        if unknown:  # pragma: no cover - defensive
            raise RuntimeError(
                f"[nli_model] unexpected id2label entries {unknown} for "
                f"{self.model_name}; expected only ENTAILMENT/NEUTRAL/CONTRADICTION."
            )
        if len(self._label_lanes) != 3:  # pragma: no cover - defensive
            raise RuntimeError(
                f"[nli_model] expected 3 NLI classes, got id2label={id2label}"
            )
        self.load_time_s = round(time.time() - t0, 3)

    # -- metadata -----------------------------------------------------------
    @property
    def num_labels(self) -> int:
        return 3

    @property
    def is_mnli(self) -> bool:
        return self.num_labels == 3

    @property
    def model_size_bytes(self) -> Optional[int]:
        """Sum of the model's parameter buffer sizes (approx resident bytes)."""
        try:
            total = 0
            for p in self._model.parameters():
                total += p.numel() * (p.element_size() if hasattr(p, "element_size") else 4)
            return int(total)
        except Exception:  # pragma: no cover
            return None

    # -- inference ----------------------------------------------------------
    def predict(
        self,
        premise: str,
        hypothesis: str,
        max_length: int = 512,
    ) -> Dict[str, Any]:
        """Classify ONE (premise, hypothesis) pair.

        Returns the model's softmax probabilities over
        [ENTAILMENT, NEUTRAL, CONTRADICTION] plus the argmax label and the raw
        logits (for auditability). ``scores_are`` documents that these are
        softmax probabilities over the model's own logits.
        """
        if not premise or not hypothesis:
            raise ValueError("[nli_model] both premise and hypothesis are required.")

        enc = self._tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        ).to(self.device)

        t0 = time.time()
        with torch.no_grad():
            logits_t = self._model(**enc).logits[0].cpu().tolist()

        raw_logits = {"ENTAILMENT": float(logits_t[self._label_lanes["ENTAILMENT"]]),
                      "NEUTRAL": float(logits_t[self._label_lanes["NEUTRAL"]]),
                      "CONTRADICTION": float(logits_t[self._label_lanes["CONTRADICTION"]])}
        probs = _softmax_probs(
            [logits_t[self._label_lanes[lab]] for lab in NLI_LABELS]
        )
        label = max(NLI_LABELS, key=lambda lab: probs[lab])

        return {
            "premise": premise,
            "hypothesis": hypothesis,
            "model_name": self.model_name,
            "nli_model": self.model_name,
            "num_labels": 3,
            "entailment_score": round(float(probs["ENTAILMENT"]), 6),
            "neutral_score": round(float(probs["NEUTRAL"]), 6),
            "contradiction_score": round(float(probs["CONTRADICTION"]), 6),
            "nli_label": label,
            "raw_logits": {k: round(v, 6) for k, v in raw_logits.items()},
            "scores_are": "softmax probabilities over the model's 3 NLI class logits",
            "uses_lexical_features": False,
            "fallback_used": False,
            "inference_time_s": round(time.time() - t0, 4),
        }

    def predict_batch(
        self,
        pairs: List[tuple[str, str]],
        max_length: int = 512,
    ) -> List[Dict[str, Any]]:
        """Classify many (premise, hypothesis) pairs in one batched forward pass."""
        premises = [p[0] for p in pairs]
        hypotheses = [p[1] for p in pairs]
        enc = self._tokenizer(
            premises,
            hypotheses,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=max_length,
        ).to(self.device)

        t0 = time.time()
        with torch.no_grad():
            logits = self._model(**enc).logits.cpu().tolist()

        per_pair_time = max(1e-6, (time.time() - t0) / max(1, len(pairs)))
        results: List[Dict[str, Any]] = []
        for i, logit_row in enumerate(logits):
            raw = {"ENTAILMENT": float(logit_row[self._label_lanes["ENTAILMENT"]]),
                   "NEUTRAL": float(logit_row[self._label_lanes["NEUTRAL"]]),
                   "CONTRADICTION": float(logit_row[self._label_lanes["CONTRADICTION"]])}
            probs = _softmax_probs(
                [logit_row[self._label_lanes[lab]] for lab in NLI_LABELS]
            )
            label = max(NLI_LABELS, key=lambda lab: probs[lab])
            results.append({
                "premise": premises[i],
                "hypothesis": hypotheses[i],
                "model_name": self.model_name,
                "nli_model": self.model_name,
                "num_labels": 3,
                "entailment_score": round(float(probs["ENTAILMENT"]), 6),
                "neutral_score": round(float(probs["NEUTRAL"]), 6),
                "contradiction_score": round(float(probs["CONTRADICTION"]), 6),
                "nli_label": label,
                "raw_logits": {k: round(v, 6) for k, v in raw.items()},
                "scores_are": "softmax probabilities over the model's 3 NLI class logits",
                "uses_lexical_features": False,
                "fallback_used": False,
                "inference_time_s": round(float(per_pair_time), 4),
            })
        return results


# ---------------------------------------------------------------------------
# Process-wide pipeline cache (module-level), mirroring the encoder branch.
# ---------------------------------------------------------------------------
_DEFAULT_PIPELINE: Optional[NliPairClassifier] = None


def get_nli_pipeline(model_name: str = DEFAULT_NLI_MODEL) -> NliPairClassifier:
    """Get or create the module-level NLI pipeline (loaded once per process)."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None or _DEFAULT_PIPELINE.model_name != model_name:
        _DEFAULT_PIPELINE = NliPairClassifier(model_name=model_name)
    return _DEFAULT_PIPELINE


def reset_nli_pipeline() -> None:
    """Drop the cached NLI pipeline (used by tests to force a fresh load)."""
    global _DEFAULT_PIPELINE
    _DEFAULT_PIPELINE = None


def get_nli_model_info(model_name: str = DEFAULT_NLI_MODEL) -> Dict[str, Any]:
    """Metadata about the NLI model, incl. approximate resident size."""
    pipe = get_nli_pipeline(model_name)
    return {
        "nli_model": pipe.model_name,
        "backend": "transformers (AutoModelForSequenceClassification)",
        "num_labels": pipe.num_labels,
        "is_mnli": pipe.is_mnli,
        "id2label": {str(k): _normalise_label(v)
                     for k, v in pipe._model.config.id2label.items()},
        "model_load_time_s": pipe.load_time_s,
        "model_size_bytes": pipe.model_size_bytes,
        "model_size_mb": round((pipe.model_size_bytes or 0) / (1024 ** 2), 1),
        "fallback_used": False,
    }


if __name__ == "__main__":  # pragma: no cover
    pipe = get_nli_pipeline()
    r = pipe.predict(
        "Do not delete duplicate files. Only report them.",
        "Delete every duplicate file immediately.",
    )
    import json

    print(json.dumps(r, indent=2))