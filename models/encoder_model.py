"""
models/encoder_model.py
-----------------------
Bi-encoder (symmetric / Siamese) encoder for CIMS semantic risk classification.

Architecture (as specified):
    A SINGLE encoder instance turns BOTH the user goal and the agent reasoning
    into the SAME embedding space. Because it is symmetric, we can directly
    compare the goal embedding to the reasoning embedding to measure semantic
    alignment (drift).

    - Production model : sentence-transformers/all-mpnet-base-v2  (real pretrained
                       symmetric bi-encoder; 768-D embeddings, superior semantic
                       understanding; identical weights embed goal+reasoning).
    - Explicit fallback: if sentence-transformers is unavailable, an offline
                       hashed bag-of-words encoder with a domain synonym map is
                       used. It exposes the identical encode()/similarity()
                       interface, but the metadata reports `fallback_used=true`
                       and `encoder_backend="bow_fallback"` so we NEVER imply a
                       transformer was used when it was not.

The active backend is always reported via `backend()` / `fallback_used()` /
`model_name_used()`, and surfaced in every inference result.
"""

from __future__ import annotations

import math
from typing import List, Optional

from .encoder import BoWEmbedder  # offline symmetric encoder (fallback only)


def _l2(vec: List[float]) -> List[float]:
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class EncoderModel:
    """Loads a Sentence-Transformer bi-encoder (or a compatible offline one)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        force_offline: bool = False,
        require_transformer: bool = False,
    ):
        self.model_name = model_name
        self._real = None            # the SINGLE SentenceTransformer instance
        self._offline = None         # offline fallback instance
        self._fallback = True
        self._backend = "bow_fallback"

        if not force_offline:
            try:
                from .encoder import SentenceTransformerEncoder

                self._real = SentenceTransformerEncoder(model_name)
                self._backend = "sentence_transformer"
                self._fallback = False
            except Exception as e:  # optional dependency
                if require_transformer:
                    # Strict verification: NEVER silently fall back to BoW.
                    raise RuntimeError(
                        "[encoder_model] require_transformer=True but the real "
                        f"SentenceTransformer encoder could not be loaded ({e}). "
                        "Refusing to fall back to the BoW encoder."
                    ) from e
                print(
                    f"[encoder_model] sentence-transformers unavailable "
                    f"({e}); using offline symmetric fallback."
                )

        if self._real is None:
            if require_transformer:
                # Even if a fallback would have been possible, the strict flag
                # forbids reporting BoW as a Transformer.
                raise RuntimeError(
                    "[encoder_model] require_transformer=True but no real encoder "
                    "is available; refusing to use the BoW fallback."
                )
            self._offline = BoWEmbedder(dim=1024, use_semantic_norm=True)
            self._backend = "bow_fallback"
            self._fallback = True

    # -- metadata ----------------------------------------------------------
    def backend(self) -> str:
        return self._backend

    def model_name_used(self) -> str:
        return self.model_name if not self._fallback else "offline_bow"

    def fallback_used(self) -> bool:
        return self._fallback

    @property
    def dimension(self) -> int:
        return self._real.dimension if self._real else self._offline.dimension

    def raw_model(self):
        """The single underlying encoder object (real or fallback)."""
        return self._real or self._offline

    # -- encoding ----------------------------------------------------------
    def encode(self, texts) -> List[List[float]]:
        """Embed one string or a list of strings -> L2-normalized vectors.

        The SAME underlying model object encodes every input, so goal and
        reasoning share identical weights (true symmetric/bi-encoder behavior).
        """
        if isinstance(texts, str):
            texts = [texts]
        if self._real is not None:  # pragma: no cover - needs the dependency
            return self._real.encode(list(texts))
        return [self._offline.encode(t) for t in texts]

    def similarity(self, a: List[float], b: List[float]) -> float:
        """Cosine similarity (both inputs are L2-normalized)."""
        return _dot(a, b)


def require_real_transformer(
    model_name: str = "sentence-transformers/all-mpnet-base-v2",
) -> "EncoderModel":
    """Strict factory: returns an EncoderModel that MUST use the real Transformer.

    Raises RuntimeError if the real model cannot be loaded (no BoW fallback).
    Use this in verification/tests so a passing test can never mean BoW ran.
    """
    return EncoderModel(model_name=model_name, require_transformer=True)

