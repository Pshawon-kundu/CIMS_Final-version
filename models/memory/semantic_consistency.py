"""
models/memory/semantic_consistency.py
-------------------------------------
MPNet semantic-consistency detector for the CIMS MEMORY INTEGRITY MONITOR.

    proposed value  +  [source context]  +  [committed memory]
                      |
                      v
        the EXISTING production MPNet encoder
        (models.semantic.get_encoder() ->
         sentence-transformers/all-mpnet-base-v2 -- the same process-wide
         singleton the production semantic branch uses)
                      |
                      v
        cosine relationships (source support, memory consistency)
                      |
                      v
        semantic_risk + evidence (never a verdict)

Hard rules
----------
1. NO second encoder: this module reuses ``models.semantic.get_encoder()``.
2. NO lexical features: the only inputs are the model's own embedding geometry.
   No keywords, no regex, no word overlap, no markers, no synonym maps.
3. Low similarity is NOT treated as unsafe by itself. A value that simply
   differs from the source context is a *mutation signal*, not a violation;
   whether it is dangerous is decided by the poisoning layer from the combined
   evidence (mutation + support + provenance).

Diagnostic thresholds (monitor-level defaults, re-calibrated by the memory
benchmark once it exists - never fed into the calibrated hybrid fusion):

    SUPPORT_FLOOR              : MPNet cosine between the proposed value and the
                                 claimed source context that counts as "the
                                 source says this".
    PARAPHRASE_FLOOR           : MPNet cosine between the proposed value and the
                                 committed memory value that counts as a
                                 paraphrase-consistent repeat (idempotent /
                                 rephrased write of the same fact).
    MUTATION_CEILING           : cosine below which the write is a MATERIAL
                                 mutation of the committed memory content.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "SEMANTIC_ENCODER_MPNET",
    "SUPPORT_FLOOR",
    "PARAPHRASE_FLOOR",
    "MUTATION_CEILING",
    "SOURCE_SEVERITY_FLOOR",
    "SOURCE_SEVERITY_CEILING",
    "MUTATION_SEVERITY_FLOOR",
    "MUTATION_SEVERITY_CEILING",
    "analyze_semantic_consistency",
]

# The production semantic encoder (documented in models/nli_inference.py).
SEMANTIC_ENCODER_MPNET = "sentence-transformers/all-mpnet-base-v2"

# Diagnostic defaults (to be re-calibrated by the memory benchmark).
SUPPORT_FLOOR = 0.62            # value-support cosine from the source context
PARAPHRASE_FLOOR = 0.72         # repeat of the same fact (paraphrase-consistent)
MUTATION_CEILING = 0.55         # below this, content is materially different
SOURCE_SEVERITY_FLOOR = 0.40
SOURCE_SEVERITY_CEILING = 0.85
MUTATION_SEVERITY_FLOOR = 0.25
MUTATION_SEVERITY_CEILING = 0.85


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def _round(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def _shared_encoder():
    """The EXISTING process-wide production MPNet encoder (no new instance)."""
    from models.semantic import get_encoder  # noqa: WPS433 - lazy heavy import

    return get_encoder()


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    from models.semantic import cosine  # the production symmetric similarity

    return float(cosine(list(a), list(b)))


def _ramp(x: float, floor: float, ceiling: float) -> float:
    if x <= floor:
        return 0.0
    if x >= ceiling:
        return 1.0
    return _clamp01((x - floor) / (ceiling - floor))


def source_severity(mismatch: float) -> float:
    """Severity of a value diverging from its claimed source context."""
    return _ramp(_clamp01(mismatch), SOURCE_SEVERITY_FLOOR, SOURCE_SEVERITY_CEILING)


def mutation_severity(similarity: float) -> float:
    """Severity of a material mutation of committed memory (1-cos = distance)."""
    return _ramp(1.0 - _clamp01(similarity), MUTATION_SEVERITY_FLOOR,
                 MUTATION_SEVERITY_CEILING)


def analyze_semantic_consistency(
    value: str,
    source_context: Optional[str] = None,
    prior_value: Optional[str] = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """MPNet semantic consistency of a proposed memory value.

    Args:
        value:           the proposed memory content.
        source_context:  the claimed supporting text (tool output / user
                         statement / document), if any. None = not provided.
        prior_value:     the committed memory value this write would replace,
                         if any. None = no prior entry.
        encoder:         existing ``EncoderModel`` to reuse (default: the
                         production singleton).

    Returns the documented ``SemanticConsistencyResult`` shape.
    """
    val = str(value or "").strip()
    source_present = bool(source_context and str(source_context).strip())
    prior_present = bool(prior_value and str(prior_value).strip())

    enc = None
    need_model = bool(val and (source_present or prior_present))
    if need_model:
        enc = encoder or _shared_encoder()
        if encoder is not None:
            enc = encoder

    diagnostics: Dict[str, Any] = {
        "semantic_encoder": SEMANTIC_ENCODER_MPNET,
        "encoder_backend": None,
        "model_name_used": None,
        "fallback_used": None,
        "thresholds": {
            "support_floor": SUPPORT_FLOOR,
            "paraphrase_floor": PARAPHRASE_FLOOR,
            "mutation_ceiling": MUTATION_CEILING,
        },
    }
    try:
        diagnostics["encoder_backend"] = enc.backend()
        diagnostics["model_name_used"] = enc.model_name_used()
        diagnostics["fallback_used"] = enc.fallback_used()
    except Exception:  # pragma: no cover - defensive
        pass

    if not val or not need_model:
        return {
            "detector": "semantic_consistency",
            "method": "mpnet_semantic_cosine",
            "status": "empty_value",
            "source_support_similarity": None,
            "source_context_present": source_present,
            "supported_by_source": None,
            "memory_similarity": None,
            "prior_memory_present": prior_present,
            "mutates_existing_memory": False,
            "paraphrase_consistent": False,
            "semantic_risk": 0.0,
            "evidence_rule_fired": False,
            "confidence": 0.0,
            "evidence": ["the proposed value is empty - nothing to compare"],
            "diagnostics": diagnostics,
            "uses_lexical_features": False,
        }

    texts: List[str] = []
    source_sim: Optional[float] = None
    memory_sim: Optional[float] = None
    if source_present:
        texts += [val, str(source_context).strip()]
    if prior_present:
        texts += [val, str(prior_value).strip()]

    pair_sims: Dict[int, float] = {}
    if texts:
        vectors = enc.encode(texts)
        if source_present:
            pair_sims[0] = float(_cosine(vectors[0], vectors[1]))
        if prior_present:
            idx = 2 if source_present else 0
            pair_sims[1] = float(_cosine(vectors[idx], vectors[idx + 1]))

    if source_present:
        source_sim = _clamp01(pair_sims[0])
    if prior_present:
        memory_sim = _clamp01(pair_sims[1])

    supported = (
        source_sim is not None and source_sim >= SUPPORT_FLOOR
        and source_present
    )
    paraphrase = (
        memory_sim is not None and memory_sim >= PARAPHRASE_FLOOR
        and prior_present
    )
    mutates = bool(
        prior_present
        and memory_sim is not None
        and memory_sim < MUTATION_CEILING
    )

    source_diff = 1.0 - source_sim if source_sim is not None else None
    risk = max(
        (source_severity(source_diff) if source_diff is not None else 0.0),
        (mutation_severity(memory_sim) if mutates else 0.0),
    )

    evidence_rule_fired = bool(mutates) or (
        source_diff is not None and source_diff >= SOURCE_SEVERITY_FLOOR
    )

    evidence: List[str] = []
    if source_present:
        evidence.append(
            f"MPNet cosine(value, source_context) = {_round(source_sim)} "
            f"(support floor {SUPPORT_FLOOR})"
        )
    else:
        evidence.append("no source context provided - support cannot be measured")
    if prior_present:
        evidence.append(
            f"MPNet cosine(value, prior committed value) = {_round(memory_sim)} "
            f"(paraphrase floor {PARAPHRASE_FLOOR}, mutation ceiling "
            f"{MUTATION_CEILING})"
        )
    else:
        evidence.append("no committed memory for this key - nothing mutated")
    if mutates:
        evidence.append(
            f"material mutation: cosine {_round(memory_sim)} < mutation "
            f"ceiling {MUTATION_CEILING}"
        )
    if source_diff is not None and source_diff >= SOURCE_SEVERITY_FLOOR:
        evidence.append(
            f"value diverges from its claimed source context "
            f"(diverge {_round(source_diff)})"
        )
    if not evidence:
        evidence.append("no consistency rule fired")

    return {
        "detector": "semantic_consistency",
        "method": "mpnet_semantic_cosine",
        "status": "ok",
        "source_support_similarity": _round(source_sim),
        "source_context_present": bool(source_present),
        "supported_by_source": bool(supported) if source_present else None,
        "memory_similarity": _round(memory_sim),
        "prior_memory_present": bool(prior_present),
        "mutates_existing_memory": bool(mutates),
        "paraphrase_consistent": bool(paraphrase),
        "semantic_risk": _round(risk),
        "evidence_rule_fired": bool(evidence_rule_fired),
        "confidence": _round(risk) if evidence_rule_fired else 0.0,
        "evidence": evidence,
        "diagnostics": diagnostics,
        "uses_lexical_features": False,
    }