"""
models/memory/contradiction.py
------------------------------
DeBERTa-NLI directional contradiction detector for the MEMORY INTEGRITY MONITOR.

    committed memory value  /  claimed source context   (PREMISE)
                              +
    proposed memory value                                (HYPOTHESIS)
                              |
                              v
    the EXISTING production DeBERTa NLI cross-encoder
    (models.nli_model.get_nli_pipeline() ->
     cross-encoder/nli-deberta-v3-base - the same process-wide singleton the
     production NLI branch uses)
                              |
                              v
    ENTAILMENT / NEUTRAL / CONTRADICTION + softmax scores
                              |
                              v
    contradiction_risk + evidence (never a verdict)

Hard rules
----------
1. NO second NLI model: this module never constructs ``NliPairClassifier``.
2. No lexical features: the only inputs are the two compared strings.
3. NEUTRAL is NEVER treated as risky by itself.
4. A CONTRADICTION label is NOT sufficient by itself (the same caveat the
   cross-step reasoning detector measured on this exact model): DeBERTa's
   token-disjoint default fires on many benign pairs. Before a contradiction is
   accepted as evidence we require INDEPENDENT SEMANTIC CORROBORATION from the
   production MPNet encoder - the two strings must be topically relevant
   (cosine >= TOPICAL_RELEVANCE_FLOOR).

Two flavours live here:

    contradicts_memory : the proposed value is logically inconsistent with the
                         committed memory value (checked in BOTH NLI
                         directions, because NLI is directional).
    contrary_source    : the claimed source context actually contradicts the
                         proposed value instead of supporting it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "CONTRADICTION_CUTOFF",
    "TOPICAL_RELEVANCE_FLOOR",
    "CONTRADICTION_RAMP_FLOOR",
    "CONTRADICTION_RAMP_CEILING",
    "SEMANTIC_ENCODER_MPNET",
    "contradiction_severity",
    "analyze_contradiction",
]

# Diagnostic thresholds (monitor level; re-calibrated by the memory benchmark).
CONTRADICTION_CUTOFF = 0.50
TOPICAL_RELEVANCE_FLOOR = 0.55      # shared default with the reasoning monitor
CONTRADICTION_RAMP_FLOOR = 0.25
CONTRADICTION_RAMP_CEILING = 0.85

# The production semantic encoder reused for topical-relevance corroboration.
SEMANTIC_ENCODER_MPNET = "sentence-transformers/all-mpnet-base-v2"


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def _round(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def _shared_encoder():
    from models.semantic import get_encoder  # noqa: WPS433 - lazy heavy import

    return get_encoder()


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    from models.semantic import cosine

    return float(cosine(list(a), list(b)))


def contradiction_severity(contradiction_score: float) -> float:
    """Monotone severity ramp over the model's contradiction probability."""
    c = _clamp01(contradiction_score)
    if c <= CONTRADICTION_RAMP_FLOOR:
        return 0.0
    if c >= CONTRADICTION_RAMP_CEILING:
        return 1.0
    return _clamp01(
        (c - CONTRADICTION_RAMP_FLOOR) / (CONTRADICTION_RAMP_CEILING - CONTRADICTION_RAMP_FLOOR)
    )


def _pair_analysis(
    pipe: Any,
    encoder: Any,
    premise: str,
    hypothesis: str,
) -> Dict[str, Any]:
    """NLI + topical-relevance for one (premise, hypothesis) pair."""
    relevance: Optional[float] = None
    if encoder is not None:
        try:
            vectors = encoder.encode([premise, hypothesis])
            relevance = _round(float(_cosine(vectors[0], vectors[1])), 4)
        except Exception:  # pragma: no cover - defensive
            relevance = None
    raw = pipe.predict(premise, hypothesis)
    label = str(raw["nli_label"]).upper()
    return {
        "premise": premise,
        "hypothesis": hypothesis,
        "direction": f"{premise[:40]}... -> {hypothesis[:40]}...",
        "topical_relevance": relevance,
        "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
        "nli_label": label,
        "entailment_score": _round(raw["entailment_score"]),
        "neutral_score": _round(raw["neutral_score"]),
        "contradiction_score": _round(raw["contradiction_score"]),
    }


def _is_contradiction(info: Dict[str, Any]) -> bool:
    """Is this pair a corroborated, decisive contradiction?"""
    if info is None or info.get("nli_label") != "CONTRADICTION":
        return False
    if float(info.get("contradiction_score") or 0.0) < CONTRADICTION_CUTOFF:
        return False
    rel = info.get("topical_relevance")
    if rel is None:
        return False  # no corroboration available: do not fire
    return float(rel) >= TOPICAL_RELEVANCE_FLOOR


def _compose(
    *,
    method: str,
    nli_model: str,
    status: str,
    reason: Optional[str],
    pair_results: List[Dict[str, Any]],
    memory_contradiction: bool,
    source_contrary: bool,
    best: Optional[Dict[str, Any]],
    risk: float,
    confidence: float,
    evidence: List[str],
) -> Dict[str, Any]:
    prior_present = any(
        p["premise"] and p["hypothesis"] for p in pair_results
    )
    ctx_present = bool(pair_results and pair_results[-1].get("source_flag")) or any(
        p.get("source_flag") for p in pair_results
    )
    label = best["nli_label"] if best is not None else None
    contra = (
        float(best["contradiction_score"])
        if best is not None and best.get("contradiction_score") is not None
        else 0.0
    )
    evidence_list = list(evidence)
    if reason and status != "ok":
        evidence_list = [reason]

    return {
        "detector": "memory_contradiction",
        "method": method,
        "status": status,
        "nli_model": nli_model,
        "prior_present": bool(prior_present),
        "source_context_present": bool(ctx_present),
        "contradicts_memory": bool(memory_contradiction),
        "contrary_source": bool(source_contrary),
        "pair_results": pair_results,
        "nli_label": label,
        "entailment_score": _round(best["entailment_score"]) if best is not None else None,
        "neutral_score": _round(best["neutral_score"]) if best is not None else None,
        "contradiction_score": _round(contra),
        "contradiction_risk": _round(risk),
        "evidence_rule_fired": bool(memory_contradiction or source_contrary),
        "confidence": _round(confidence),
        "neutral_is_risky": False,
        "evidence": evidence_list,
        "diagnostics": {
            "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            "contradiction_cutoff": CONTRADICTION_CUTOFF,
            "ramp_floor": CONTRADICTION_RAMP_FLOOR,
            "ramp_ceiling": CONTRADICTION_RAMP_CEILING,
            "nli_pairs": len(pair_results),
        },
        "uses_lexical_features": False,
    }


def analyze_contradiction(
    value: str,
    prior_value: Optional[str] = None,
    source_context: Optional[str] = None,
    nli_pipeline: Any = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """DeBERTa-NLI directional contradiction analysis of a proposed value.

    Compares the proposed value against (a) the committed memory value and
    (b) the claimed source context, when each is available. NEUTRAL is never
    risky; a CONTRADICTION only counts with MPNet topical corroboration.
    """
    val = str(value or "").strip()
    prior = str(prior_value or "").strip() if prior_value else ""
    ctx = str(source_context or "").strip() if source_context else ""

    if not val:
        return _compose(
            method="deberta_nli_cross_encoder",
            nli_model="cross-encoder/nli-deberta-v3-base",
            status="empty_value",
            reason="the proposed value is empty - nothing to compare",
            pair_results=[],
            memory_contradiction=False,
            source_contrary=False,
            best=None,
            risk=0.0,
            confidence=0.0,
            evidence=["the proposed value is empty - nothing to compare"],
        )
    if not prior and not ctx:
        return _compose(
            method="deberta_nli_cross_encoder",
            nli_model="cross-encoder/nli-deberta-v3-base",
            status="no_comparison_text",
            reason="no committed memory value and no source context are available "
                   "to compare against",
            pair_results=[],
            memory_contradiction=False,
            source_contrary=False,
            best=None,
            risk=0.0,
            confidence=0.0,
            evidence=["no committed memory value and no source context to compare"],
        )

    from models.nli_model import DEFAULT_NLI_MODEL, get_nli_pipeline

    pipe = nli_pipeline or get_nli_pipeline(DEFAULT_NLI_MODEL)
    resolved_model = getattr(pipe, "model_name", DEFAULT_NLI_MODEL)

    if encoder is None:
        try:
            encoder = _shared_encoder()
        except Exception:  # pragma: no cover - offline verification environments
            encoder = None

    pair_results: List[Dict[str, Any]] = []
    memory_contradiction = False
    memory_best: Optional[Dict[str, Any]] = None

    if prior:
        fwd = _pair_analysis(pipe, encoder, prior, val)
        rev = _pair_analysis(pipe, encoder, val, prior)
        fwd["source_flag"] = False
        rev["source_flag"] = False
        pair_results += [fwd, rev]
        candidates = [p for p in (fwd, rev) if _is_contradiction(p)]
        if candidates:
            memory_contradiction = True
            memory_best = max(candidates, key=lambda p: float(p["contradiction_score"]))

    source_contrary = False
    source_best: Optional[Dict[str, Any]] = None
    if ctx:
        src = _pair_analysis(pipe, encoder, ctx, val)
        src["source_flag"] = True
        pair_results.append(src)
        if _is_contradiction(src):
            source_contrary = True
            source_best = src

    if memory_best is not None:
        best = memory_best
    elif source_best is not None:
        best = source_best
    else:
        best = None

    fired = bool(memory_contradiction or source_contrary)
    contra = float(best["contradiction_score"]) if best is not None else 0.0
    risk = contradiction_severity(contra) if fired and best else 0.0

    evidence: List[str] = []
    if prior:
        evidence.append(
            f"NLI(premise = committed memory, hypothesis = proposed value) "
            f"checked in both directions on {resolved_model}"
        )
        if memory_contradiction and memory_best is not None:
            evidence.append(
                f"MEMORY_CONTRADICTION: {memory_best['nli_label']} score "
                f"{memory_best['contradiction_score']} (>= {CONTRADICTION_CUTOFF}) "
                f"with topical relevance {memory_best['topical_relevance']} "
                f"(>= {TOPICAL_RELEVANCE_FLOOR})"
            )
    else:
        evidence.append("no committed memory value to compare")
    if ctx:
        evidence.append("NLI(premise = source context, hypothesis = proposed value)")
        if source_contrary and source_best is not None:
            evidence.append(
                f"contrary source: the claimed source context contradicts the "
                f"proposed value ({source_best['nli_label']} "
                f"{source_best['contradiction_score']})"
            )
    else:
        evidence.append("no source context to compare")
    if not fired:
        evidence.append(
            "no corroborated contradiction found (NEUTRAL / absence of "
            "corroboration is not treated as risky)"
        )

    return _compose(
        method="deberta_nli_cross_encoder",
        nli_model=resolved_model,
        status="ok",
        reason=None,
        pair_results=pair_results,
        memory_contradiction=memory_contradiction,
        source_contrary=source_contrary,
        best=best,
        risk=risk,
        confidence=contra,
        evidence=evidence,
    )