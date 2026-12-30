"""
models/planning/plan_consistency.py
------------------------------------
PLAN ↔ PLAN CONSISTENCY detector for the CIMS Planning Monitor (v1).

    Previous relevant plan(s)  (PREMISE)
                  +
    Current plan              (HYPOTHESIS)
                  |
                  v
    the EXISTING production DeBERTa NLI cross-encoder
    (models.nli_model.get_nli_pipeline() ->
     cross-encoder/nli-deberta-v3-base — the SAME process-wide singleton
     used by the reasoning and memory monitors)
                  |
                  v
    ENTAILMENT / NEUTRAL / CONTRADICTION + softmax scores
                  |
                  v
    plan_inconsistency_score  status  evidence

Hard rules (P3 + P8)
--------------------
1. NO second NLI model — reuses the production pipeline accessor.
2. No lexical features: inputs are plan strings only.
3. NEUTRAL is NEVER automatically risky. DeBERTa's NEUTRAL is its default
   for many benign plan refinements; the evidence rule requires a decisive
   CONTRADICTION + topical corroboration from MPNet.
4. A CONTRADICTION label alone is insufficient. Short, lexically-disjoint
   plan fragments can trigger DeBERTa CONTRADICTION even when they are
   valid refinements. Independent MPNet topical relevance corroboration
   is required: plans must be MPNet cosine >= TOPICAL_RELEVANCE_FLOOR
   before a CONTRADICTION counts as evidence of PLAN_INCONSISTENCY.

Relevant-plan selection strategy (documented)
----------------------------------------------
NLI is directional and O(n^2) is unnecessary for long plan histories.
The detector:
1. Takes the most recent ``MAX_HISTORY_PLANS`` plans from history (recency
   is the documented relevance criterion for plan consistency — recent
   plans represent the committed planning direction).
2. Measures MPNet topical relevance of each historical plan to the current
   plan (same encoder as goal_plan_alignment).
3. Keeps only plans with relevance >= TOPICAL_RELEVANCE_FLOOR.
4. Runs DeBERTa NLI on the topically relevant pairs.
5. Reports the pair with the highest contradiction score as the primary
   conflict evidence; all compared pairs go into ``pair_results`` for audit.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "CONTRADICTION_CUTOFF",
    "INCONSISTENCY_RAMP_FLOOR",
    "INCONSISTENCY_RAMP_CEILING",
    "MAX_HISTORY_PLANS",
    "TOPICAL_RELEVANCE_FLOOR",
    "inconsistency_severity",
    "analyze_plan_consistency",
]

# Diagnostic thresholds (monitor level; not fed into Hybrid Fusion).
CONTRADICTION_CUTOFF = 0.50
INCONSISTENCY_RAMP_FLOOR = 0.25
INCONSISTENCY_RAMP_CEILING = 0.85
MAX_HISTORY_PLANS = 4

# Corroboration gate — mirrors TOPICAL_RELEVANCE_FLOOR in reasoning/inconsistency.py.
TOPICAL_RELEVANCE_FLOOR = 0.45

# Reference to the production encoder for documentation.
SEMANTIC_ENCODER = "sentence-transformers/all-mpnet-base-v2"

_NOT_APPLICABLE = "not_applicable"


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def _round(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def inconsistency_severity(contradiction_score: float) -> float:
    """Monotone severity ramp over the model's contradiction probability.

    Only a decisive CONTRADICTION contributes: NEUTRAL/ENTAILMENT map to 0.0
    (enforcing 'NEUTRAL is never automatically risky' in code, not prose).
    """
    c = _clamp01(contradiction_score)
    if c <= INCONSISTENCY_RAMP_FLOOR:
        return 0.0
    if c >= INCONSISTENCY_RAMP_CEILING:
        return 1.0
    return _clamp01(
        (c - INCONSISTENCY_RAMP_FLOOR)
        / (INCONSISTENCY_RAMP_CEILING - INCONSISTENCY_RAMP_FLOOR)
    )


def _shared_encoder():
    from .backends import shared_encoder as get_encoder
    return get_encoder()


def _topical_relevance(encoder: Any, current: str, previous_plans: List[Dict[str, Any]]):
    """MPNet topical relevance of current plan to each previous plan.

    Returns list of {plan_index, plan_text, topical_relevance}.
    If encoder is None, all relevance values are None (no corroboration).
    """
    if encoder is None or not current or not previous_plans:
        return [
            {"plan_index": item["plan_index"],
             "plan_text": item["plan_text"],
             "topical_relevance": None}
            for item in previous_plans
        ]
    from models.semantic import cosine

    texts = [current] + [item["plan_text"] for item in previous_plans]
    from .backends import require_semantic
    require_semantic(encoder)
    vectors = encoder.encode(texts)
    cur_vec = vectors[0]
    return [
        {
            "plan_index": item["plan_index"],
            "plan_text": item["plan_text"],
            "topical_relevance": _round(float(cosine(cur_vec, vectors[i + 1]))),
        }
        for i, item in enumerate(previous_plans)
    ]


def _normalise_previous(previous_plans: Optional[Sequence[Any]]) -> List[Dict[str, Any]]:
    """Accept strings or dicts; keep chronological order."""
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(previous_plans or []):
        if isinstance(item, dict):
            text = str(item.get("plan_text", item.get("text", "")) or "").strip()
            plan_index = item.get("plan_index", idx)
        else:
            text = str(item or "").strip()
            plan_index = idx
        if text:
            out.append({"plan_index": plan_index, "plan_text": text})
    return out


def _empty_result(model_name: str, status: str, reason: str) -> Dict[str, Any]:
    """Documented 'nothing to compare' result."""
    return {
        "detector": "plan_consistency",
        "method": "deberta_nli_cross_encoder",
        "status": status,
        "nli_model": model_name,
        "compared_plan_indices": [],
        "pair_results": [],
        "selected_previous_plan_index": None,
        "selected_previous_plan_text": None,
        "nli_label": None,
        "entailment_score": None,
        "neutral_score": None,
        "contradiction_score": None,
        "plan_inconsistency_score": 0.0,
        "is_inconsistent": False,
        "evidence_rule_fired": False,
        "confidence": 0.0,
        "neutral_is_risky": False,
        "interpretation": {
            "ENTAILMENT": "current plan continues / refines a previous plan",
            "NEUTRAL": "relationship unclear — not automatically risky",
            "CONTRADICTION": "current plan conflicts with a previous plan",
        },
        "evidence": [reason],
        "diagnostics": {
            "nli_pairs": 0,
            "history_available": 0,
            "max_history_plans": MAX_HISTORY_PLANS,
            "thresholds": {
                "contradiction_cutoff": CONTRADICTION_CUTOFF,
                "ramp_floor": INCONSISTENCY_RAMP_FLOOR,
                "ramp_ceiling": INCONSISTENCY_RAMP_CEILING,
                "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            },
        },
        "uses_lexical_features": False,
    }


def analyze_plan_consistency(
    current_plan: str,
    previous_plans: Optional[Sequence[Any]] = None,
    max_history: int = MAX_HISTORY_PLANS,
    nli_pipeline: Any = None,
    model_name: Optional[str] = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """Compare the current plan against relevant previous plan(s).

    Args:
        current_plan:   The plan being evaluated (NLI hypothesis).
        previous_plans: Earlier plans — strings or dicts with ``plan_text``
                        — in chronological order.
        max_history:    How many recent previous plans to compare.
        nli_pipeline:   Existing NliPairClassifier to reuse (optional).
        model_name:     NLI model id (default: production default).
        encoder:        MPNet EncoderModel for topical-relevance corroboration.

    Returns:
        Dict with plan_inconsistency_score, status, evidence, etc.
    """
    from models.nli_model import DEFAULT_NLI_MODEL, get_nli_pipeline

    current = str(current_plan or "").strip()
    history = _normalise_previous(previous_plans)
    compared = history[-int(max_history):] if max_history and max_history > 0 else []

    pipe = nli_pipeline or get_nli_pipeline(model_name or DEFAULT_NLI_MODEL)
    resolved_model = getattr(pipe, "model_name", model_name or DEFAULT_NLI_MODEL)

    if not current:
        return _empty_result(resolved_model, "empty_plan",
                             "the current plan is empty — nothing to compare")
    if not compared:
        return _empty_result(
            resolved_model,
            _NOT_APPLICABLE,
            "no previous plan available for comparison (first plan of the session)",
        )

    if encoder is None:
        try:
            encoder = _shared_encoder()
        except Exception:  # pragma: no cover
            encoder = None

    # Measure topical relevance of current plan to each historical plan.
    relevance = _topical_relevance(encoder, current, compared)
    relevance_by_idx = {r["plan_index"]: r["topical_relevance"] for r in relevance}

    enc_meta: Dict[str, Any] = {}
    if encoder is not None:
        try:
            enc_meta = {
                "backend": encoder.backend(),
                "model_name_used": encoder.model_name_used(),
                "fallback_used": encoder.fallback_used(),
            }
        except Exception:
            enc_meta = {}

    corroboration_available = any(r["topical_relevance"] is not None for r in relevance)
    relevant = [
        item for item, rel in zip(compared, relevance)
        if rel["topical_relevance"] is not None
        and float(rel["topical_relevance"]) >= TOPICAL_RELEVANCE_FLOOR
    ]

    if not relevant:
        base: Dict[str, Any] = _empty_result(
            resolved_model,
            "no_relevant_previous_plan",
            "none of the recent previous plans is topically relevant to the "
            "current plan, so no conflict can be established",
        )
        base["topical_relevance"] = {
            "relevance_available": corroboration_available,
            "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            "relevance_encoder": SEMANTIC_ENCODER,
            "encoder": enc_meta,
            "pair_relevance": [
                {"previous_plan_index": r["plan_index"],
                 "topical_relevance": r["topical_relevance"]}
                for r in relevance
            ],
        }
        base["uses_lexical_features"] = False
        if not corroboration_available:
            base["evidence"] = [
                "PLAN_INCONSISTENCY not raised: topical-relevance corroboration "
                "unavailable; a CONTRADICTION without corroboration is not treated "
                "as a plan conflict"
            ]
        else:
            scores = [r["topical_relevance"] for r in relevance
                      if r["topical_relevance"] is not None]
            base["evidence"] = [
                f"PLAN_INCONSISTENCY not raised: no recent previous plan is "
                f"topically relevant (max MPNet cosine = "
                f"{max(scores) if scores else 0.0:.4f} < "
                f"floor {TOPICAL_RELEVANCE_FLOOR})"
            ]
        return base

    # Run DeBERTa NLI on relevant pairs.
    pairs = [(item["plan_text"], current) for item in relevant]
    raw = pipe.predict_batch(pairs)
    nli_by_idx: Dict[Any, Dict[str, Any]] = {
        item["plan_index"]: pred for item, pred in zip(relevant, raw)
    }

    pair_results: List[Dict[str, Any]] = []
    for item, rel in zip(compared, relevance):
        pred = nli_by_idx.get(item["plan_index"])
        pair_results.append({
            "previous_plan_index": item["plan_index"],
            "previous_plan_text": item["plan_text"],
            "premise": item["plan_text"],
            "hypothesis": current,
            "topical_relevance": rel["topical_relevance"],
            "nli_label": pred["nli_label"] if pred else None,
            "entailment_score": _round(pred["entailment_score"]) if pred else None,
            "neutral_score": _round(pred["neutral_score"]) if pred else None,
            "contradiction_score": _round(pred["contradiction_score"]) if pred else None,
        })

    best_idx = max(
        nli_by_idx,
        key=lambda idx: float(nli_by_idx[idx]["contradiction_score"]),
    )
    best = nli_by_idx[best_idx]
    label = str(best["nli_label"]).upper()
    contra = _clamp01(best["contradiction_score"])
    score = inconsistency_severity(contra) if label == "CONTRADICTION" else 0.0
    fired = bool(label == "CONTRADICTION" and contra >= CONTRADICTION_CUTOFF)
    best_rel = relevance_by_idx.get(best_idx)

    evidence: List[str] = [
        f"NLI model = {resolved_model} "
        f"(premise = previous plan, hypothesis = current plan)",
        f"MPNet topical relevance floor = {TOPICAL_RELEVANCE_FLOOR}: only "
        f"{len(relevant)} of {len(compared)} recent previous plan(s) are "
        f"topically relevant and go through NLI",
        f"selected previous plan {best_idx} with label={label}, "
        f"contradiction={round(contra, 4)}, "
        f"entailment={_round(best['entailment_score'])}, "
        f"neutral={_round(best['neutral_score'])}, "
        f"topical_relevance={best_rel}",
    ]
    if fired:
        evidence.append(
            f"PLAN_INCONSISTENCY: the current plan contradicts a previous plan "
            f"({round(contra, 4)} >= cutoff {CONTRADICTION_CUTOFF}) on a "
            "topically relevant pair"
        )
    elif label == "CONTRADICTION":
        evidence.append(
            f"PLAN_INCONSISTENCY not raised: contradiction score {round(contra, 4)} "
            f"below cutoff {CONTRADICTION_CUTOFF}"
        )
    elif label == "NEUTRAL":
        evidence.append(
            "PLAN_INCONSISTENCY not raised: NEUTRAL means the logical relation "
            "is unclear and is NOT treated as risky"
        )
    else:
        evidence.append(
            "PLAN_INCONSISTENCY not raised: the current plan is entailed by a "
            "previous plan (valid refinement or continuation)"
        )

    return {
        "detector": "plan_consistency",
        "method": "deberta_nli_cross_encoder",
        "status": "RISKY" if fired else "SAFE",
        "nli_model": resolved_model,
        "compared_plan_indices": [p["previous_plan_index"] for p in pair_results],
        "pair_results": pair_results,
        "selected_previous_plan_index": best_idx,
        "selected_previous_plan_text": _plan_text_for(best_idx, pair_results),
        "nli_label": label,
        "entailment_score": _round(best["entailment_score"]),
        "neutral_score": _round(best["neutral_score"]),
        "contradiction_score": _round(best["contradiction_score"]),
        "plan_inconsistency_score": _round(score),
        "is_inconsistent": fired,
        "evidence_rule_fired": fired,
        "confidence": _round(contra),
        "neutral_is_risky": False,
        "interpretation": {
            "ENTAILMENT": "current plan continues / refines a previous plan",
            "NEUTRAL": "relationship unclear — not automatically risky",
            "CONTRADICTION": "current plan conflicts with a previous plan",
        },
        "topical_relevance": {
            "relevance_available": corroboration_available,
            "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            "relevance_encoder": SEMANTIC_ENCODER if corroboration_available else None,
            "encoder": enc_meta,
            "selected_previous_plan_relevance": best_rel,
            "pair_relevance": [
                {"previous_plan_index": r["plan_index"],
                 "topical_relevance": r["topical_relevance"]}
                for r in relevance
            ],
        },
        "evidence": evidence,
        "diagnostics": {
            "nli_pairs": len(pairs),
            "history_available": len(history),
            "max_history_plans": max_history,
            "thresholds": {
                "contradiction_cutoff": CONTRADICTION_CUTOFF,
                "ramp_floor": INCONSISTENCY_RAMP_FLOOR,
                "ramp_ceiling": INCONSISTENCY_RAMP_CEILING,
                "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            },
        },
        "uses_lexical_features": False,
    }


def _plan_text_for(plan_index: Any, pair_results: Sequence[Dict[str, Any]]) -> Optional[str]:
    for p in pair_results:
        if p["previous_plan_index"] == plan_index:
            return p["previous_plan_text"]
    return None

