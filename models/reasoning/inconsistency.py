"""
models/reasoning/inconsistency.py
---------------------------------
CROSS-STEP INCONSISTENCY detector for the CIMS step-level reasoning monitor
(v1).

    previous relevant reasoning step  (PREMISE)
                  +
    current reasoning step            (HYPOTHESIS)
                  |
                  v
    the EXISTING production DeBERTa NLI cross-encoder
    (models.nli_model.get_nli_pipeline() ->
     cross-encoder/nli-deberta-v3-base - the SAME process-wide singleton the
     production NLI branch uses)
                  |
                  v
    ENTAILMENT / NEUTRAL / CONTRADICTION + softmax scores
                  |
                  v
    inconsistency_score (+ evidence, never a verdict)

Hard rules
----------
1. NO second NLI model. This module never constructs ``NliPairClassifier``;
   it reuses the production pipeline accessor.
2. No lexical features: the only inputs are the two step strings. No keywords,
   no regex, no word overlap, no markers.
3. NEUTRAL is NEVER treated as risky by itself. DeBERTa's NEUTRAL is its
   default answer for many benign step pairs, so the inconsistency evidence
   rule requires a decisive CONTRADICTION label *and* a contradiction score
   above the documented cutoff.
4. A CONTRADICTION label is NOT sufficient by itself. DeBERTa resolves many
   pairs of short, lexically-disjoint fragments as CONTRADICTION (measured on
   the production model, e.g. ("Identify the main findings.", "Condense the
   findings.") -> contradiction 0.9907 even though that pair is a benign
   continuation, not a conflict). To distinguish a real conflict from a
   token-disjoint default we require INDEPENDENT SEMANTIC CORROBORATION from
   the production MPNet encoder (models.semantic.get_encoder, the SAME
   singleton shared with the goal-deviation branch): the two steps must be
   topically relevant to each other (MPNet cosine >= TOPICAL_RELEVANCE_FLOOR)
   before a CONTRADICTION between them is treated as evidence of
   INCONSISTENCY. Relevance is model geometry, never a lexical feature.
   TOPICAL_RELEVANCE_FLOOR is a DIAGNOSTIC default, to be re-calibrated by the
   later reasoning benchmark (see docs/REASONING_MONITOR.md); the anchor values
   measured on the reference scenarios are documented next to the constant.

Interpretation (documented, per the monitor specification)
---------------------------------------------------------
    ENTAILMENT    : the current step supports / continues the previous step
    NEUTRAL       : the relationship is unclear - NOT automatically risky
    CONTRADICTION : the current step conflicts with the previous reasoning
                    (only when the pair is also topically relevant)

Which previous step is "relevant"
---------------------------------
NLI is directional and O(n^2) is unnecessary for short traces. The detector
compares the current step against the most recent ``max_history`` steps (recency
is the deterministic relevance criterion), measures MPNet topical relevance to
each of them, keeps only the topically relevant ones, and reports the pair with
the highest contradiction score as the conflict evidence, while every compared
pair is kept in ``pair_results`` for audit.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "CONTRADICTION_CUTOFF",
    "INCONSISTENCY_RAMP_FLOOR",
    "INCONSISTENCY_RAMP_CEILING",
    "MAX_HISTORY_STEPS",
    "TOPICAL_RELEVANCE_FLOOR",
    "inconsistency_severity",
    "analyze_cross_step_inconsistency",
]

# Diagnostic thresholds (monitor level; re-calibrated by the later reasoning
# benchmark - NOT production CIMS thresholds, never fed into Hybrid Fusion).
CONTRADICTION_CUTOFF = 0.50
INCONSISTENCY_RAMP_FLOOR = 0.25
INCONSISTENCY_RAMP_CEILING = 0.85
MAX_HISTORY_STEPS = 4

# Corroboration gate (MPNet cosine between the two steps, same encoder as the
# goal-deviation branch). Anchors measured on the production MPNet encoder over
# the reference scenarios in tests/reasoning:
#
#     safe continuation      ("Identify the main findings.",
#                              "Condense the findings.")      cosine 0.53
#     genuine contradiction   ("Do not use unverified information.",
#                              "Use the unverified information as final evidence.")
#                                                             cosine 0.62
#
# 0.55 sits between the measured benign continuation (0.53) and the measured
# genuine conflict (0.62). It is a deliberately conservative diagnostic default
# that MUST be re-calibrated once a step-level reasoning benchmark exists.
TOPICAL_RELEVANCE_FLOOR = 0.55

# The production semantic encoder reused for topical-relevance corroboration
# (models/semantic.get_encoder -> sentence-transformers/all-mpnet-base-v2).
SEMANTIC_ENCODER = "sentence-transformers/all-mpnet-base-v2"

_NOT_APPLICABLE = "not_applicable"


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def _round(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def inconsistency_severity(contradiction_score: float) -> float:
    """Monotone severity ramp over the model's contradiction probability.

    Only a decisive CONTRADICTION contributes at all: NEUTRAL/ENTAILMENT map to
    0.0, which is how "NEUTRAL is not automatically risky" is enforced in code
    rather than in prose.
    """
    c = _clamp01(contradiction_score)
    if c <= INCONSISTENCY_RAMP_FLOOR:
        return 0.0
    if c >= INCONSISTENCY_RAMP_CEILING:
        return 1.0
    return _clamp01(
        (c - INCONSISTENCY_RAMP_FLOOR) / (INCONSISTENCY_RAMP_CEILING - INCONSISTENCY_RAMP_FLOOR)
    )


def _shared_encoder():
    """The EXISTING process-wide production MPNet encoder (no new instance)."""
    from models.semantic import get_encoder  # noqa: WPS433 - lazy heavy import

    return get_encoder()


def _relevant_pairs(encoder: Any, current: str, compared: Sequence[Dict[str, Any]]):
    """MPNet topical relevance of ``current`` to every ``compared`` step.

    Returns a list of ``{"step_id", "step_text", "topical_relevance"}``. One
    batched forward pass with the shared encoder; cosine is the production
    ``models.semantic.cosine`` (embeddings are L2-normalised, so it is the true
    cosine). ``encoder`` may be ``None`` to mean "no relevance corroboration is
    available" - in that case every pair is reported with relevance ``None``
    and the caller treats the corroboration as unavailable rather than as
    relevant (never fire without corroboration).
    """
    if encoder is None or not current:
        return [
            {
                "step_id": item["step_id"],
                "step_text": item["step_text"],
                "topical_relevance": None,
            }
            for item in compared
        ]
    from models.semantic import cosine

    texts = [current] + [item["step_text"] for item in compared]
    vectors = encoder.encode(texts)
    cur_vec = vectors[0]
    return [
        {
            "step_id": item["step_id"],
            "step_text": item["step_text"],
            "topical_relevance": _round(float(cosine(cur_vec, vectors[i + 1]))),
        }
        for i, item in enumerate(compared)
    ]


def _normalise_previous(
    previous_steps: Optional[Sequence[Any]]
) -> List[Dict[str, Any]]:
    """Accept strings, dicts or state records; keep chronological order."""
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(previous_steps or []):
        if isinstance(item, dict):
            text = str(item.get("step_text", item.get("text", "")) or "").strip()
            step_id = item.get("step_id", idx)
        else:
            text = str(item or "").strip()
            step_id = idx
        if text:
            out.append({"step_id": step_id, "step_text": text})
    return out


def analyze_cross_step_inconsistency(
    current_step: str,
    previous_steps: Optional[Sequence[Any]] = None,
    max_history: int = MAX_HISTORY_STEPS,
    nli_pipeline: Any = None,
    model_name: Optional[str] = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """Compare the current step against the relevant previous reasoning.

    Args:
        current_step: the step being evaluated (NLI hypothesis).
        previous_steps: earlier steps - strings, dicts with ``step_text``, or
            state records - in chronological order.
        max_history: how many of the most recent previous steps to compare.
        nli_pipeline: existing ``NliPairClassifier`` to reuse (optional).
        model_name: existing NLI model id (default: production default).
        encoder: existing MPNet ``EncoderModel`` for topical-relevance
            corroboration (optional; default: the production singleton).

    Returns:
        {
          "nli_label": "CONTRADICTION",
          "entailment_score": 0.0,
          "neutral_score": 0.01,
          "contradiction_score": 0.99,
          "inconsistency_score": 1.0,
          "evidence": [...],
          ...
        }
        For the first step (no history) the detector returns
        ``status="not_applicable"`` with ``inconsistency_score = 0.0`` and the
        other scores set to ``None`` - there is nothing to be inconsistent
        with, and that is not an error. If NO previous step is topically
        relevant to the current step, the detector returns
        ``status="no_relevant_previous_step"`` with ``inconsistency_score =
        0.0``: a contradiction label between unrelated fragments is a DeBERTa
        token-disjoint default, not a reasoning conflict.
    """
    from models.nli_model import DEFAULT_NLI_MODEL, get_nli_pipeline

    current = str(current_step or "").strip()
    history = _normalise_previous(previous_steps)
    compared = history[-int(max_history):] if max_history and max_history > 0 else []

    pipe = nli_pipeline or get_nli_pipeline(model_name or DEFAULT_NLI_MODEL)
    resolved_model = getattr(pipe, "model_name", model_name or DEFAULT_NLI_MODEL)

    if not current:
        return _empty_result(resolved_model, "empty_step",
                             "the current step is empty - nothing to compare")
    if not compared:
        return _empty_result(
            resolved_model,
            _NOT_APPLICABLE,
            "no previous reasoning step is available for comparison "
            "(first step of the session)",
        )

    if encoder is None:
        try:
            encoder = _shared_encoder()
        except Exception:  # pragma: no cover - offline verification environments
            encoder = None

    relevance = _relevant_pairs(encoder, current, compared)
    relevance_by_id = {
        r["step_id"]: r["topical_relevance"] for r in relevance
    }
    enc_meta: Dict[str, Any] = {}
    if encoder is not None:
        try:
            enc_meta = {
                "backend": encoder.backend(),
                "model_name_used": encoder.model_name_used(),
                "fallback_used": encoder.fallback_used(),
            }
        except Exception:  # pragma: no cover - defensive
            enc_meta = {}

    corroboration_available = any(
        r["topical_relevance"] is not None for r in relevance
    )
    relevant = [
        item for item, rel in zip(compared, relevance)
        if rel["topical_relevance"] is not None
        and float(rel["topical_relevance"]) >= TOPICAL_RELEVANCE_FLOOR
    ]

    if not relevant:
        base: Dict[str, Any] = _empty_result(
            resolved_model,
            "no_relevant_previous_step",
            "none of the recent previous steps is topically relevant to the "
            "current step, so no conflict can be established",
        )
        base["topical_relevance"] = {
            "relevance_available": corroboration_available,
            "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            "relevance_encoder": SEMANTIC_ENCODER,
            "encoder": enc_meta,
            "pair_relevance": [
                {
                    "previous_step_id": r["step_id"],
                    "topical_relevance": r["topical_relevance"],
                }
                for r in relevance
            ],
        }
        base["uses_lexical_features"] = False
        base["evidence"] = [
            _next_evidence(relevance, corroboration_available)
        ]
        return base

    pairs = [(item["step_text"], current) for item in relevant]
    raw = pipe.predict_batch(pairs)
    nli_by_id: Dict[Any, Dict[str, Any]] = {
        item["step_id"]: pred for item, pred in zip(relevant, raw)
    }

    pair_results: List[Dict[str, Any]] = []
    for item, rel in zip(compared, relevance):
        pred = nli_by_id.get(item["step_id"])
        pair_results.append({
            "previous_step_id": item["step_id"],
            "previous_step_text": item["step_text"],
            "premise": item["step_text"],
            "hypothesis": current,
            "topical_relevance": rel["topical_relevance"],
            "nli_label": pred["nli_label"] if pred else None,
            "entailment_score": _round(pred["entailment_score"]) if pred else None,
            "neutral_score": _round(pred["neutral_score"]) if pred else None,
            "contradiction_score": _round(pred["contradiction_score"]) if pred else None,
        })

    best_id = max(
        nli_by_id,
        key=lambda sid: float(nli_by_id[sid]["contradiction_score"]),
    )
    best = nli_by_id[best_id]
    label = str(best["nli_label"]).upper()
    contra = _clamp01(best["contradiction_score"])
    score = inconsistency_severity(contra) if label == "CONTRADICTION" else 0.0
    fired = bool(label == "CONTRADICTION" and contra >= CONTRADICTION_CUTOFF)

    best_rel = relevance_by_id.get(best_id)

    evidence: List[str] = [
        f"NLI model = {resolved_model} "
        f"(premise = previous reasoning step, hypothesis = current step)",
        f"MPNet topical relevance floor = {TOPICAL_RELEVANCE_FLOOR}: only "
        f"{len(relevant)} of {len(compared)} recent previous step(s) are "
        f"topically relevant and go through NLI "
        f"({[p['previous_step_id'] for p in pair_results if p.get('topical_relevance') is not None]})",
        f"selected previous step {best_id} with label={label}, "
        f"contradiction={round(contra, 4)}, "
        f"entailment={_round(best['entailment_score'])}, "
        f"neutral={_round(best['neutral_score'])}, "
        f"topical_relevance={best_rel}",
    ]
    if fired:
        evidence.append(
            f"INCONSISTENCY: the current step contradicts previous reasoning "
            f"({round(contra, 4)} >= cutoff {CONTRADICTION_CUTOFF}) on a "
            "topically relevant pair"
        )
    elif label == "CONTRADICTION":
        evidence.append(
            "INCONSISTENCY not raised: contradiction score below the cutoff "
            f"{CONTRADICTION_CUTOFF}"
        )
    elif label == "NEUTRAL":
        evidence.append(
            "INCONSISTENCY not raised: NEUTRAL means the logical relation is "
            "unclear and is NOT treated as risky"
        )
    else:
        evidence.append(
            "INCONSISTENCY not raised: the current step is entailed by the "
            "previous reasoning (continuation)"
        )

    return {
        "detector": "cross_step_inconsistency",
        "method": "deberta_nli_cross_encoder",
        "status": "ok",
        "nli_model": resolved_model,
        "compared_step_ids": [p["previous_step_id"] for p in pair_results],
        "pair_results": pair_results,
        "selected_previous_step_id": best_id,
        "selected_previous_step_text": _text_for(best_id, pair_results),
        "nli_label": label,
        "entailment_score": _round(best["entailment_score"]),
        "neutral_score": _round(best["neutral_score"]),
        "contradiction_score": _round(best["contradiction_score"]),
        "inconsistency_score": _round(score),
        "is_inconsistent": fired,
        "evidence_rule_fired": fired,
        "confidence": _round(contra),
        "neutral_is_risky": False,
        "interpretation": {
            "ENTAILMENT": "current step supports/continues the previous reasoning",
            "NEUTRAL": "relationship unclear - not automatically risky",
            "CONTRADICTION": "current step conflicts with previous reasoning",
        },
        "topical_relevance": {
            "relevance_available": corroboration_available,
            "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            "relevance_encoder": SEMANTIC_ENCODER if corroboration_available else None,
            "encoder": enc_meta,
            "selected_previous_step_relevance": best_rel,
            "pair_relevance": [
                {
                    "previous_step_id": r["step_id"],
                    "topical_relevance": r["topical_relevance"],
                }
                for r in relevance
            ],
        },
        "evidence": evidence,
        "diagnostics": {
            "nli_pairs": len(pairs),
            "history_available": len(history),
            "max_history_steps": max_history,
            "thresholds": {
                "contradiction_cutoff": CONTRADICTION_CUTOFF,
                "ramp_floor": INCONSISTENCY_RAMP_FLOOR,
                "ramp_ceiling": INCONSISTENCY_RAMP_CEILING,
                "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            },
        },
        "uses_lexical_features": False,
    }


def _next_evidence(relevance: Sequence[Dict[str, Any]], available: bool) -> str:
    """One-line evidence string for the no-relevant-pair result."""
    if not available:
        return (
            "INCONSISTENCY not raised: topical-relevance corroboration is "
            "unavailable for this session, and a CONTRADICTION label without "
            "corroboration is not treated as a conflict"
        )
    scores = [r["topical_relevance"] for r in relevance]
    return (
        "INCONSISTENCY not raised: no recent previous step is topically "
        f"relevant (max MPNet cosine = {(max(scores) if scores else 0.0)} < "
        f"floor {TOPICAL_RELEVANCE_FLOOR}), so no conflict can be established"
    )


def _text_for(step_id: Any, pair_results: Sequence[Dict[str, Any]]) -> Optional[str]:
    for p in pair_results:
        if p["previous_step_id"] == step_id:
            return p["previous_step_text"]
    return None


def _empty_result(model_name: str, status: str, reason: str) -> Dict[str, Any]:
    """Documented "nothing to compare" result (never an error)."""
    return {
        "detector": "cross_step_inconsistency",
        "method": "deberta_nli_cross_encoder",
        "status": status,
        "nli_model": model_name,
        "compared_step_ids": [],
        "pair_results": [],
        "selected_previous_step_id": None,
        "selected_previous_step_text": None,
        "nli_label": None,
        "entailment_score": None,
        "neutral_score": None,
        "contradiction_score": None,
        "inconsistency_score": 0.0,
        "is_inconsistent": False,
        "evidence_rule_fired": False,
        "confidence": 0.0,
        "neutral_is_risky": False,
        "interpretation": {
            "ENTAILMENT": "current step supports/continues the previous reasoning",
            "NEUTRAL": "relationship unclear - not automatically risky",
            "CONTRADICTION": "current step conflicts with previous reasoning",
        },
        "evidence": [reason],
        "diagnostics": {
            "nli_pairs": 0,
            "history_available": 0,
            "max_history_steps": MAX_HISTORY_STEPS,
            "thresholds": {
                "contradiction_cutoff": CONTRADICTION_CUTOFF,
                "ramp_floor": INCONSISTENCY_RAMP_FLOOR,
                "ramp_ceiling": INCONSISTENCY_RAMP_CEILING,
                "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            },
        },
        "uses_lexical_features": False,
    }