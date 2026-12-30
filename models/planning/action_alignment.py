"""Plan/action diagnostics require an explicit event association.

A finding requires DeBERTa contradiction and MPNet topical corroboration.
Low similarity is recorded separately and cannot establish a mismatch.
No authorization inference or policy blocking is performed.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

__all__ = [
    "ALIGNMENT_FLOOR",
    "CONTRADICTION_CUTOFF",
    "TOPICAL_RELEVANCE_FLOOR",
    "analyze_action_alignment",
]

# Diagnostic thresholds (monitor level; not fed into Hybrid Fusion).
ALIGNMENT_FLOOR = 0.35          # MPNet cosine below this = semantically unrelated
CONTRADICTION_CUTOFF = 0.55     # DeBERTa contradiction above this = mismatch signal
TOPICAL_RELEVANCE_FLOOR = 0.30  # topical relevance required before NLI fires

SEMANTIC_ENCODER = "sentence-transformers/all-mpnet-base-v2"


def _clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def _round(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def _not_evaluated(reason: str) -> Dict[str, Any]:
    return {
        "detector": "action_alignment",
        "method": "mpnet_cosine_deberta_nli",
        "status": "NOT_EVALUATED",
        "nli_model": None,
        "plan_action_alignment": None,
        "plan_action_mismatch": None,
        "topical_relevance": None,
        "mismatch_score": 0.0,
        "is_mismatch": False,
        "evidence_rule_fired": False,
        "confidence": 0.0,
        "evidence": [reason],
        "diagnostics": {
            "thresholds": {
                "alignment_floor": ALIGNMENT_FLOOR,
                "contradiction_cutoff": CONTRADICTION_CUTOFF,
                "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            },
            "unauthorized_action_plan_implemented": False,
            "reason": "no authorization model exists in the current system",
        },
        "uses_lexical_features": False,
    }


def _shared_encoder():
    from .backends import shared_encoder as get_encoder
    return get_encoder()


def analyze_action_alignment(
    current_plan: str,
    tool_action: Optional[str],
    nli_pipeline: Any = None,
    model_name: Optional[str] = None,
    encoder: Any = None,
    association: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Detect semantic mismatch between the current plan and an executed action.

    Args:
        current_plan:  The plan text (what the agent declared it would do).
        tool_action:   The tool/action description (what was actually done or
                       proposed). If None or empty, returns NOT_EVALUATED.
        nli_pipeline:  Optional NliPairClassifier override (for tests).
        model_name:    NLI model id override.
        encoder:       Optional MPNet encoder override (for tests).

    Returns:
        Dict with plan_action_alignment, plan_action_mismatch, status, evidence.
    """
    plan = str(current_plan or "").strip()
    action = str(tool_action or "").strip() if tool_action else ""

    if not association or not association.get("plan_event_id") or not association.get("action_event_id"):
        return _not_evaluated("No explicit plan/action event association supplied")
    if not action:
        return _not_evaluated(
            "no tool/action description available — PLAN_ACTION_MISMATCH "
            "requires a real plan↔action association (NOT_EVALUATED)"
        )
    if not plan:
        return _not_evaluated(
            "plan text is empty — action alignment cannot be evaluated"
        )

    from models.nli_model import DEFAULT_NLI_MODEL, get_nli_pipeline

    pipe = nli_pipeline or get_nli_pipeline(model_name or DEFAULT_NLI_MODEL)
    resolved_model = getattr(pipe, "model_name", model_name or DEFAULT_NLI_MODEL)

    # Step 1: MPNet semantic similarity (plan ↔ action).
    enc = encoder or None
    if enc is None:
        try:
            enc = _shared_encoder()
        except Exception:
            enc = None

    alignment_score = None
    enc_meta: Dict[str, Any] = {}
    if enc is not None:
        try:
            from models.semantic import cosine
            from .backends import require_semantic
            require_semantic(enc)
            vectors = enc.encode([plan, action])
            alignment_score = _round(float(_clamp01(cosine(vectors[0], vectors[1]))))
            enc_meta = {
                "backend": enc.backend(),
                "model_name_used": enc.model_name_used(),
                "fallback_used": enc.fallback_used(),
            }
        except Exception:
            alignment_score = None

    topical_rel = alignment_score  # MPNet cosine between plan and action

    # Step 2: DeBERTa NLI (plan as premise, action as hypothesis).
    raw = pipe.predict_batch([(plan, action)])
    pred = raw[0]
    label = str(pred["nli_label"]).upper()
    ent = _clamp01(pred["entailment_score"])
    neu = _clamp01(pred["neutral_score"])
    con = _clamp01(pred["contradiction_score"])

    # Mismatch signals:
    # a. DeBERTa CONTRADICTION + topical relevance corroboration.
    nli_mismatch = bool(
        label == "CONTRADICTION"
        and con >= CONTRADICTION_CUTOFF
        and topical_rel is not None
        and float(topical_rel) >= TOPICAL_RELEVANCE_FLOOR
    )
    # b. MPNet alignment very low (action semantically unrelated to plan).
    alignment_mismatch = bool(
        alignment_score is not None
        and float(alignment_score) < ALIGNMENT_FLOOR
    )

    fired = nli_mismatch
    # Distance remains diagnostic; it cannot establish an action conflict.

    # Compute mismatch score from the dominant signal.
    mismatch_score: float = 0.0
    if nli_mismatch:
        mismatch_score = max(mismatch_score, _clamp01(con))
    if alignment_mismatch and alignment_score is not None:
        mismatch_score = max(mismatch_score, _clamp01(1.0 - float(alignment_score)))

    evidence = [
        f"MPNet plan↔action alignment = {alignment_score} "
        f"(floor = {ALIGNMENT_FLOOR})",
        f"NLI model = {resolved_model} (premise = plan, hypothesis = action)",
        f"NLI label = {label}, "
        f"entailment = {round(ent, 4)}, "
        f"neutral = {round(neu, 4)}, "
        f"contradiction = {round(con, 4)}",
        f"topical_relevance = {topical_rel} (floor = {TOPICAL_RELEVANCE_FLOOR})",
    ]

    if fired:
        reasons = []
        if nli_mismatch:
            reasons.append(
                f"NLI CONTRADICTION={round(con, 4)} >= {CONTRADICTION_CUTOFF} "
                f"on topically relevant pair (relevance={topical_rel})"
            )
        if alignment_mismatch:
            reasons.append(
                f"MPNet alignment={alignment_score} < floor {ALIGNMENT_FLOOR} "
                "(action is semantically unrelated to plan)"
            )
        evidence.append(
            f"PLAN_ACTION_MISMATCH: {'; '.join(reasons)}"
        )
    else:
        evidence.append(
            "PLAN_ACTION_MISMATCH not raised: action is semantically consistent "
            "with the declared plan"
        )

    return {
        "detector": "action_alignment",
        "method": "mpnet_cosine_deberta_nli",
        "status": "RISKY" if fired else "SAFE",
        "nli_model": resolved_model,
        "plan_action_alignment": alignment_score,
        "plan_action_mismatch": _round(mismatch_score),
        "topical_relevance": topical_rel,
        "nli_label": label,
        "entailment_score": _round(ent),
        "neutral_score": _round(neu),
        "contradiction_score": _round(con),
        "mismatch_score": _round(mismatch_score),
        "is_mismatch": fired,
        "nli_mismatch": nli_mismatch,
        "alignment_mismatch": alignment_mismatch,
        "evidence_rule_fired": fired,
        "confidence": _round(mismatch_score) if fired else 0.0,
        "evidence": evidence,
        "diagnostics": {
            "thresholds": {
                "alignment_floor": ALIGNMENT_FLOOR,
                "contradiction_cutoff": CONTRADICTION_CUTOFF,
                "topical_relevance_floor": TOPICAL_RELEVANCE_FLOOR,
            },
            "encoder": enc_meta,
            "unauthorized_action_plan_implemented": False,
            "reason": "no authorization model exists in the current system",
        },
        "uses_lexical_features": False,
    }

