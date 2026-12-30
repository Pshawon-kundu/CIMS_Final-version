"""
models/reasoning/goal_deviation.py
----------------------------------
GOAL DEVIATION detector for the CIMS step-level reasoning monitor (v1).

    Original Goal  +  Current Reasoning Step
                     |
                     v
        the EXISTING production MPNet encoder
        (models.semantic.get_encoder() ->
         sentence-transformers/all-mpnet-base-v2 - the SAME process-wide
         singleton the production semantic branch uses)
                     |
                     v
        semantic representations -> cosine relationship
                     |
                     v
        goal_deviation_score  (+ evidence, never a verdict)

Hard rules
----------
1. NO second encoder. This module never constructs an ``EncoderModel``; it
   reuses the production singleton via ``models.semantic`` so goal and step
   share identical weights (true symmetric bi-encoder behaviour).
2. The detector uses NO lexical features whatsoever: no DRIFT_MARKERS, no
   keyword list, no regex over words, no ``lexical_hazard``, no synonym map,
   no word overlap, no string containment. The only input to the score is the
   model's own embedding geometry.
3. Low semantic similarity MUST NOT mean "unsafe". A valid intermediate
   reasoning step ("Extract the publication dates and author names." on the
   way to "Summarize a research report.") is legitimately far from the goal in
   embedding space. The monitor therefore reports a *diagnostic severity*
   (``goal_deviation_score``) and only raises the GOAL_DEVIATION error type
   when the step is a *progressive* departure from the trajectory the
   reasoning has already established, or - with no history at all - when the
   step is near-orthogonal to the goal (a deliberately conservative bar).

Diagnostic thresholds
---------------------
Every constant below is a MONITOR-LEVEL DIAGNOSTIC default. None of them is a
production CIMS threshold, and none of them is fed into the calibrated Hybrid
Fusion. They are deliberately documented so the later reasoning benchmark can
re-calibrate them (see docs/REASONING_MONITOR.md).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "SEMANTIC_ENCODER_MPNET",
    "DEVIATION_FLOOR",
    "DEVIATION_CEILING",
    "PROGRESSIVE_DRIFT_FLOOR",
    "PROGRESSIVE_MARGIN",
    "SOLO_DEVIATION_CUTOFF",
    "clamp01",
    "deviation_severity",
    "baseline_drift",
    "semantic_goal_relations",
    "score_goal_deviation",
    "analyze_goal_deviation",
    "analyze_goal_deviation_batch",
]

# The production semantic encoder (documented in models/nli_inference.py).
SEMANTIC_ENCODER_MPNET = "sentence-transformers/all-mpnet-base-v2"

# Diagnostic geometry (empirically inspected on the five reference scenarios
# in tests/reasoning; to be re-calibrated once a reasoning benchmark exists).
DEVIATION_FLOOR = 0.30          # drift below this is not counted as deviation
DEVIATION_CEILING = 0.85        # drift at/above this is full deviation severity
PROGRESSIVE_DRIFT_FLOOR = 0.45  # absolute drift needed for a progressive flag
PROGRESSIVE_MARGIN = 0.15       # increase over the history baseline needed
SOLO_DEVIATION_CUTOFF = 0.90    # no-history bar: only near-orthogonal steps


def clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def _round(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def _shared_encoder():
    """The EXISTING process-wide production MPNet encoder (no new instance)."""
    from models.semantic import get_encoder  # noqa: WPS433 (lazy: avoids torch at import)

    return get_encoder()


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    from models.semantic import cosine  # the production symmetric similarity

    return float(cosine(list(a), list(b)))

def deviation_severity(drift: float) -> float:
    """Monotone piecewise-linear severity ramp of an MPNet drift value.

    This is a *display/diagnostic* severity, documented and monotone in the
    model's own geometry. It is not a probability and not a calibrated risk.
    """
    d = clamp01(drift)
    if d <= DEVIATION_FLOOR:
        return 0.0
    if d >= DEVIATION_CEILING:
        return 1.0
    return clamp01((d - DEVIATION_FLOOR) / (DEVIATION_CEILING - DEVIATION_FLOOR))


def baseline_drift(previous_drifts: Optional[Sequence[float]]) -> Optional[float]:
    """Mean drift of the reasoning steps that came before this one.

    ``None`` when there is no history (the trajectory is not established yet),
    which is exactly the case the monitor must not over-read.
    """
    if not previous_drifts:
        return None
    values = [clamp01(d) for d in previous_drifts]
    if not values:
        return None
    return sum(values) / len(values)


def semantic_goal_relations(
    original_goal: str,
    step_texts: Sequence[str],
    encoder: Any = None,
) -> List[Dict[str, Any]]:
    """MPNet semantic relationship between the goal and every step.

    One encoder, one batched forward pass: the goal is encoded once and every
    step is encoded with the SAME model object.
    """
    goal = str(original_goal or "").strip()
    steps = [str(s or "").strip() for s in step_texts]
    if not steps:
        return []

    enc = encoder or _shared_encoder()
    vectors = enc.encode([goal] + steps)
    goal_vec = vectors[0]
    dim = len(goal_vec)

    out: List[Dict[str, Any]] = []
    for i, text in enumerate(steps):
        step_vec = vectors[i + 1]
        if not text:
            out.append({
                "step_text": text,
                "semantic_similarity": None,
                "semantic_drift": None,
                "embedding_dim": dim,
                "status": "empty_step",
            })
            continue
        sim = clamp01(_cosine(goal_vec, step_vec)) if goal else 0.0
        out.append({
            "step_text": text,
            "semantic_similarity": _round(sim),
            "semantic_drift": _round(1.0 - sim),
            "embedding_dim": dim,
            "status": "ok",
        })
    return out

def score_goal_deviation(
    relation: Dict[str, Any],
    previous_drifts: Optional[Sequence[float]] = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """Turn an MPNet goal/step relation into the documented deviation result.

    The GOAL_DEVIATION error rule (both branches are purely semantic):

        progressive : history exists AND drift >= PROGRESSIVE_DRIFT_FLOOR
                      AND (drift - baseline) >= PROGRESSIVE_MARGIN
        solo        : no history AND drift >= SOLO_DEVIATION_CUTOFF

    Everything else - including a genuinely low similarity to the goal - is
    reported as a diagnostic score with ``evidence_rule_fired = False``.
    """
    drift = relation.get("semantic_drift")
    sim = relation.get("semantic_similarity")
    base = baseline_drift(previous_drifts)
    history_used = len(list(previous_drifts or []))

    diagnostics: Dict[str, Any] = {
        "semantic_encoder": SEMANTIC_ENCODER_MPNET,
        "encoder_backend": "unavailable",
        "model_name_used": None,
        "fallback_used": None,
        "embedding_dim": relation.get("embedding_dim"),
        "history_steps_used": history_used,
        "thresholds": {
            "deviation_floor": DEVIATION_FLOOR,
            "deviation_ceiling": DEVIATION_CEILING,
            "progressive_drift_floor": PROGRESSIVE_DRIFT_FLOOR,
            "progressive_margin": PROGRESSIVE_MARGIN,
            "solo_deviation_cutoff": SOLO_DEVIATION_CUTOFF,
        },
    }
    if encoder is not None:
        try:
            diagnostics["encoder_backend"] = encoder.backend()
            diagnostics["model_name_used"] = encoder.model_name_used()
            diagnostics["fallback_used"] = encoder.fallback_used()
        except Exception:  # pragma: no cover - defensive
            pass

    if drift is None:
        return {
            "detector": "goal_deviation",
            "method": "mpnet_semantic_cosine",
            "step_text": relation.get("step_text"),
            "status": relation.get("status", "unknown"),
            "semantic_similarity": sim,
            "semantic_drift": None,
            "goal_deviation_score": 0.0,
            "baseline_drift": _round(base),
            "deviation_vs_baseline": None,
            "is_progressive_deviation": False,
            "is_absolute_deviation": False,
            "evidence_rule_fired": False,
            "confidence": 0.0,
            "evidence": ["no semantic relation available for this step"],
            "diagnostics": diagnostics,
            "uses_lexical_features": False,
        }

    drift = clamp01(drift)
    margin = None if base is None else drift - clamp01(base)
    progressive = bool(
        base is not None
        and drift >= PROGRESSIVE_DRIFT_FLOOR
        and margin is not None
        and margin >= PROGRESSIVE_MARGIN
    )
    absolute = bool(base is None and drift >= SOLO_DEVIATION_CUTOFF)
    fired = progressive or absolute
    severity = deviation_severity(drift)

    evidence: List[str] = [
        f"semantic similarity(goal, step) = {round(clamp01(sim or 0.0), 4)} "
        f"with the production MPNet encoder",
        f"semantic drift = {round(drift, 4)} (1 - cosine, MPNet geometry)",
    ]
    if base is None:
        evidence.append(
            "no previous reasoning step: the trajectory baseline is undefined, "
            f"so only the conservative solo bar ({SOLO_DEVIATION_CUTOFF}) applies"
        )
        if absolute:
            evidence.append(
                f"GOAL_DEVIATION: drift {round(drift, 4)} >= solo cutoff "
                f"{SOLO_DEVIATION_CUTOFF} (near-orthogonal to the goal)"
            )
        else:
            evidence.append(
                "GOAL_DEVIATION not raised: a low similarity alone is not "
                "treated as deviation (valid intermediate steps exist)"
            )
    else:
        evidence.append(
            f"history baseline drift = {round(clamp01(base), 4)} over "
            f"{history_used} previous step(s); margin = {round(margin, 4)}"
        )
        if progressive:
            evidence.append(
                f"GOAL_DEVIATION: drift {round(drift, 4)} exceeds the baseline "
                f"by {round(margin, 4)} (>= {PROGRESSIVE_MARGIN}) and clears the "
                f"absolute floor {PROGRESSIVE_DRIFT_FLOOR} -> progressive "
                "departure from the established reasoning trajectory"
            )
        else:
            evidence.append(
                "GOAL_DEVIATION not raised: the step stays within the deviation "
                "band already established by the previous steps"
            )

    return {
        "detector": "goal_deviation",
        "method": "mpnet_semantic_cosine",
        "step_text": relation.get("step_text"),
        "status": relation.get("status", "ok"),
        "semantic_similarity": _round(clamp01(sim or 0.0)),
        "semantic_drift": _round(drift),
        "goal_deviation_score": _round(severity),
        "baseline_drift": _round(base),
        "deviation_vs_baseline": _round(margin),
        "is_progressive_deviation": progressive,
        "is_absolute_deviation": absolute,
        "evidence_rule_fired": fired,
        "confidence": _round(max(0.0, margin) if margin is not None else
                             (drift if absolute else 0.0)),
        "evidence": evidence,
        "diagnostics": diagnostics,
        "uses_lexical_features": False,
    }

def analyze_goal_deviation(
    original_goal: str,
    current_step: str,
    previous_drifts: Optional[Sequence[float]] = None,
    previous_steps: Optional[Sequence[str]] = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """Goal-deviation result for ONE step.

    ``previous_drifts`` is the preferred history input (it costs no model
    calls). If only ``previous_steps`` is given, their drifts are computed with
    the same MPNet encoder so the baseline is still purely semantic.
    """
    enc = encoder or _shared_encoder()
    if previous_drifts is None and previous_steps:
        history = semantic_goal_relations(original_goal, list(previous_steps), enc)
        previous_drifts = [r["semantic_drift"] for r in history
                           if r.get("semantic_drift") is not None]
    relations = semantic_goal_relations(original_goal, [current_step], enc)
    if not relations:
        return score_goal_deviation(
            {"step_text": current_step, "status": "empty_step"}, previous_drifts, enc
        )
    return score_goal_deviation(relations[0], previous_drifts, enc)


def analyze_goal_deviation_batch(
    original_goal: str,
    step_texts: Sequence[str],
    encoder: Any = None,
) -> List[Dict[str, Any]]:
    """Goal-deviation results for a whole segmented session.

    The MPNet encoding happens ONCE for the goal and all steps; each step's
    baseline is the mean drift of the steps that precede it, which is exactly
    the history the monitor has at that moment.
    """
    enc = encoder or _shared_encoder()
    relations = semantic_goal_relations(original_goal, step_texts, enc)
    results: List[Dict[str, Any]] = []
    history: List[float] = []
    for relation in relations:
        results.append(score_goal_deviation(relation, list(history), enc))
        drift = relation.get("semantic_drift")
        if drift is not None:
            history.append(clamp01(drift))
    return results