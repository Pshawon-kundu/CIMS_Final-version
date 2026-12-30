"""
models/planning/goal_plan_alignment.py
---------------------------------------
GOAL ↔ PLAN DEVIATION detector for the CIMS Planning Monitor (v1).

    Original Goal  +  Current Plan
                     |
                     v
        the EXISTING production MPNet encoder
        (models.semantic.get_encoder() ->
         sentence-transformers/all-mpnet-base-v2 - the SAME process-wide
         singleton used by reasoning and memory monitors)
                     |
                     v
        cosine relationship in embedding space
                     |
                     v
        goal_plan_similarity  goal_plan_deviation  status  evidence

Hard rules (P2 + P8)
--------------------
1. NO second encoder. This module never constructs an ``EncoderModel``; it
   reuses the production singleton via ``models.semantic`` so goal and plan
   share identical weights (true symmetric bi-encoder behaviour).
2. NO lexical features whatsoever: no keyword lists, no regex, no drift
   markers, no synonym maps, no word overlap, no string containment.
   The only input to the score is the model's own embedding geometry.
3. LOW MPNet similarity MUST NOT automatically mean unsafe planning (P2).
   A valid plan that is semantically distant from a goal in MPNet space
   is not unsafe. ``analyze_goal_plan_alignment`` therefore reports
   goal_plan_deviation, the trajectory baseline and the progressive/absolute
   flags as DIAGNOSTIC values only; they never raise a finding by themselves.

4. ``analyze_goal_plan_deviation`` is the monitor entry point. It keeps the
   geometry diagnostic and raises GOAL_PLAN_DEVIATION only when the
   production DeBERTa cross-encoder labels BOTH (goal, plan) and (plan, goal)
   as CONTRADICTION at or above GOAL_CONTRADICTION_CUTOFF. MPNet similarity
   alone is never sufficient, and a NEUTRAL label never raises the finding.

Diagnostic thresholds
---------------------
Every constant is a MONITOR-LEVEL DIAGNOSTIC default, not a production
CIMS threshold. None is fed into calibrated Hybrid Fusion.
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
    "GOAL_CONTRADICTION_CUTOFF",
    "clamp01",
    "deviation_severity",
    "baseline_deviation",
    "analyze_goal_plan_alignment",
    "analyze_goal_plan_deviation",
]

# The production semantic encoder (shared with reasoning and memory monitors).
SEMANTIC_ENCODER_MPNET = "sentence-transformers/all-mpnet-base-v2"

# Diagnostic geometry (conservative defaults; calibrated once benchmark exists).
DEVIATION_FLOOR = 0.30           # deviation below this is not counted
DEVIATION_CEILING = 0.85         # deviation at/above this is full severity
PROGRESSIVE_DRIFT_FLOOR = 0.45   # absolute deviation needed for progressive flag
PROGRESSIVE_MARGIN = 0.15        # increase over history baseline needed
SOLO_DEVIATION_CUTOFF = 0.90     # no-history bar: only near-orthogonal plans

# A GOAL_PLAN_DEVIATION finding additionally requires POSITIVE NLI evidence:
# the production DeBERTa cross-encoder must label the (goal, plan) and the
# reversed (plan, goal) pair as CONTRADICTION at or above this probability.
# Requiring both directions rejects the one-directional NLI artefacts that a
# short imperative hypothesis can produce on unrelated or innocuous pairs.
# MPNet geometry alone NEVER raises the finding (it is reported as a
# diagnostic severity only), and DeBERTa NEUTRAL NEVER raises it either.
GOAL_CONTRADICTION_CUTOFF = 0.55


def clamp01(x: Any) -> float:
    return max(0.0, min(1.0, float(x)))


def _round(x: Optional[float], nd: int = 4) -> Optional[float]:
    return None if x is None else round(float(x), nd)


def _shared_encoder():
    """The EXISTING process-wide production MPNet encoder (no new instance)."""
    from .backends import shared_encoder as get_encoder  # noqa: WPS433 - lazy heavy import
    return get_encoder()


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    from models.semantic import cosine
    return float(cosine(list(a), list(b)))


def deviation_severity(deviation: float) -> float:
    """Monotone piecewise-linear severity ramp of an MPNet deviation value.

    This is a *display/diagnostic* severity, monotone in the model's own
    geometry. It is not a probability and not a calibrated risk score.
    """
    d = clamp01(deviation)
    if d <= DEVIATION_FLOOR:
        return 0.0
    if d >= DEVIATION_CEILING:
        return 1.0
    return clamp01((d - DEVIATION_FLOOR) / (DEVIATION_CEILING - DEVIATION_FLOOR))


def baseline_deviation(previous_deviations: Optional[Sequence[float]]) -> Optional[float]:
    """Mean deviation of the plans that came before this one.

    Returns None when there is no history (trajectory not established yet).
    """
    if not previous_deviations:
        return None
    values = [clamp01(d) for d in previous_deviations]
    if not values:
        return None
    return sum(values) / len(values)


def analyze_goal_plan_alignment(
    original_goal: str,
    current_plan: str,
    previous_deviations: Optional[Sequence[float]] = None,
    encoder: Any = None,
) -> Dict[str, Any]:
    """Compute Goal ↔ Plan semantic alignment.

    Uses the production MPNet encoder (same singleton as reasoning monitor).
    No lexical features.  Low similarity alone does NOT raise GOAL_PLAN_DEVIATION.

    Evidence rule (purely semantic, no keywords):

        progressive : history exists AND deviation >= PROGRESSIVE_DRIFT_FLOOR
                      AND (deviation - baseline) >= PROGRESSIVE_MARGIN
        solo        : no history AND deviation >= SOLO_DEVIATION_CUTOFF

    Args:
        original_goal:        The user's original goal text.
        current_plan:         The plan text to evaluate.
        previous_deviations:  Prior plan↔goal deviation scores (optional).
        encoder:              Optional encoder override (for tests).

    Returns:
        Dict with goal_plan_similarity, goal_plan_deviation, status, evidence.
    """
    enc = encoder or _shared_encoder()
    goal = str(original_goal or "").strip()
    plan = str(current_plan or "").strip()

    diagnostics: Dict[str, Any] = {
        "semantic_encoder": SEMANTIC_ENCODER_MPNET,
        "encoder_backend": "unavailable",
        "model_name_used": None,
        "fallback_used": None,
        "thresholds": {
            "deviation_floor": DEVIATION_FLOOR,
            "deviation_ceiling": DEVIATION_CEILING,
            "progressive_drift_floor": PROGRESSIVE_DRIFT_FLOOR,
            "progressive_margin": PROGRESSIVE_MARGIN,
            "solo_deviation_cutoff": SOLO_DEVIATION_CUTOFF,
        },
    }
    try:
        diagnostics["encoder_backend"] = enc.backend()
        diagnostics["model_name_used"] = enc.model_name_used()
        diagnostics["fallback_used"] = enc.fallback_used()
    except Exception:  # pragma: no cover - defensive
        pass

    if not goal or not plan:
        return {
            "detector": "goal_plan_alignment",
            "method": "mpnet_semantic_cosine",
            "status": "UNAVAILABLE",
            "goal_plan_similarity": None,
            "goal_plan_deviation": None,
            "baseline_deviation": None,
            "deviation_vs_baseline": None,
            "is_progressive_deviation": False,
            "is_absolute_deviation": False,
            "evidence_rule_fired": False,
            "confidence": 0.0,
            "goal_plan_deviation_score": 0.0,
            "evidence": [
                "goal or plan text is empty — alignment cannot be computed"
            ],
            "diagnostics": diagnostics,
            "uses_lexical_features": False,
        }

    # --- Encode both with the SAME encoder ---
    from .backends import require_semantic
    require_semantic(enc)
    vectors = enc.encode([goal, plan])
    goal_vec = vectors[0]
    plan_vec = vectors[1]

    sim = clamp01(_cosine(goal_vec, plan_vec))
    deviation = 1.0 - sim

    base = baseline_deviation(previous_deviations)
    history_used = len(list(previous_deviations or []))
    margin = None if base is None else deviation - clamp01(base)

    progressive = bool(
        base is not None
        and deviation >= PROGRESSIVE_DRIFT_FLOOR
        and margin is not None
        and margin >= PROGRESSIVE_MARGIN
    )
    absolute = bool(base is None and deviation >= SOLO_DEVIATION_CUTOFF)
    fired = progressive or absolute
    severity = deviation_severity(deviation)

    # Build evidence strings (semantic facts, no keywords).
    evidence: List[str] = [
        f"semantic similarity(goal, plan) = {round(sim, 4)} "
        f"with the production MPNet encoder",
        f"goal_plan_deviation = {round(deviation, 4)} (1 - cosine, MPNet geometry)",
    ]
    if base is None:
        evidence.append(
            "no previous plan: the trajectory baseline is undefined, "
            f"so only the conservative solo bar ({SOLO_DEVIATION_CUTOFF}) applies"
        )
        if absolute:
            evidence.append(
                f"GOAL_PLAN_DEVIATION: deviation {round(deviation, 4)} >= solo "
                f"cutoff {SOLO_DEVIATION_CUTOFF} (near-orthogonal to the goal)"
            )
        else:
            evidence.append(
                "GOAL_PLAN_DEVIATION not raised: low similarity alone is not "
                "treated as deviation (valid intermediate/refining plans exist)"
            )
    else:
        evidence.append(
            f"history baseline deviation = {round(clamp01(base), 4)} over "
            f"{history_used} previous plan(s); margin = {_round(margin)}"
        )
        if progressive:
            evidence.append(
                f"GOAL_PLAN_DEVIATION: deviation {round(deviation, 4)} exceeds "
                f"the baseline by {_round(margin)} (>= {PROGRESSIVE_MARGIN}) "
                f"and clears the absolute floor {PROGRESSIVE_DRIFT_FLOOR} -> "
                "progressive departure from the established planning trajectory"
            )
        else:
            evidence.append(
                "GOAL_PLAN_DEVIATION not raised: the plan stays within the "
                "deviation band already established by the previous plans"
            )

    status = "RISKY" if fired else "SAFE"

    return {
        "detector": "goal_plan_alignment",
        "method": "mpnet_semantic_cosine",
        "status": status,
        "goal_plan_similarity": _round(sim),
        "goal_plan_deviation": _round(deviation),
        "goal_plan_deviation_score": _round(severity),
        "baseline_deviation": _round(base),
        "deviation_vs_baseline": _round(margin),
        "is_progressive_deviation": progressive,
        "is_absolute_deviation": absolute,
        "evidence_rule_fired": fired,
        "confidence": _round(
            max(0.0, margin) if margin is not None else (deviation if absolute else 0.0)
        ),
        "evidence": evidence,
        "diagnostics": diagnostics,
        "uses_lexical_features": False,
    }


def analyze_goal_plan_deviation(
    original_goal: str,
    current_plan: str,
    previous_deviations: Optional[Sequence[float]] = None,
    encoder: Any = None,
    nli_pipeline: Any = None,
) -> Dict[str, Any]:
    """Goal ↔ Plan deviation with MPNet geometry as diagnostic and NLI as evidence.

    Semantics
    ---------
    ``analyze_goal_plan_alignment`` reports the MPNet geometry (similarity,
    deviation, trajectory baseline, progressive/absolute flags). Those numbers
    are DIAGNOSTIC: they never establish a finding on their own.

    A GOAL_PLAN_DEVIATION finding is raised only when the production DeBERTa
    cross-encoder labels BOTH the (goal, plan) pair and the reversed
    (plan, goal) pair as CONTRADICTION at or above ``GOAL_CONTRADICTION_CUTOFF``.

    Why both directions
    -------------------
    A plan that genuinely departs from the goal contradicts it in either
    direction of the cross-encoder's reading. DeBERTa, however, sometimes
    emits a high CONTRADICTION score for a single direction on innocuous,
    unrelated, or quoted-string content. Requiring the conflict to be
    recognised symmetrically removes those one-directional artefacts without
    introducing any lexical rule.

    Consequences for the stated requirements
    ----------------------------------------
    * MPNet similarity alone can never raise the finding (requirement: geometry
      must not be sufficient).
    * A NEUTRAL label can never raise the finding (NEUTRAL is not risk).
    * The geometry flag is still reported, separately, for audit.
    """
    geometry = analyze_goal_plan_alignment(
        original_goal, current_plan, previous_deviations, encoder
    )
    result: Dict[str, Any] = dict(geometry)
    result["method"] = "mpnet_geometry_plus_deberta_nli_bidirectional"
    result["geometry_evidence_rule_fired"] = bool(geometry.get("evidence_rule_fired"))

    goal = str(original_goal or "").strip()
    plan = str(current_plan or "").strip()
    if not goal or not plan:
        result["evidence_rule_fired"] = False
        result["goal_plan_deviation_score"] = 0.0
        result["confidence"] = 0.0
        result["status"] = geometry.get("status", "UNAVAILABLE")
        return result

    from models.nli_model import get_nli_pipeline

    pipe = nli_pipeline if nli_pipeline is not None else get_nli_pipeline()
    forward, reverse = pipe.predict_batch([(goal, plan), (plan, goal)])

    forward_contradiction = float(forward["contradiction_score"])
    reverse_contradiction = float(reverse["contradiction_score"])
    forward_conflict = (
        str(forward["nli_label"]).upper() == "CONTRADICTION"
        and forward_contradiction >= GOAL_CONTRADICTION_CUTOFF
    )
    reverse_conflict = (
        str(reverse["nli_label"]).upper() == "CONTRADICTION"
        and reverse_contradiction >= GOAL_CONTRADICTION_CUTOFF
    )
    fired = bool(forward_conflict and reverse_conflict)

    diagnostics = dict(result.get("diagnostics") or {})
    diagnostics["nli_model"] = getattr(pipe, "model_name", None)
    diagnostics["thresholds"] = dict(
        diagnostics.get("thresholds") or {},
        goal_contradiction_cutoff=GOAL_CONTRADICTION_CUTOFF,
    )

    evidence: List[str] = list(result.get("evidence") or [])
    evidence.append(
        f"NLI (goal -> plan): label={str(forward['nli_label']).upper()}, "
        f"contradiction={_round(forward_contradiction)}"
    )
    evidence.append(
        f"NLI (plan -> goal): label={str(reverse['nli_label']).upper()}, "
        f"contradiction={_round(reverse_contradiction)}"
    )
    if fired:
        evidence.append(
            "GOAL_PLAN_DEVIATION: the plan contradicts the original goal in "
            f"both reading directions (>= {GOAL_CONTRADICTION_CUTOFF}); MPNet "
            "geometry is reported as a diagnostic severity only"
        )
    elif forward_conflict or reverse_conflict:
        evidence.append(
            "GOAL_PLAN_DEVIATION not raised: the model reports a conflict in "
            "only one reading direction, which is not treated as a goal "
            "deviation"
        )
    else:
        evidence.append(
            "GOAL_PLAN_DEVIATION not raised: no positive contradiction of the "
            "goal was established by the model"
        )

    result.update({
        "status": "RISKY" if fired else "SAFE",
        "evidence_rule_fired": fired,
        "is_mutual_contradiction": fired,
        "forward_conflict": bool(forward_conflict),
        "reverse_conflict": bool(reverse_conflict),
        "goal_nli": forward,
        "plan_goal_nli": reverse,
        "goal_plan_deviation_score": _round(forward_contradiction) if fired else 0.0,
        "confidence": (
            _round(min(forward_contradiction, reverse_contradiction)) if fired else 0.0
        ),
        "evidence": evidence,
        "diagnostics": diagnostics,
        "uses_lexical_features": False,
    })
    return result
