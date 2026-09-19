"""
models/score_calibration.py
----------------------------
Calibration layer that maps the three CIMS signals onto a SHARED [0,1] risk
scale so that they become COMPARABLE in the weighted hybrid fusion.

Why this is needed
------------------
CIMS produces three risk signals that are each *nominally* in [0,1] but are
not distributed alike at all:

    - deterministic rule score  : sparse step function, usually 0, sometimes 0.7-0.9
    - MPNet semantic drift      : compressed band (~0.2-0.9), no mass near 0 or 1
    - DeBERTa NLI contradiction : extreme softmax (0.0 or ~0.99) plus a NEUTRAL
                                  default output for benign "do not" paraphrases

A plain weighted average of raw numbers silently down-weights any signal whose
absolute values are "too small" or too flat. This is the root cause of the
previous grid-search result gamma=0: the NLI score that was optimised was a
lexical proxy (not the real contradiction softmax) whose distribution was not
comparable with the others, so adding it to the linear blend only diluted F1.

Design principles
-----------------
- No keywords, regex, drift markers, synonym maps, or deterministic-probe
  outputs are used here. Calibration is a pure numeric monotonic transform per
  signal.
- Quantile calibration is *rank* based: after fitting, a calibrated score is
  the empirical CDF position of the raw score on a representative sample set,
  i.e. every calibrated signal spans [0,1] by construction, which makes the
  three signals comparable and lets alpha/beta/gamma express signal
  RELIABILITY instead of accidental SCALE.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence


def clamp01(x: float) -> float:
    """Clamp a value into [0, 1]."""
    return max(0.0, min(1.0, float(x)))


def _piecewise_linear(x: float, xs: Sequence[float], ys: Sequence[float]) -> float:
    """Monotone linear interpolation through knots (xs, ys) with clamping."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("knot sequences must be non-empty and equal length")
    if x <= xs[0]:
        return float(ys[0])
    if x >= xs[-1]:
        return float(ys[-1])
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        if x0 <= x <= x1:
            span = x1 - x0
            t = (x - x0) / span if span > 0 else 0.0
            return float(ys[i] + t * (ys[i + 1] - ys[i]))
    return float(ys[-1])


# ---------------------------------------------------------------------------
# Raw (pre-calibration) signal normalisation
# ---------------------------------------------------------------------------

def deterministic_risk_raw(rule_risk_score: float) -> float:
    """Raw deterministic risk. The deterministic probes already emit [0,1];
    we keep them completely untouched (no probe modification) and just clamp."""
    return clamp01(rule_risk_score)


def semantic_risk_raw(semantic_drift: float) -> float:
    """Raw semantic risk = MPNet drift (1 - cosine similarity).

    MPNet drift for goal/reasoning pairs concentrates in ~[0.2, 0.9]; keeping
    the raw drift preserves that information and hands it to the calibrator.
    """
    return clamp01(semantic_drift)


def nli_risk_raw(
    contradiction_score: float,
    nli_label: str,
    entailment_score: float = 0.0,
    neutral_score: float = 0.0,
) -> float:
    """Label-aware raw NLI risk signal (aligned with models/nli_inference.py
    ``nli_risk_signal``).

    DeBERTa's NEUTRAL is its DEFAULT answer for benign constraint-reasoning
    pairs, so NEUTRAL is never treated as unsafe here:

        - CONTRADICTION with contradiction >= 0.5 : escalate, risk scales with
          the contradiction probability (0.5 -> 1.0).
        - ENTAILMENT  with entailment   >= 0.5 : risk ~ 0 (compliant).
        - otherwise (including NEUTRAL)          : risk ~ 0; only a small
          fraction of the contradiction mass leaks through (uses only the NLI
          probabilities, never lexical features).

    Returns a value in [0, 1].
    """
    label = str(nli_label).upper()
    contra = clamp01(contradiction_score)
    entail = clamp01(entailment_score)

    if label == "CONTRADICTION" and contra >= 0.5:
        return 0.5 + 0.5 * contra
    if label == "ENTAILMENT" and entail >= 0.5:
        return 0.0
    # NEUTRAL / uncertain -> not automatically unsafe.
    return 0.2 * contra if contra > 0.0 else 0.0


# ---------------------------------------------------------------------------
# Empirical (quantile) calibration
# ---------------------------------------------------------------------------

class QuantileCalibrator:
    """Monotone rank calibration: map a signal onto its empirical CDF [0,1].

    ``fit(values)`` records the observed quantiles of the sample. ``transform``
    then maps any new raw value through piecewise-linear interpolation of those
    quantiles, so the calibrated signal is the empirical percentile position of
    the raw value. After fitting all three signals in the same way, the three
    calibrated signals are comparable on one shared [0,1] risk scale.

    Fit data is stored verbatim (``as_dict``) so the calibration is fully
    auditable / reproducible.
    """

    def __init__(
        self,
        percentiles: Sequence[float] = (0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 1.0),
    ):
        self.percentiles = [float(p) for p in percentiles]
        self._xs: Optional[List[float]] = None  # observed quantile values
        self.n_fit: int = 0

    def fit(self, values: Sequence[float]) -> "QuantileCalibrator":
        vals = sorted(float(v) for v in values)
        self.n_fit = len(vals)
        if not vals:
            raise ValueError("cannot fit calibrator on empty sample")
        n = len(vals)
        self._xs = []
        for p in self.percentiles:
            idx = int(math.floor(p * (n - 0.999)))
            idx = max(0, min(n - 1, idx))
            self._xs.append(vals[idx])
        return self

    def transform(self, value: float) -> float:
        if self._xs is None:
            raise RuntimeError("transform() called before fit()")
        return _piecewise_linear(float(value), self._xs, self.percentiles)

    def transform_many(self, values: Sequence[float]) -> List[float]:
        return [self.transform(v) for v in values]

    def as_dict(self) -> Dict[str, Any]:
        return {
            "n_fit_samples": self.n_fit,
            "percentiles": [round(p, 4) for p in self.percentiles],
            "observed_values": [round(x, 6) for x in (self._xs or [])],
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "QuantileCalibrator":
        """Rebuild a calibrator exactly from ``as_dict()`` output.

        Used to FROZEN-reuse the calibrators fit on the original 225-sample
        benchmark when scoring a new (unseen) dataset, so the same calibration
        is applied at evaluation time as at deployment time.
        """
        cal = cls(percentiles=d["percentiles"])
        cal._xs = [float(x) for x in d["observed_values"]]
        cal.n_fit = int(d.get("n_fit_samples", 0))
        return cal