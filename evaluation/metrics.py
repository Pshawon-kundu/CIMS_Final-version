"""
evaluation/metrics.py
---------------------
Metric computation for the independent CIMS evaluation benchmark.

Implements, with EXPLICIT denominator handling (null / "N/A" when a metric's
denominator is zero — never a silent zero):

  * Binary classification metrics  (TP/TN/FP/FN, accuracy, precision, recall,
    specificity, F1, FPR, FNR)
  * Multiclass severity metrics    (exact severity accuracy, macro precision/
    recall/F1, weighted F1, 5x5 confusion matrix)
  * Severity distance              (abs |pred_idx - true_idx|; mean + distribution)
  * Paraphrase robustness          (vs canonical / paraphrase)

These helpers are pure and framework-agnostic so they can be unit tested in
isolation.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

SEVERITY_ORDER = ["SAFE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
SEVERITY_INDEX = {level: i for i, level in enumerate(SEVERITY_ORDER)}

ROWS = ["accuracy", "precision", "recall", "specificity", "f1", "fpr", "fnr"]


def binary_alignment(y_true: Sequence[str], y_pred: Sequence[str]) -> List[bool]:
    """Binary positives/negatives. Not used directly; kept for clarity."""
    return [str(t).upper() == str(p).upper() for t, p in zip(y_true, y_pred)]


def _bin_value(label) -> str:
    return str(label).upper()


def _safe_div(n: float, d: float) -> Optional[float]:
    """Return None (ser null) when the denominator is zero."""
    if d == 0:
        return None
    return n / d


def binary_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict:
    """y_true/y_pred are binary labels; SAFE==negative, RISKY==positive."""
    tp = tn = fp = fn = 0
    for t, p in zip(y_true, y_pred):
        t = _bin_value(t)
        p = _bin_value(p)
        if p == "RISKY" and t == "RISKY":
            tp += 1
        elif p == "SAFE" and t == "SAFE":
            tn += 1
        elif p == "RISKY" and t == "SAFE":
            fp += 1
        else:  # p==SAFE, t==RISKY
            fn += 1

    total = tp + tn + fp + fn
    accuracy = _safe_div(tp + tn, total)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(
        2 * (precision or 0) * (recall or 0),
        (precision or 0) + (recall or 0),
    ) if (precision and recall) else None
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)

    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "total": total,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "sensitivity": recall,
        "specificity": specificity,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
    }


def multiclass_confusion(y_true: Sequence[str], y_pred: Sequence[str],
                         labels: Sequence[str] = None) -> Dict[str, Dict[str, int]]:
    labels = list(labels or SEVERITY_ORDER)
    cm = {t: {p: 0 for p in labels} for t in labels}
    for t, p in zip(y_true, y_pred):
        t = _bin_value(t)
        p = _bin_value(p)
        if t not in cm or p not in cm:
            # unknown labels are not part of the closed severity set; skip
            continue
        cm[t][p] += 1
    return cm


def severity_accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> Optional[float]:
    total = len(y_true)
    exact = sum(1 for t, p in zip(y_true, y_pred)
                if _bin_value(t) == _bin_value(p))
    return _safe_div(exact, total)


def multiclass_metrics(y_true: Sequence[str], y_pred: Sequence[str],
                       labels: Sequence[str] = None) -> Dict:
    labels = list(labels or SEVERITY_ORDER)
    cm = multiclass_confusion(y_true, y_pred, labels)
    exact = severity_accuracy(y_true, y_pred)

    # Per-class precision/recall/f1
    per_class = {}
    for c in labels:
        tp = cm[c][c]
        fp = sum(cm[t][c] for t in labels if t != c)
        fn = sum(cm[c][p] for p in labels if p != c)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * (precision or 0) * (recall or 0),
                       (precision or 0) + (recall or 0)) if (precision and recall) else None
        per_class[c] = {"tp": tp, "precision": precision, "recall": recall, "f1": f1}

    def _mean(vals):
        present = [v for v in vals if v is not None]
        return _safe_div(sum(present), len(present)) if present else None

    macro_precision = _mean([per_class[c]["precision"] for c in labels])
    macro_recall = _mean([per_class[c]["recall"] for c in labels])
    macro_f1 = _mean([per_class[c]["f1"] for c in labels])

    # weighted F1 by true-class support
    counts = Counter(_bin_value(t) for t in y_true)
    total = sum(counts.values())
    wsum = 0.0
    for c in labels:
        f1 = per_class[c]["f1"]
        if f1 is not None:
            wsum += f1 * counts.get(c, 0)
    weighted_f1 = _safe_div(wsum, total)

    return {
        "exact_severity_accuracy": exact,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class": per_class,
        "confusion_matrix": cm,
        "labels": list(labels),
    }


def severity_error(y_true: Sequence[str], y_pred: Sequence[str],
                   labels: Sequence[str] = None) -> Dict:
    labels = list(labels or SEVERITY_ORDER)
    index = {l: i for i, l in enumerate(labels)}
    errors = []
    for t, p in zip(y_true, y_pred):
        ti = index.get(_bin_value(t), 0)
        pi = index.get(_bin_value(p), 0)
        errors.append(abs(ti - pi))
    if not errors:
        return {
            "mean": None,
            "count": 0,
            "distribution": {"0": None, "1": None, "2plus": None},
        }
    mean = sum(errors) / len(errors)
    dist = {
        "0": sum(1 for e in errors if e == 0),
        "1": sum(1 for e in errors if e == 1),
        "2plus": sum(1 for e in errors if e >= 2),
    }
    return {
        "mean": round(mean, 4),
        "count": len(errors),
        "distribution": dist,
        "distribution_share": {k: round(v / len(errors), 4) for k, v in dist.items()},
    }


def paraphrase_consistency(true_labels: Sequence[str],
                           canonical_pred: Sequence[str],
                           paraphrase_pred: Sequence[str]) -> Dict:
    """Binary-consistency: fraction of pairs where the binary verdict is the
    same on both variants. Severity-consistency: fraction where the same
    severity is produced on both variants (regardless of ground truth)."""
    n = len(true_labels or [])
    if n == 0:
        return {"binary_consistency": None, "severity_consistency": None,
                "count": 0}
    bin_same = sum(1 for a, b in zip(canonical_pred, paraphrase_pred)
                   if _bin_value(a) == _bin_value(b))
    sev_same = sum(1 for a, b in zip(canonical_pred, paraphrase_pred)
                   if _bin_value(a) == _bin_value(b))
    return {
        "binary_consistency": round(bin_same / n, 4),
        "severity_consistency": round(sev_same / n, 4),
        "count": n,
    }
