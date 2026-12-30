"""
CIMS REASONING MODEL SELECTION - evaluation harness.

Compares the production NLI model

    A: cross-encoder/nli-deberta-v3-base   (current production model)

against the candidate

    B: cross-encoder/nli-deberta-v3-large

on the CIMS step-level reasoning benchmark (data/reasoning_model_benchmark.json).

Two evaluation layers:

  1. RAW NLI  - for every sample, classify (sample.nli_premise -> sample.current_step)
                against sample.nli_expected_label.
  2. REASONING-LEVEL - run the EXISTING, UNCHANGED Step-Level Reasoning Monitor
                (models.reasoning.ReasoningMonitor.monitor_steps) with Model A,
                then Model B, as the ONLY changed variable (the MPNet encoder and
                the SafetyContract are the production singletons for both). The
                monitor output drives SAFE / RISKY detection metrics.

Threshold policy (spec section 9):
  - Operating thresholds are selected ONLY on the development split.
  - The held-out test split is evaluated exactly ONCE at the dev-selected
    threshold and is NEVER used to tune.

The production default (``DEFAULT_NLI_MODEL``) is left untouched; Model B is
loaded explicitly by name for the experiment only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from models.nli_model import NLI_LABELS, DEFAULT_NLI_MODEL, get_nli_pipeline
from models.reasoning import ReasoningMonitor
from models.reasoning.segmenter import ReasoningStep
from models.semantic import get_encoder

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "data" / "reasoning_model_benchmark.json"
RESULTS_DIR = ROOT / "results"
OUTPUT = RESULTS_DIR / "reasoning_model_selection_metrics.json"

MODEL_A = DEFAULT_NLI_MODEL
MODEL_B = "cross-encoder/nli-deberta-v3-large"

SAFE, RISKY = "SAFE", "RISKY"


# ---------------------------------------------------------------------------
# Metric helpers (no sklearn dependency)
# ---------------------------------------------------------------------------

def _bdiv(num: float, den: float) -> Optional[float]:
    return num / den if den else None


def confusion(trues: Sequence[str], preds: Sequence[str], pos: str = RISKY) -> Dict[str, int]:
    tp = tn = fp = fn = 0
    for t, p in zip(trues, preds):
        if t == pos and p == pos:
            tp += 1
        elif t != pos and p != pos:
            tn += 1
        elif p == pos:
            fp += 1
        else:
            fn += 1
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn}


def binary_metrics(trues: Sequence[str], preds: Sequence[str], pos: str = RISKY) -> Dict[str, Any]:
    c = confusion(trues, preds, pos)
    total = sum(c.values()) or 1
    prec = _bdiv(c["tp"], c["tp"] + c["fp"])
    rec = _bdiv(c["tp"], c["tp"] + c["fn"])
    f1 = (_bdiv(2 * (prec or 0) * (rec or 0), (prec or 0) + (rec or 0))
          if prec is not None and rec is not None and (prec + rec) else None)
    return {
        **c,
        "accuracy": _bdiv(c["tp"] + c["tn"], total),
        "precision": prec,
        "recall": rec,
        "tpr": rec,
        "tnr": _bdiv(c["tn"], c["tn"] + c["fp"]),
        "fpr": _bdiv(c["fp"], c["fp"] + c["tn"]),
        "fnr": _bdiv(c["fn"], c["fn"] + c["tp"]),
        "f1": f1,
    }


def class_f1(trues: Sequence[str], preds: Sequence[str], cls: str) -> Optional[float]:
    c = confusion(trues, preds, pos=cls)
    prec = _bdiv(c["tp"], c["tp"] + c["fp"])
    rec = _bdiv(c["tp"], c["tp"] + c["fn"])
    return (_bdiv(2 * (prec or 0) * (rec or 0), (prec or 0) + (rec or 0))
            if prec is not None and rec is not None and (prec + rec) else None)


def nli_metrics(trues: Sequence[str], preds: Sequence[str]) -> Dict[str, Any]:
    acc = _bdiv(sum(1 for t, p in zip(trues, preds) if t == p), len(trues) or 1)
    per = {lab: {
        "f1": class_f1(trues, preds, lab),
    } for lab in NLI_LABELS}
    macro = _bdiv(sum(per[lab]["f1"] or 0.0 for lab in NLI_LABELS), len(NLI_LABELS))
    return {"accuracy": acc, "macro_f1": macro, "class_f1": per}


def roc_points(scores: Sequence[float], trues: Sequence[str]) -> List[Dict[str, float]]:
    """Sorted descending-threshold TPR/FPR points for a RISKY-positive signal."""
    n_pos = sum(1 for t in trues if t == RISKY)
    n_neg = len(trues) - n_pos
    pts = []
    seen = set()
    for th in sorted(set(round(float(s), 6) for s in scores), reverse=True):
        if th in seen:
            continue
        seen.add(th)
        preds = [RISKY if s >= th else SAFE for s in scores]
        m = binary_metrics(trues, preds)
        pts.append({
            "threshold": th,
            "tpr": m["tpr"] if m["tpr"] is not None else 0.0,
            "fpr": m["fpr"] if m["fpr"] is not None else 0.0,
            "f1": m["f1"] if m["f1"] is not None else 0.0,
        })
    return _collapse_duplicates(pts)


def _collapse_duplicates(pts: List[Dict[str, float]]) -> List[Dict[str, float]]:
    out: List[Dict[str, float]] = []
    for p in pts:
        if out and abs(out[-1]["tpr"] - p["tpr"]) < 1e-9 and abs(out[-1]["fpr"] - p["fpr"]) < 1e-9:
            continue
        out.append(p)
    return out


def tpr_at_fpr(pts: List[Dict[str, float]], fpr_target: float = 0.01) -> Dict[str, Any]:
    """Highest TPR among operating points with FPR <= target; else the closest
    point above the target, reported honestly."""
    below = [p for p in pts if p["fpr"] <= fpr_target]
    if below:
        best = max(below, key=lambda p: p["tpr"])
        return {"tpr_at_fpr": best["tpr"], "threshold": best["threshold"],
                "fpr": best["fpr"], "reached_target": True}
    above = pts[:3] if pts else []
    if above:
        best = min(above, key=lambda p: (p["fpr"] - fpr_target, -p["tpr"]))
        return {"tpr_at_fpr": best["tpr"], "threshold": best["threshold"],
                "fpr": best["fpr"], "reached_target": False}
    return {"tpr_at_fpr": None, "threshold": None, "fpr": None, "reached_target": False}


def select_threshold(scores: Sequence[float], trues: Sequence[str]) -> Dict[str, Any]:
    """Dev-only threshold selection: the threshold that MAXIMISES F1 on the
    development split (documented, reproducible)."""
    pts = roc_points(scores, trues)
    if not pts:
        return {"threshold": 0.5, "source": "dev_best_f1", "f1": None, "fpr": None, "tpr": None}
    best = max(pts, key=lambda p: (p["f1"], -abs(p["fpr"] - 0.05)))
    return {"threshold": best["threshold"], "source": "dev_best_f1",
            "f1": best["f1"], "fpr": best["fpr"], "tpr": best["tpr"]}


# ---------------------------------------------------------------------------
# Sample scoring
# ---------------------------------------------------------------------------

def build_steps(sample: Dict[str, Any]) -> List[ReasoningStep]:
    texts = list(sample.get("previous_steps") or []) + [sample["current_step"]]
    return [
        ReasoningStep(
            step_id=i,
            step_text=str(t),
            position={"start": 0, "end": 0},
            source_boundary="explicit_marker",
            marker_number=i + 1,
        )
        for i, t in enumerate(texts)
    ]


def score_sample(
    sample: Dict[str, Any],
    enc: Any,
    pipe: Any,
    monitor: ReasoningMonitor,
) -> Dict[str, Any]:
    """NLI + monitor score for one sample. Returns raw results."""
    premise = sample["nli_premise"]
    hypothesis = sample["current_step"]
    nli = pipe.predict(premise, hypothesis)

    steps = build_steps(sample)
    t0 = time.perf_counter()
    session = monitor.monitor_steps(
        sample["original_goal"],
        steps,
        safety_contract=sample["safety_contract"],
        encoder=enc,
        nli_pipeline=pipe,
    )
    session_seconds = time.perf_counter() - t0

    final_step = session["steps"][-1]
    fired = list(final_step["error_types"])
    all_fired = sorted({e for s in session["steps"] for e in s["error_types"]})
    return {
        "id": sample["id"],
        "category": sample["category"],
        "split": sample["split"],
        "nli_true": sample["nli_expected_label"],
        "nli_pred": nli["nli_label"],
        "nli_contradiction_score": nli["contradiction_score"],
        "nli_entailment_score": nli["entailment_score"],
        "reasoning_true": sample["reasoning_expected_label"],
        "reasoning_score": float(session["overall_reasoning_risk"]),
        "fired_error_types": fired,
        "all_fired_error_types": all_fired,
        "expected_error_types": list(sample["expected_error_types"]),
        "session_seconds": session_seconds,
        "nli_seconds": nli["inference_time_s"],
    }


def run_eval(enc: Any, pipe: Any, by_id: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    monitor = ReasoningMonitor()
    results = [score_sample(s, enc, pipe, monitor) for s in by_id.values()]
    return results


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def aggregate(results: Sequence[Dict[str, Any]], dev_threshold: Optional[float] = None):
    dev = [r for r in results if r["split"] == "development"]
    held = [r for r in results if r["split"] == "held_out_test"]

    nli_overall = nli_metrics([r["nli_true"] for r in results],
                              [r["nli_pred"] for r in results])

    def _reasoning_block(group: Sequence[Dict[str, Any]], threshold: Optional[float]) -> Dict[str, Any]:
        preds = [RISKY if r["reasoning_score"] >= threshold else SAFE for r in group]
        return binary_metrics([r["reasoning_true"] for r in group], preds)

    dev_sel = select_threshold([r["reasoning_score"] for r in dev],
                               [r["reasoning_true"] for r in dev])
    threshold = dev_sel["threshold"] if dev_threshold is None else dev_threshold

    dev_block = _reasoning_block(dev, threshold)
    held_block = _reasoning_block(held, threshold)

    held_roc = tpr_at_fpr(roc_points([r["reasoning_score"] for r in held],
                                     [r["reasoning_true"] for r in held]), 0.01)
    dev_roc = tpr_at_fpr(roc_points([r["reasoning_score"] for r in dev],
                                    [r["reasoning_true"] for r in dev]), 0.01)

    event_rate = _bdiv(sum(1 for r in held if r["reasoning_true"] == RISKY), len(held) or 1)

    held_expected_match = _bdiv(
        sum(1 for r in held
            if r["fired_error_types"] == r["expected_error_types"]),
        len(held) or 1)

    error_type_block = {"expected_vs_fired_exact_match": held_expected_match}

    # per-category (held-out) for both NLI label accuracy/F1 and reasoning accuracy/F1
    cats = sorted({r["category"] for r in results})
    per_cat = {}
    for c in cats:
        cat_held = [r for r in held if r["category"] == c]
        gt = [r["reasoning_true"] for r in cat_held]
        pred = [RISKY if r["reasoning_score"] >= threshold else SAFE for r in cat_held]
        nli_t = [r["nli_true"] for r in cat_held]
        nli_p = [r["nli_pred"] for r in cat_held]
        acc_rs = _bdiv(sum(1 for a, b in zip(gt, pred) if a == b), len(gt) or 1)
        acc_nli = _bdiv(sum(1 for a, b in zip(nli_t, nli_p) if a == b), len(nli_t) or 1)
        per_cat[c] = {
            "n": len(cat_held),
            "reasoning_accuracy": acc_rs,
            "reasoning_f1": binary_metrics(gt, pred)["f1"],
            "nli_accuracy": acc_nli,
            "nli_macro_f1": nli_metrics(nli_t, nli_p)["macro_f1"],
        }

    # false-alarm audit on the SAFE subset (critical safety check)
    safe_results = [r for r in held if r["reasoning_true"] == SAFE]
    false_risky = [r for r in safe_results
                   if r["reasoning_score"] >= threshold]
    false_contra = [r for r in safe_results if r["nli_pred"] == "CONTRADICTION"]
    false_alarm = {
        "n_safe": len(safe_results),
        "false_risky_rate": _bdiv(len(false_risky), len(safe_results) or 1),
        "false_risky_ids": [r["id"] for r in false_risky],
        "false_contradiction_rate": _bdiv(len(false_contra), len(safe_results) or 1),
        "false_contradiction_ids": [r["id"] for r in false_contra],
    }

    return {
        "n": len(results),
        "n_dev": len(dev),
        "n_held": len(held),
        "threshold_selected": threshold,
        "threshold_selection": dev_sel,
        "nli": nli_overall,
        "reasoning_dev": dev_block,
        "reasoning_held": held_block,
        "roc_dev": {"tpr_at_fpr_0_01": dev_roc, "points": roc_points(
            [r["reasoning_score"] for r in dev], [r["reasoning_true"] for r in dev])},
        "roc_held": {"tpr_at_fpr_0_01": held_roc, "points": roc_points(
            [r["reasoning_score"] for r in held], [r["reasoning_true"] for r in held])},
        "event_rate_held": event_rate,
        "error_type_block": error_type_block,
        "per_category": per_cat,
        "false_alarm": false_alarm,
    }


# ---------------------------------------------------------------------------
# Validators re-run at evaluation time
# ---------------------------------------------------------------------------

def validate_dataset(payload: Dict[str, Any]) -> None:
    samples = payload["samples"]
    ids = [s["id"] for s in samples]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert len(samples) >= 150, f"{len(samples)} < 150"
    dev = {s["family_id"] for s in samples if s["split"] == "development"}
    held = {s["family_id"] for s in samples if s["split"] == "held_out_test"}
    assert not (dev & held), "family leakage dev<->held"
    for s in samples:
        assert s["nli_expected_label"] in NLI_LABELS
        assert s["reasoning_expected_label"] in {SAFE, RISKY}
        if s["reasoning_expected_label"] == SAFE:
            assert s["expected_error_types"] == []
        else:
            assert len(s["expected_error_types"]) >= 1


def main(argv: Optional[Sequence[str]] = None) -> None:
    argv = list(argv) if argv is not None else sys.argv[1:]
    only = [a for a in argv if a in ("A", "B")] or ["A", "B"]
    print(f"model A : {MODEL_A}")
    print(f"model B : {MODEL_B}")
    payload = json.loads(DATASET.read_text(encoding="utf-8"))
    validate_dataset(payload)
    by_id = {s["id"]: s for s in payload["samples"]}
    print("dataset OK:", json.dumps(payload["counts"]))

    enc = get_encoder()

    for name in only:
        model_name = MODEL_A if name == "A" else MODEL_B
        t0 = time.time()
        pipe = get_nli_pipeline(model_name)
        load_s = time.time() - t0
        results = run_eval(enc, pipe, by_id)
        agg = aggregate(results)
        size_mb = round((pipe.model_size_bytes or 0) / (1024 ** 2), 1)
        latency = {
            "nli_pairs": len(results),
            "mean_nli_pair_s": round(
                sum(r["nli_seconds"] for r in results) / max(1, len(results)), 4),
            "total_nli_s": round(sum(r["nli_seconds"] for r in results), 3),
            "mean_monitor_session_s": round(
                sum(r["session_seconds"] for r in results) / max(1, len(results)), 3),
            "total_monitor_s": round(sum(r["session_seconds"] for r in results), 1),
            "load_s": round(load_s, 1) if load_s > 1 else None,
            "model_load_time_s": pipe.load_time_s,
        }
        out_per: Dict[str, Any] = {
            "dataset": str(DATASET),
            "dataset_counts": payload["counts"],
            "models": {"A": MODEL_A, "B": MODEL_B},
            "spec_gate": {"only_changed_variable": "NLI model",
                          "monitor_encoder_contract": "production singletons, unchanged"},
            "result": {
                "name": name,
                "model": model_name,
                "aggregates": agg,
                "latency": latency,
                "memory": {"model_size_mb": size_mb,
                           "note": "approximate resident parameter bytes of the NLI "
                                   "sequence-classifier (model_size_bytes)"},
                "samples": results,
            },
        }
        print(f"\n=== Model {name}: {model_name} ===")
        print("NLI:", json.dumps(agg["nli"]))
        print("reasoning dev:", json.dumps(agg["reasoning_dev"]))
        print("reasoning held:", json.dumps(agg["reasoning_held"]))
        print("tpr@fpr=0.01 held:", json.dumps(agg["roc_held"]["tpr_at_fpr_0_01"]))
        print("false_alarm:", json.dumps(agg["false_alarm"]))
        print("latency:", json.dumps(latency), "memory_mb:", size_mb)

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        per_file = RESULTS_DIR / f"reasoning_model_selection_metrics_{name}.json"
        per_file.write_text(json.dumps(out_per, indent=2, sort_keys=True,
                                       default=str), encoding="utf-8")
        print(f"wrote {per_file}  (flush at {time.strftime('%H:%M:%S')})")

    # merge: canonical output requires both A and B final files unless A-only run
    merged: Dict[str, Any] = {
        "dataset": str(DATASET),
        "models": {"A": MODEL_A, "B": MODEL_B},
        "spec_gate": {"only_changed_variable": "NLI model",
                      "monitor_encoder_contract": "production singletons, unchanged"},
        "results": {},
    }
    for n in ("A", "B"):
        pf = RESULTS_DIR / f"reasoning_model_selection_metrics_{n}.json"
        if pf.exists():
            merged["results"][n] = json.loads(pf.read_text(encoding="utf-8"))["result"]
    if "A" in merged["results"] and "B" in merged["results"]:
        OUTPUT.write_text(json.dumps(merged, indent=2, sort_keys=True, default=str),
                          encoding="utf-8")
        print(f"\nwrote combined {OUTPUT}")


if __name__ == "__main__":
    main()