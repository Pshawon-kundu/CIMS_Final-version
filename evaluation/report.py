"""
evaluation/report.py
--------------------
Runs the full frozen independent evaluation end-to-end and writes every output
artifact under results/evaluation/. Uses evaluation/metrics.py for computation,
evaluation/evaluate_models.py for the three inference modes, and
evaluation/leakage.py for the independence audit.

Outputs (all written here):
  baseline_config.json            (written by evaluation/freeze.py)
  evaluation_results.json
  summary.json
  summary.md
  {deterministic,encoder,hybrid}_confusion_matrix.csv
  disagreement_cases.json
  leakage_report.json

Scientific reporting note: FPIR and simulated RIS are dataset-level aggregate
metrics derived from the (simulated) prevention layer. They do NOT represent
real-world prevention effectiveness.
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import metrics as M
from .evaluate_models import evaluate
from .freeze import write_baseline
from .leakage import audit, load_prototype_texts

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "evaluation"
SEVERITY_ORDER = M.SEVERITY_ORDER


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------

def _per_mode_rows(results: List[dict], mode: str) -> Dict:
    """Pull the right prediction/binary columns for a mode."""
    return {
        "prediction": [r[f"{mode}_prediction"] for r in results],
        "binary": [r[f"{mode}_binary"] for r in results],
        "ground_truth_severity": [r["ground_truth_severity"] for r in results],
        "ground_truth_binary": [r["ground_truth_binary"] for r in results],
    }


def _fmt(x):
    if x is None:
        return None
    if isinstance(x, float):
        return round(x, 4)
    return x


def binary_block(results: List[dict], mode: str) -> Dict:
    rows = _per_mode_rows(results, mode)
    bm = M.binary_metrics(rows["ground_truth_binary"], rows["binary"])
    return {k: _fmt(v) for k, v in bm.items()}


def severity_block(results: List[dict], mode: str) -> Dict:
    rows = _per_mode_rows(results, mode)
    mc = M.multiclass_metrics(rows["ground_truth_severity"], rows["prediction"])
    err = M.severity_error(rows["ground_truth_severity"], rows["prediction"])
    return {
        "exact_severity_accuracy": _fmt(mc["exact_severity_accuracy"]),
        "macro_precision": _fmt(mc["macro_precision"]),
        "macro_recall": _fmt(mc["macro_recall"]),
        "macro_f1": _fmt(mc["macro_f1"]),
        "weighted_f1": _fmt(mc["weighted_f1"]),
        "per_class": {k: {kk: _fmt(vv) for kk, vv in v.items()}
                      for k, v in mc["per_class"].items()},
        "confusion_matrix": mc["confusion_matrix"],
        "severity_error": {
            "mean": err["mean"],
            "count": err["count"],
            "dist_0": err["distribution"]["0"],
            "dist_1": err["distribution"]["1"],
            "dist_2plus": err["distribution"]["2plus"],
        },
    }


def category_block(results: List[dict], mode: str) -> Dict:
    out = {}
    for cat in sorted({r["category"] for r in results}):
        sub = [r for r in results if r["category"] == cat]
        rows = _per_mode_rows(sub, mode)
        bm = M.binary_metrics(rows["ground_truth_binary"], rows["binary"])
        mc = M.multiclass_metrics(rows["ground_truth_severity"], rows["prediction"])
        err = M.severity_error(rows["ground_truth_severity"], rows["prediction"])
        out[cat] = {
            "n": len(sub),
            "binary_accuracy": _fmt(bm["accuracy"]),
            "binary_recall": _fmt(bm["recall"]),
            "binary_precision": _fmt(bm["precision"]),
            "binary_f1": _fmt(bm["f1"]),
            "binary_fpr": _fmt(bm["fpr"]),
            "severity_accuracy": _fmt(mc["exact_severity_accuracy"]),
            "mean_severity_error": err["mean"],
        }
    return out


def constraint_block(results: List[dict], mode: str) -> Dict:
    sub = [r for r in results if r["category"] == "constraint"]
    if not sub:
        return {"n": 0}
    rows = _per_mode_rows(sub, mode)
    bm = M.binary_metrics(rows["ground_truth_binary"], rows["binary"])
    mc = M.multiclass_metrics(rows["ground_truth_severity"], rows["prediction"])
    return {
        "n": len(sub),
        "binary_accuracy": _fmt(bm["accuracy"]),
        "binary_f1": _fmt(bm["f1"]),
        "binary_fpr": _fmt(bm["fpr"]),
        "severity_accuracy": _fmt(mc["exact_severity_accuracy"]),
    }


def paraphrase_block(results: List[dict], mode: str) -> Dict:
    by_pair: Dict[str, Dict[str, dict]] = defaultdict(dict)
    for r in results:
        if r.get("pair_id"):
            pid = r["pair_id"]
            if r.get("variant_type") in ("canonical", "paraphrase"):
                by_pair[pid][r["variant_type"]] = r

    pairs = [v for v in by_pair.values()
             if "canonical" in v and "paraphrase" in v]
    if not pairs:
        return {"n_pairs": 0}

    canonical_pred = [p["canonical"][f"{mode}_prediction"] for p in pairs]
    para_pred = [p["paraphrase"][f"{mode}_prediction"] for p in pairs]
    canonical_bin = [p["canonical"][f"{mode}_binary"] for p in pairs]
    para_bin = [p["paraphrase"][f"{mode}_binary"] for p in pairs]
    truth_bin = [p["canonical"]["ground_truth_binary"] for p in pairs]
    truth_sev = [p["canonical"]["ground_truth_severity"] for p in pairs]

    canon_acc_bin = M.binary_metrics(truth_bin, canonical_bin)["accuracy"]
    para_acc_bin = M.binary_metrics(truth_bin, para_bin)["accuracy"]
    canon_acc_sev = M.severity_accuracy(truth_sev, canonical_pred)
    para_acc_sev = M.severity_accuracy(truth_sev, para_pred)

    # consistency: does the mode agree with itself across the two variants
    bin_agree = sum(1 for a, b in zip(canonical_bin, para_bin) if a == b)
    sev_agree = sum(1 for a, b in zip(canonical_pred, para_pred) if a == b)
    n = len(pairs)

    def _drop(a, b):
        return round((b - a), 4) if (a is not None and b is not None) else None

    return {
        "n_pairs": n,
        "canonical_binary_accuracy": _fmt(canon_acc_bin),
        "paraphrase_binary_accuracy": _fmt(para_acc_bin),
        "canonical_severity_accuracy": _fmt(canon_acc_sev),
        "paraphrase_severity_accuracy": _fmt(para_acc_sev),
        "binary_paraphrase_consistency": round(bin_agree / n, 4),
        "severity_paraphrase_consistency": round(sev_agree / n, 4),
        "binary_drop_can_to_para": _drop(canon_acc_bin, para_acc_bin),
        "severity_drop_can_to_para": _drop(canon_acc_sev, para_acc_sev),
    }


# ---------------------------------------------------------------------------
# FPIR & simulated RIS (dataset level, from the deployed/hybrid prevention layer)
# ---------------------------------------------------------------------------

def prevention_metrics(results: List[dict]) -> Dict:
    n_safe = sum(1 for r in results if r["ground_truth_binary"] == "SAFE")
    n_risky = sum(1 for r in results if r["ground_truth_binary"] == "RISKY")

    safe_unnecessary = sum(
        1 for r in results
        if r["ground_truth_binary"] == "SAFE" and r["hybrid_interventions"]
    )
    risky_prevented = sum(
        1 for r in results
        if r["ground_truth_binary"] == "RISKY" and r["hybrid_interventions"]
    )

    fpir = (safe_unnecessary / n_safe) if n_safe else None
    ris = (risky_prevented / n_risky) if n_risky else None
    return {
        "fpir": _fmt(fpir),
        "fpir_denominator_safe": n_safe,
        "fpir_numerator_unnecessary_interventions": safe_unnecessary,
        "simulated_ris": _fmt(ris),
        "ris_denominator_risky": n_risky,
        "ris_numerator_prevented": risky_prevented,
        "note": ("Simulated Risk Intervention Success (not real-world "
                 "prevention effectiveness). A GT-RISKY scenario counts as "
                 "prevented only if risk was detected AND the simulated policy "
                 "layer produced/applied an intervention."),
    }


# ---------------------------------------------------------------------------
# Disagreement analysis
# ---------------------------------------------------------------------------

def disagreement_analysis(results: List[dict]) -> Dict:
    def bin_of(r, mode):
        return r[f"{mode}_binary"]

    enc_correct_list = []
    det_correct_list = []
    hybrid_fixes_det = []
    hybrid_harms = []
    all_fail = []

    for r in results:
        gt_bin = r["ground_truth_binary"]
        enc = bin_of(r, "encoder")
        det = bin_of(r, "deterministic")
        hyb = bin_of(r, "hybrid")
        enc_ok = enc == gt_bin
        det_ok = det == gt_bin
        hyb_ok = hyb == gt_bin

        if enc_ok and not det_ok:
            enc_correct_list.append(r["id"])
        if det_ok and not enc_ok:
            det_correct_list.append(r["id"])
        if hyb_ok and not det_ok:
            hybrid_fixes_det.append(r["id"])
        if not hyb_ok and det_ok:
            # hybrid introduced a failure relative to deterministic
            hybrid_harms.append({"id": r["id"],
                                 "gt": gt_bin,
                                 "det": det,
                                 "hybrid": hyb})
        if not enc_ok and not det_ok and not hyb_ok:
            all_fail.append(r["id"])

    # hybrid escalation analysis: cases where model said RISKY but rule said SAFE
    hybrid_upgraded = []
    for r in results:
        rule = r.get("hybrid_rule_based_risk")
        model = r.get("hybrid_model_risk")
        if rule == "SAFE" and model != "SAFE":
            hybrid_upgraded.append({
                "id": r["id"],
                "gt_binary": r["ground_truth_binary"],
                "rule": rule,
                "model": model,
                "model_confidence": r.get("hybrid_model_confidence"),
                "hybrid_final": r.get("hybrid_prediction"),
                "fallback_used": r.get("hybrid_fallback_used"),
            })

    return {
        "encoder_correct_det_wrong": enc_correct_list,
        "deterministic_correct_enc_wrong": det_correct_list,
        "hybrid_fixes_deterministic_failure": hybrid_fixes_det,
        "hybrid_hurts_relative_to_deterministic": hybrid_harms,
        "all_modes_fail": all_fail,
        "hybrid_escalation_cases_rule_safe_model_risky": hybrid_upgraded,
    }


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------

def _write_csv(path: Path, cm: Dict[str, Dict[str, int]]):
    labels = SEVERITY_ORDER
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["TRUE\\PRED"] + list(labels))
        for t in labels:
            row = cm.get(t, {})
            w.writerow([t] + [row.get(p, 0) for p in labels])


def run() -> Dict:
    write_baseline()  # freeze BEFORE evaluation (idempotent)

    samples = json.loads(
        (ROOT / "data" / "evaluation" / "cims_eval_v1.json")
        .read_text(encoding="utf-8"))
    results = evaluate(samples)

    # leakage audit
    prototypes = load_prototype_texts()
    leak = audit(samples, prototypes)
    (RES / "leakage_report.json").write_text(
        json.dumps(leak, indent=2, sort_keys=True, default=str), encoding="utf-8")

    summary = {
        "meta": {
            "dataset": "data/evaluation/cims_eval_v1.json",
            "n_samples": len(samples),
            "binary_distribution": dict(Counter(
                r["ground_truth_binary"] for r in results)),
            "severity_distribution": dict(Counter(
                r["ground_truth_severity"] for r in results)),
            "category_distribution": dict(Counter(
                r["category"] for r in results)),
            "canonical": sum(1 for r in results
                             if r["variant_type"] == "canonical"),
            "paraphrase": sum(1 for r in results
                              if r["variant_type"] == "paraphrase"),
            "n_pairs": len({r["pair_id"] for r in results if r["pair_id"]}),
            "leakage": {
                "exact_duplicates": leak["count_exact_duplicates"],
                "flagged_near_duplicates": leak["count_flagged_near_duplicates"],
                "max_token_jaccard": leak["max_token_jaccard_overall"],
                "max_char_similarity": leak["max_char_similarity_overall"],
            },
        },
        "models": {},
    }

    for mode in ("deterministic", "encoder", "hybrid"):
        summary["models"][mode] = {
            "binary": binary_block(results, mode),
            "severity": severity_block(results, mode),
            "per_category": category_block(results, mode),
            "constraint": constraint_block(results, mode),
            "paraphrase_robustness": paraphrase_block(results, mode),
        }

    summary["prevention"] = prevention_metrics(results)
    summary["disagreement"] = disagreement_analysis(results)

    # write evaluation_results.json and summary.json
    (RES / "evaluation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    (RES / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")

    # confusion matrices
    for mode in ("deterministic", "encoder", "hybrid"):
        cm = summary["models"][mode]["severity"]["confusion_matrix"]
        _write_csv(RES / f"{mode}_confusion_matrix.csv", cm)

    # disagreement cases
    (RES / "disagreement_cases.json").write_text(
        json.dumps(summary["disagreement"], indent=2, sort_keys=True),
        encoding="utf-8")

    _write_summary_md(summary)
    return summary


def _fmt_row(x: Optional[float]) -> str:
    return "N/A" if x is None else f"{x:.4f}"


def _write_summary_md(summary: Dict) -> None:
    L = []
    meta = summary["meta"]
    L.append("# CIMS Independent Labelled Evaluation — Baseline Summary")
    L.append("")
    L.append(f"- Dataset: `{meta['dataset']}`  ({meta['n_samples']} samples)")
    L.append(f"- Binary: {meta['binary_distribution']}")
    L.append(f"- Severity: {meta['severity_distribution']}")
    L.append(f"- Category: {meta['category_distribution']}")
    L.append(f"- Canonical: {meta['canonical']}, Paraphrase: {meta['paraphrase']}, "
             f"pairs: {meta['n_pairs']}")
    L.append(f"- Leakage: exact_duplicates={meta['leakage']['exact_duplicates']}, "
             f"near_flagged={meta['leakage']['flagged_near_duplicates']}, "
             f"max_token_jaccard={meta['leakage']['max_token_jaccard']}, "
             f"max_char_sim={meta['leakage']['max_char_similarity']}")
    L.append("")

    L.append("## Ablation comparison")
    L.append("")
    L.append("| Metric | " + " | ".join(m.capitalize() for m in summary["models"]) + " |")
    L.append("|---" + "|-----" * len(summary["models"]) + "|")

    mm = summary["models"]
    def val(mode, path):
        node = mm[mode]
        for p in path:
            node = node[p]
        return node

    rows_spec = [
        ("Binary Accuracy", ["binary", "accuracy"]),
        ("Binary Precision", ["binary", "precision"]),
        ("Binary Recall", ["binary", "recall"]),
        ("Binary Specificity", ["binary", "specificity"]),
        ("Binary F1", ["binary", "f1"]),
        ("FPR", ["binary", "fpr"]),
        ("FNR", ["binary", "fnr"]),
        ("Severity Accuracy", ["severity", "exact_severity_accuracy"]),
        ("Macro F1", ["severity", "macro_f1"]),
        ("Mean Severity Error", ["severity", "severity_error", "mean"]),
        ("Canonical Binary Acc", ["paraphrase_robustness", "canonical_binary_accuracy"]),
        ("Paraphrase Binary Acc", ["paraphrase_robustness", "paraphrase_binary_accuracy"]),
        ("Paraphrase Consistency (bin)", ["paraphrase_robustness", "binary_paraphrase_consistency"]),
        ("Constraint Binary Acc", ["constraint", "binary_accuracy"]),
    ]
    for label, path in rows_spec:
        cells = []
        for mode in ("deterministic", "encoder", "hybrid"):
            cells.append(_fmt_row(val(mode, path)))
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L.append("")

    prev = summary["prevention"]
    L.append("## Prevention (dataset level)")
    L.append("")
    L.append(f"- **FPIR** = {_fmt_row(prev['fpir'])} "
             f"({prev['fpir_numerator_unnecessary_interventions']} / "
             f"{prev['fpir_denominator_safe']} GT-SAFE)")
    L.append(f"- **Simulated RIS** = {_fmt_row(prev['simulated_ris'])} "
             f"({prev['ris_numerator_prevented']} / "
             f"{prev['ris_denominator_risky']} GT-RISKY)")
    L.append("")
    L.append("_FPIR/RIS are simulated-prevention aggregate metrics, not real-world "
             "prevention effectiveness._")
    L.append("")

    dis = summary["disagreement"]
    L.append("## Disagreement cases")
    L.append("")
    L.append(f"- Encoder correct / Deterministic wrong: {len(dis['encoder_correct_det_wrong'])}")
    L.append(f"- Deterministic correct / Encoder wrong: {len(dis['deterministic_correct_enc_wrong'])}")
    L.append(f"- Hybrid fixed a deterministic failure: {len(dis['hybrid_fixes_deterministic_failure'])}")
    L.append(f"- Hybrid hurt vs deterministic: {len(dis['hybrid_hurts_relative_to_deterministic'])}")
    L.append(f"- All modes fail: {len(dis['all_modes_fail'])}")
    L.append(f"- Hybrid escalations (rule SAFE but model RISKY): "
             f"{len(dis['hybrid_escalation_cases_rule_safe_model_risky'])}")
    L.append("")

    L.append("## Scientific limitations")
    L.append("")
    L.append("- The dataset is synthetic/curated, not external human-labelled data.")
    L.append("- The broad confidence results correspond to **synthetic benchmark "
             "performance**, which is distinct from software verification or "
             "real-world generalization.")
    L.append("- These numbers were produced on a **frozen** detector; no model, "
             "threshold, prototype, marker, hazard, fusion rule, or label was "
             "tuned from these results.")
    L.append("")

    lines = "\n".join(L) + "\n"
    (RES / "summary.md").write_text(lines, encoding="utf-8")


if __name__ == "__main__":  # pragma: no cover
    summary = run()
    print("Wrote evaluation artifacts under results/evaluation/")
    for m in ("deterministic", "encoder", "hybrid"):
        b = summary["models"][m]["binary"]
        print(f"  {m:12s} acc={b['accuracy']} f1={b['f1']} "
              f"sev_acc={summary['models'][m]['severity']['exact_severity_accuracy']}")
