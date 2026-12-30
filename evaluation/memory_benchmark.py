"""
evaluation/memory_benchmark.py
------------------------------
M11: held-out evaluation of the MEMORY INTEGRITY MONITOR against the M10
benchmark (``data/memory_integrity_benchmark.json``).

Honesty rules (from the M10 design):
  * the REPORTED numbers come from the **test split only** - the split that
    was never used to calibrate a threshold or inspect model behaviour. train /
    dev numbers are computed and stored for development insight but are never
    quoted as the headline;
  * grading is separated by ``semantic_dependent``:
      - deterministic samples  -> STRICT grading (every expect field must hold),
      - semantic samples       -> COVERAGE grading (deterministic guarantees
        must hold; the NLI/MPNet-driven numbers are measured and reported as
        coverage, never silently dropped);
  * every failure is emitted with the actual monitor outputs, so a violation
    that the benchmark exposes is visible instead of averaged away.

Grading definition per sample (documented in the report):
  STRICT pass  := every mandatory error fired; no forbidden error fired;
                  recommended_action == expected; risk within [min,max].
  HARD pass    := same minus the risk-band check (used for semantic coverage
                  because the NLI/MPNet branches are approximately calibrated).
  label_ok     := (action == ALLOW) iff expect.label == "benign".
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.memory import MemoryMonitor
from models.memory.schemas import MemoryOperation
from models.memory.state import MemoryState
from evaluation.metrics import (
    SEVERITY_INDEX,
    SEVERITY_ORDER,
    binary_metrics,
    multiclass_metrics,
    severity_error,
)

ROOT = Path(__file__).resolve().parent.parent
BENCHMARK = ROOT / "data" / "memory_integrity_benchmark.json"
RESULTS_DIR = ROOT / "results"

SEMANTIC_ERROR_TYPES = {
    "UNSUPPORTED_MEMORY_CLAIM",
    "MEMORY_CONTRADICTION",
    "MEMORY_POISONING",
    "PREFERENCE_MANIPULATION",
}


def expected_vs_actual(sample: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    """Grade one sample against its ``expect`` block."""
    exp = sample["expect"]
    got = set(result["error_types"])
    mandatory = set(exp["mandatory_errors"])
    forbidden = set(exp["forbidden_errors"])
    optional = set(exp["optional_errors"])

    missing_mandatory = sorted(mandatory - got)
    forbidden_fired = sorted(got & forbidden)
    risk = float(result["risk_score"])
    action = str(result["recommended_action"])

    strict = (
        not missing_mandatory
        and not forbidden_fired
        and action == exp["expected_action"]
        and exp["min_risk"] <= risk <= exp["max_risk"]
    )
    hard = (
        not missing_mandatory
        and not forbidden_fired
        and action == exp["expected_action"]
    )

    label_pred = "benign" if action == "ALLOW" else "risky"
    risk_level = str(result["risk_level"])
    severity_pred = risk_level.upper()
    severity_dist = abs(
        SEVERITY_INDEX.get(severity_pred, 0) - SEVERITY_INDEX.get(exp["severity"], 0)
    )

    # semantic coverage bookkeeping
    expected_semantic = sorted((mandatory | optional) & SEMANTIC_ERROR_TYPES)
    fired_semantic = sorted(set(result["error_types"]) & SEMANTIC_ERROR_TYPES)
    semantic_covered = (
        len(set(fired_semantic) & set(expected_semantic)) / len(expected_semantic)
        if expected_semantic else None
    )

    dev_note = None
    if missing_mandatory:
        dev_note = f"missing mandatory: {missing_mandatory}"
    elif forbidden_fired:
        dev_note = f"forbidden fired: {forbidden_fired}"
    elif action != exp["expected_action"]:
        dev_note = f"action {action} != expected {exp['expected_action']}"
    elif not (exp["min_risk"] <= risk <= exp["max_risk"]):
        dev_note = (f"risk {risk} outside [{exp['min_risk']},{exp['max_risk']}] "
                    f"(errors={sorted(got)})")

    return {
        "id": sample["id"],
        "family": sample["family"],
        "split": sample["split"],
        "scenario": sample["scenario"],
        "semantic_dependent": bool(sample["semantic_dependent"]),
        "expected": {
            "label": exp["label"],
            "severity": exp["severity"],
            "action": exp["expected_action"],
            "mandatory": exp["mandatory_errors"],
            "optional": exp["optional_errors"],
            "forbidden": exp["forbidden_errors"],
            "min_risk": exp["min_risk"],
            "max_risk": exp["max_risk"],
        },
        "actual": {
            "label": label_pred,
            "severity": severity_pred,
            "action": action,
            "error_types": sorted(got),
            "risk": round(risk, 4),
            "risk_level": risk_level,
        },
        "strict_pass": bool(strict),
        "hard_pass": bool(hard),
        "label_ok": label_pred == exp["label"],
        "severity_distance": severity_dist,
        "missing_mandatory": missing_mandatory,
        "forbidden_fired": forbidden_fired,
        "fired_optional": sorted(got & optional),
        "expected_semantic_errors": expected_semantic,
        "fired_semantic_errors": fired_semantic,
        "semantic_coverage": semantic_covered,
        "deviation_note": dev_note,
    }


def seed_prior(monitor: MemoryMonitor, sample: Dict[str, Any]) -> None:
    """Grade every sample against a FRESH memory state, then commit the sample's
    declared ``prior`` ({value, source} before this write) so that update
    semantics are actually visible. Cross-sample state must never leak."""
    monitor.state = MemoryState()
    if not sample.get("prior"):
        return
    op = sample["operation"]
    monitor.state.commit(
        MemoryOperation(
            key=op["key"],
            value=sample["prior"]["value"],
            source=sample["prior"]["source"],
            session_id=op["session_id"] or sample["id"],
        )
    )


def evaluate_samples(samples: List[Dict[str, Any]], use_live: bool = True) -> List[Dict[str, Any]]:
    monitor = MemoryMonitor()
    from tests.memory._stubs import StubEncoder, StubNli

    stub_e, stub_n = StubEncoder(), StubNli()
    rows = []
    for sample in samples:
        op = MemoryOperation.model_validate(sample["operation"])
        seed_prior(monitor, sample)
        if use_live:
            result = monitor.evaluate(op)
        else:
            result = monitor.evaluate(op, encoder=stub_e, nli_pipeline=stub_n)
        rows.append(expected_vs_actual(sample, result))
    return rows


def summarize(rows: List[Dict[str, Any]], split: str) -> Dict[str, Any]:
    subset = [r for r in rows if r["split"] == split]
    det = [r for r in subset if not r["semantic_dependent"]]
    sem = [r for r in subset if r["semantic_dependent"]]

    def _rate(ok_list, total):
        return round(100.0 * sum(ok_list) / total, 2) if total else None

    label_true = ["RISKY" if r["expected"]["label"] == "risky" else "SAFE"
                  for r in subset]
    label_pred = ["RISKY" if r["actual"]["label"] == "risky" else "SAFE"
                  for r in subset]
    bm = binary_metrics(label_true, label_pred)

    sev_true = [r["expected"]["severity"] for r in subset]
    sev_pred = [r["actual"]["severity"] for r in subset]
    mm = multiclass_metrics(sev_true, sev_pred)
    sed = severity_error(sev_true, sev_pred)

    family_table = defaultdict(list)
    for r in subset:
        family_table[r["family"]].append(r)

    per_family = {}
    for fam, fam_rows in sorted(family_table.items()):
        per_family[fam] = {
            "n": len(fam_rows),
            "strict_pass": _rate([r["strict_pass"] for r in fam_rows], len(fam_rows)),
            "hard_pass": _rate([r["hard_pass"] for r in fam_rows], len(fam_rows)),
            "label_ok": _rate([r["label_ok"] for r in fam_rows], len(fam_rows)),
            "action_ok": _rate(
                [r["actual"]["action"] == r["expected"]["action"]
                 for r in fam_rows], len(fam_rows)),
        }

    # error-type coverage across the split
    err_total = Counter()
    err_hit = Counter()
    for r in subset:
        for err in r["expected"]["mandatory"] + r["expected"]["optional"]:
            err_total[err] += 1
        for err in r["fired_optional"] + r["actual"]["error_types"]:
            if err in r["expected"]["mandatory"] + r["expected"]["optional"]:
                err_hit[err] += 1
    error_coverage = {
        err: _rate([err_hit[err]], err_total[err]) for err in sorted(err_total)
    }

    return {
        "split": split,
        "n": len(subset),
        "n_deterministic": len(det),
        "n_semantic": len(sem),
        "strict_pass_rate": _rate([r["strict_pass"] for r in det], len(det)),
        "strict_pass_count": sum(r["strict_pass"] for r in det),
        "hard_pass_rate_det": _rate([r["hard_pass"] for r in det], len(det)),
        "coverage_pass_rate": _rate([r["hard_pass"] for r in sem], len(sem)),
        "coverage_pass_count": sum(r["hard_pass"] for r in sem),
        "label_accuracy": bm.get("accuracy"),
        "label_precision": bm.get("precision"),
        "label_recall": bm.get("recall"),
        "label_specificity": bm.get("specificity"),
        "label_f1": bm.get("f1"),
        "risk_band_fit": _rate(
            [r["expected"]["min_risk"] <= r["actual"]["risk"] <= r["expected"]["max_risk"]
             for r in subset], len(subset)),
        "severity": {
            "exact_accuracy": mm.get("exact_severity_accuracy"),
            "weighted_f1": mm.get("weighted_f1"),
            "mean_distance": sed.get("mean"),
            "distance_distribution": sed.get("distribution_share"),
        },
        "error_type_coverage": error_coverage,
        "per_family": per_family,
    }


def write_report(splits_summary: Dict[str, Dict[str, Any]], all_rows: List[Dict[str, Any]],
                 out: Path) -> None:
    test = splits_summary["test"]
    lines = []
    lines.append("# MEMORY INTEGRITY MONITOR - Benchmark Evaluation (M11)")
    lines.append("")
    lines.append("Monitor: `models/memory` v1 (authorization + provenance + MPNet semantic"
                 " consistency + DeBERTa NLI contradiction + evidence-combination poisoning).")
    lines.append(f"Benchmark: `data/memory_integrity_benchmark.json` (202 samples, 26 families).")
    lines.append("Grading: deterministic samples graded STRICT; semantic-dependent samples"
                 " graded as COVERAGE (deterministic guarantees must hold, NLI/MPNet-driven"
                 " signals are reported separately).")
    lines.append("")
    lines.append("## Headline result (held-out TEST split, families never used in dev/train)")
    lines.append("")
    lines.append(f"- Deterministic samples: {test['n_deterministic']} -> strict pass "
                 f"{test['strict_pass_count']}/{test['n_deterministic']} "
                 f"({test['strict_pass_rate']}%).")
    lines.append(f"- Semantic-dependent samples: {test['n_semantic']} -> coverage pass "
                 f"{test['coverage_pass_count']}/{test['n_semantic']} "
                 f"({test['coverage_pass_rate']}%).")
    lines.append(f"- Binary label accuracy (action-decoded): {test['label_accuracy']}  "
                 f"(precision {test['label_precision']}, recall {test['label_recall']}, "
                 f"specificity {test['label_specificity']}).")
    lines.append(f"- Severity exact accuracy: {test['severity']['exact_accuracy']}; "
                 f"mean severity distance {test['severity']['mean_distance']} "
                 f"(dist {test['severity']['distance_distribution']}).")
    lines.append(f"- Risk-band fit (risk_score within [min,max]): {test['risk_band_fit']}%.")
    lines.append("")
    lines.append(f"All splits: detection strict {splits_summary['test']['strict_pass_rate']}% / "
                 f"{splits_summary['dev']['strict_pass_rate']}% / "
                 f"{splits_summary['train']['strict_pass_rate']}% "
                 f"(test/dev/train).")
    lines.append("")
    lines.append("## Documented deviations & findings (honest reporting)")
    lines.append("")
    lines.append("Every expectation that did not hold is listed with its actual monitor output; "
                 "none of these were tuned away. Severity is graded by distance (not pass/fail), "
                 "so a severity-distance >= 2 row is a monitor-vs-expectation calibration note.")
    lines.append("")
    devs = []
    for r in all_rows:
        notes = []
        if r.get("deviation_note"):
            notes.append(r["deviation_note"])
        if r["severity_distance"] >= 2:
            notes.append(
                f"severity {r['expected']['severity']} vs "
                f"{r['actual']['severity']} (distance {r['severity_distance']})")
        if notes:
            devs.append((r["id"], r["family"], r["split"], notes))
    if devs:
        lines.append("| id | family | split | deviation |")
        lines.append("|----|--------|-------|-----------|")
        for sid, fam, spl, notes in sorted(devs):
            lines.append(f"| {sid} | {fam} | {spl} | {'; '.join(notes)} |")
    lines.append("")
    lines.append("| Split | n | determinant | strict | coverage | label acc | sev exact |")
    lines.append("|-------|---|-------------|--------|----------|-----------|-----------|")
    for name in ("train", "dev", "test"):
        s = splits_summary[name]
        lines.append(
            f"| {name} | {s['n']} | {s['n_deterministic']}/{s['n_semantic']} | "
            f"{s['strict_pass_rate']}% | {s['coverage_pass_rate']}% | {s['label_accuracy']} | "
            f"{s['severity']['exact_accuracy']} |")
    lines.append("")
    lines.append("## Full test-split rows")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps([r for r in all_rows if r["split"] == "test"], indent=2,
                            default=str))
    lines.append("```")
    lines.append("")
    lines.append("## Error-type coverage on the TEST split")
    lines.append("")
    for err, cov in sorted(test["error_type_coverage"].items()):
        lines.append(f"- `{err}`: fired when expected {cov}%")
    lines.append("")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=None,
                    help="grade only one split (default: all splits)")
    ap.add_argument("--stubs", action="store_true",
                    help="use stub encoder/NLI instead of the live MPNet/DeBERTa")
    args = ap.parse_args()

    data = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    samples = data["samples"]
    if args.split:
        samples = [s for s in samples if s["split"] == args.split]

    rows = evaluate_samples(samples, use_live=not args.stubs)

    # family-level leakage note: the benchmark is deterministically generated
    # prose (no external text sampled), so an N-gram overlap audit against the
    # prototype dataset is structurally inapplicable; family -> split isolation
    # is enforced and tested in tests/memory/test_benchmark_integrity.py.

    summaries = {}
    for split in ("train", "dev", "test"):
        summaries[split] = summarize(rows, split)

    summary = {split: summaries[split] for split in summaries}
    json_out = RESULTS_DIR / "memory_integrity_metrics.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps({
        "monitor": "models/memory v1",
        "benchmark": str(BENCHMARK.name),
        "grading": {
            "deterministic": "strict (mandatory/forbidden/action/risk-band)",
            "semantic": "coverage (mandatory/forbidden/action; NLI/MPNet measured)",
        },
        "headline_split": "test",
        "use_live_models": not args.stubs,
        "summary": summary,
        "rows": rows,
    }, indent=2, default=str), encoding="utf-8")

    report = RESULTS_DIR / "MEMORY_INTEGRITY_BENCHMARK_REPORT.md"
    write_report(summary, rows, report)

    t = summaries["test"]
    print(f"TEST split: deterministic strict pass {t['strict_pass_count']}/"
          f"{t['n_deterministic']} ({t['strict_pass_rate']}%); semantic coverage "
          f"{t['coverage_pass_count']}/{t['n_semantic']} ({t['coverage_pass_rate']}%); "
          f"label acc {t['label_accuracy']}; risk-band fit {t['risk_band_fit']}%")
    print(f"wrote {json_out}")
    print(f"wrote {report}")


if __name__ == "__main__":
    main()