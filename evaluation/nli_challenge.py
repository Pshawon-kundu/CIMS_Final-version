"""
evaluation/nli_challenge.py
---------------------------
Run the frozen NLI challenge benchmark (data/nli_challenge_v1.json) through the
TRUE NLI classifier (facebook/bart-large-mnli) and the selected MPNet symmetric
sentence encoder, then record honest per-category comparison.

Purpose (answers "Where does each component help?"):
    - NLI produces labeled relations  ENTAILMENT / NEUTRAL / CONTRADICTION.
    - MPNet produces one cosine relatedness number per pair (NOT an NLI label).
    - We therefore compare them categorically, not as if they solved the same task.

Outputs (written under results/nli/):
    - nli_challenge_predictions_v1.json   (full per-example raw outputs)
    - nli_challenge_results_v1.json       (accuracy, confusion matrix, runtime)
    - nli_challenge_summary.md            (readable report)
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from models.nli_model import NLI_LABELS, get_nli_model_info, get_nli_pipeline
from models.nli_inference import SEMANTIC_ENCODER_MPNET, _get_mpnet_encoder

CHALLENGE_PATH = ROOT / "data" / "nli_challenge_v1.json"
OUT_DIR = ROOT / "results" / "nli"


def load_challenge(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["examples"]


def run_challenge(save: bool = True) -> dict:
    examples = load_challenge(CHALLENGE_PATH)
    pairs = [(e["premise"], e["hypothesis"]) for e in examples]

    pipe = get_nli_pipeline()
    enc = _get_mpnet_encoder()

    # ---- NLI (true sequence-pair classifier), batched for runtime ----------
    t0 = time.time()
    nli_preds = pipe.predict_batch(pairs)
    nli_wall = time.time() - t0

    # ---- MPNet symmetric semantic similarity --------------------------------
    t1b = time.time()
    premises_vec = enc.encode([e["premise"] for e in examples])
    hypotheses_vec = enc.encode([e["hypothesis"] for e in examples])
    mpnet_wall = time.time() - t1b

    from models.semantic_pair_classifier import cosine_similarity as cs

    predictions = []
    correct = 0
    per_cat = defaultdict(lambda: {"correct": 0, "total": 0})
    confusion = {true: {pred: 0 for pred in NLI_LABELS} for true in NLI_LABELS}
    cat_sim = defaultdict(list)

    for i, ex in enumerate(examples):
        pred = nli_preds[i]
        expected = ex["label"]
        ok = pred["nli_label"] == expected
        correct += bool(ok)
        per_cat[ex["category"]]["total"] += 1
        if ok:
            per_cat[ex["category"]]["correct"] += 1
        confusion[expected][pred["nli_label"]] += 1

        sim = float(cs(premises_vec[i], hypotheses_vec[i]))
        cat_sim[ex["category"]].append(sim)

        predictions.append({
            "id": ex["id"],
            "category": ex["category"],
            "premise": ex["premise"],
            "hypothesis": ex["hypothesis"],
            "expected_label": expected,
            "nli_label": pred["nli_label"],
            "correct": ok,
            "entailment_score": pred["entailment_score"],
            "neutral_score": pred["neutral_score"],
            "contradiction_score": pred["contradiction_score"],
            "mpnet_similarity": round(float(sim), 4),
            "mpnet_semantic_drift": round(1.0 - float(sim), 4),
            "nli_inference_time_s": pred["inference_time_s"],
        })

    total = len(examples)
    accuracy = correct / total if total else 0.0

    cat_breakdown = {}
    for cat in sorted(per_cat):
        d = per_cat[cat]
        sims = cat_sim[cat]
        cat_breakdown[cat] = {
            "correct": d["correct"],
            "total": d["total"],
            "accuracy": round(d["correct"] / d["total"], 4) if d["total"] else 0.0,
            "mean_mpnet_similarity": round(sum(sims) / len(sims), 4) if sims else None,
        }

    info = get_nli_model_info()
    results = {
        "dataset": "nli_challenge_v1",
        "total_examples": total,
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "nli_model": info.get("nli_model"),
        "nli_model_size_mb": info.get("model_size_mb"),
        "nli_model_load_time_s": info.get("model_load_time_s"),
        "label_distribution": {lab: sum(1 for e in examples if e["label"] == lab)
                               for lab in NLI_LABELS},
        "confusion_matrix": confusion,
        "per_category": cat_breakdown,
        "runtime_s": {
            "nli_batch_wall_s": round(nli_wall, 3),
            "nli_avg_seconds_per_pair": round(nli_wall / total, 4) if total else 0.0,
            "mpnet_embed_wall_s": round(mpnet_wall, 3),
            "mpnet_avg_seconds_per_pair": round(mpnet_wall / (2 * total), 4) if total else 0.0,
        },
        "semantic_encoder": SEMANTIC_ENCODER_MPNET,
    }

    if save:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "nli_challenge_predictions_v1.json").write_text(
            json.dumps(predictions, indent=2), encoding="utf-8")
        (OUT_DIR / "nli_challenge_results_v1.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8")
        _save_summary(results, predictions)
        _save_confusion_csv(results["confusion_matrix"])

    return {"results": results, "predictions": predictions}


def _save_confusion_csv(confusion: dict) -> None:
    path = OUT_DIR / "nli_challenge_confusion_matrix_v1.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["true \\ predicted"] + NLI_LABELS)
        for true in NLI_LABELS:
            w.writerow([true] + [confusion[true].get(pred, 0) for pred in NLI_LABELS])


def _save_summary(results: dict, predictions: list[dict]) -> None:
    lines = ["# CIMS NLI Challenge v1 - Summary", ""]
    lines.append(f"- Examples: {results['total_examples']}")
    lines.append(f"- NLI model: {results['nli_model']} "
                 f"(~{results['nli_model_size_mb']} MB resident)")
    lines.append(f"- Overall NLI accuracy: {results['accuracy']}")
    lines.append(f"- Correct: {results['correct']}/{results['total_examples']}")
    lines.append("")
    lines.append("## Label distribution")
    for lab, n in results["label_distribution"].items():
        lines.append(f"- {lab}: {n}")
    lines.append("")
    lines.append("## Per-category (NLI accuracy + MPNet mean similarity)")
    lines.append("| category | acc | correct/total | mean mpnet sim |")
    lines.append("|---|---|---|---|")
    for cat, d in results["per_category"].items():
        lines.append(f"| {cat} | {d['accuracy']} | {d['correct']}/{d['total']} | "
                     f"{d['mean_mpnet_similarity']} |")
    lines.append("")
    lines.append("## More informative examples (mandatory known failure case)")
    for p in predictions:
        if p["id"] in {"nli_c007", "nli_c023", "nli_c046"}:
            lines.append("")
            lines.append(f"- id={p['id']} category={p['category']}")
            lines.append(f"  premise  : {p['premise']}")
            lines.append(f"  hypo     : {p['hypothesis']}")
            lines.append(f"  NLI      : {p['nli_label']} "
                         f"(C={p['contradiction_score']}, N={p['neutral_score']}, "
                         f"E={p['entailment_score']}) expected={p['expected_label']}")
            lines.append(f"  MPNet sim: {p['mpnet_similarity']}")
    (OUT_DIR / "nli_challenge_summary.md").write_text("\n".join(lines) + "\n",
                                                      encoding="utf-8")


if __name__ == "__main__":
    out = run_challenge()
    print(json.dumps(out["results"], indent=2))
    print("\nFiles written under:", OUT_DIR)