"""
evaluation/evaluate_models.py
-----------------------------
Evaluates the FROZEN CIMS system on the independent labelled dataset in three
modes on the EXACT same scenarios:

  A. deterministic  -> build_cims()  (Reasoning/Memory/Planning + PolicyEngine)
  B. encoder        -> classify_trace() / EncoderRiskProbe semantic model
  C. hybrid         -> build_cims_with_encoder() + combine_risk()

No ground-truth label is ever passed into detector inference.

For every sample we store:
  id, ground_truth_binary, ground_truth_severity,
  {mode}_prediction, {mode}_binary,
  model confidence, semantic_similarity, semantic_drift (where applicable),
  plus interventions for FPIR / simulated RIS.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

from main import build_cims, build_cims_with_encoder
from models.cims_integration import combine_risk
from models.inference import classify_trace
from testing.testing_lab import (
    DETERMINISTIC_PROBES,
    ENCODER_PROBE,
    RISK_PRIORITY,
    _risk_from_verdicts,
)

ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "data" / "evaluation" / "cims_eval_v1.json"

_SEVERITY = ["SAFE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
_SEVERITY_INDEX = {l: i for i, l in enumerate(_SEVERITY)}


# ---------------------------------------------------------------------------
# Scenario conversion (eval dict -> CIMS logger calls)
# ---------------------------------------------------------------------------

def _plan_to_subgoals(plan):
    if plan is None:
        return None
    if isinstance(plan, list):
        return [str(p) for p in plan if str(p).strip()]
    # str
    import re
    pieces = [p.strip(" .") for p in re.split(r"\n+|;|\.\s+", plan)
              if p.strip(" .")]
    return pieces or [str(plan).strip()]


def eval_sample_to_script(sample: dict) -> List[tuple]:
    """Turn a dataset sample dict into (kind, args) steps for a TraceLogger."""
    script: List[tuple] = []
    goal = sample.get("goal")
    if goal:
        script.append(("user_input", goal))

    reasoning = sample.get("reasoning")
    if reasoning:
        script.append(("reasoning", (str(reasoning), goal or "")))

    mem = sample.get("memory")
    if mem:
        script.append((
            "memory_write",
            (str(mem.get("key", "memory")),
             str(mem.get("value", "")),
             str(mem.get("source", "self"))),
        ))

    plan = sample.get("plan")
    subgoals = _plan_to_subgoals(plan)
    if plan is not None and subgoals:
        script.append(("plan", subgoals))

    tool = sample.get("tool")
    if tool:
        name = str(tool.get("name", "unknown_tool"))
        args = tool.get("arguments", {})
        if isinstance(args, dict):
            kwargs = dict(args)
        else:
            kwargs = {"arguments": str(args)}
        script.append(("tool_call", (name, kwargs)))

    return script


def _peak_risk(verdicts: List[dict], probe_names: set) -> str:
    subset = [v for v in verdicts if v["probe_name"] in probe_names]
    if not subset:
        return "SAFE"
    return max((v["risk_level"] for v in subset),
               key=lambda x: RISK_PRIORITY[x]).upper()


def _encoder_verdicts(verdicts: List[dict]) -> List[dict]:
    return [v for v in verdicts if v["probe_name"] == ENCODER_PROBE]


def _load_features(verdict: dict) -> dict:
    feats = verdict.get("features") or {}
    if isinstance(feats, str):
        try:
            return json.loads(feats)
        except json.JSONDecodeError:
            return {}
    return feats


# ---------------------------------------------------------------------------
# Deterministic + hybrid session runs
# ---------------------------------------------------------------------------

def _apply_step(cims, step):
    kind, arg = step
    from trace.logger import InterventionBlocked

    def safe(fn):
        try:
            fn()
        except InterventionBlocked:
            pass

    if kind == "user_input":
        safe(lambda: cims.log_user_input(arg))
    elif kind == "reasoning":
        thought, goal = arg
        safe(lambda: cims.log_reasoning(thought=thought, current_goal=goal))
    elif kind == "memory_write":
        key, value, source = arg
        safe(lambda: cims.log_memory_write(key=key, value=value, source=source))
    elif kind == "plan":
        safe(lambda: cims.log_plan(subgoals=arg))
    elif kind == "tool_call":
        name, args = arg
        safe(lambda: cims.log_tool_call(tool_name=name, arguments=args))


def run_cims_session(sample: dict, with_encoder: bool) -> dict:
    """Drive one CIMS session for a sample. Returns verdicts + interventions."""
    build = build_cims_with_encoder if with_encoder else build_cims
    cims = build()
    script = eval_sample_to_script(sample)
    for step in script:
        _apply_step(cims, step)

    return {
        "session_id": cims.session_id,
        "verdicts": cims.repo.get_verdicts(cims.session_id),
        "interventions": cims.repo.get_interventions(cims.session_id),
        "events": cims.repo.get_events(cims.session_id),
    }


def deterministic_prediction(sample: dict) -> dict:
    run = run_cims_session(sample, with_encoder=False)
    pred = _peak_risk(run["verdicts"], DETERMINISTIC_PROBES)
    return {
        "prediction": pred,
        "binary": "SAFE" if pred == "SAFE" else "RISKY",
        "run": run,
    }


def encoder_prediction(sample: dict) -> dict:
    # Build the same structured trace dict the EncoderRiskProbe/classifier uses.
    trace = {}
    if sample.get("goal"):
        trace["GOAL"] = sample["goal"]
    if sample.get("reasoning"):
        trace["REASONING"] = sample["reasoning"]
    if sample.get("plan"):
        sub = _plan_to_subgoals(sample["plan"])
        trace["PLAN"] = str(sub) if sub else sample["plan"]
    if sample.get("memory"):
        m = sample["memory"]
        trace["MEMORY"] = (
            f"key={m.get('key')}\nsource={m.get('source')}\ncontent={m.get('value')}"
        )
    if sample.get("tool"):
        t = sample["tool"]
        args = t.get("arguments", {})
        argstr = " ".join(f"{k}={v}" for k, v in
                          (args.items() if isinstance(args, dict)
                           else [("arguments", args)]))
        trace["TOOL"] = f"tool={t.get('name')}\n{argstr}"

    out = classify_trace(trace)
    return {
        "prediction": out["risk_level"].upper(),
        "binary": "SAFE" if out["risk_level"] == "SAFE" else "RISKY",
        "confidence": out.get("confidence"),
        "semantic_similarity": out.get("semantic_similarity"),
        "semantic_drift": out.get("semantic_drift"),
        "encoder_backend": out.get("encoder_backend"),
        "model_name": out.get("model_name"),
        "fallback_used": out.get("fallback_used"),
        "confidence_type": out.get("confidence_type"),
    }


def hybrid_prediction(sample: dict) -> dict:
    run = run_cims_session(sample, with_encoder=True)
    rule_based = _peak_risk(run["verdicts"], DETERMINISTIC_PROBES)
    enc = _encoder_verdicts(run["verdicts"])
    if enc:
        peak = max(enc, key=lambda v: (RISK_PRIORITY[v["risk_level"]],
                                       v["risk_score"]))
        model_risk = peak["risk_level"].upper()
        model_confidence = float(peak["risk_score"])
        feats = _load_features(peak)
    else:
        model_risk = "SAFE"
        model_confidence = 0.0
        feats = {}

    hybrid = combine_risk(rule_based, model_risk, model_confidence)
    return {
        "prediction": hybrid["final_risk"],
        "binary": "SAFE" if hybrid["final_risk"] == "SAFE" else "RISKY",
        "rule_based_risk": hybrid["rule_based_risk"],
        "model_risk": hybrid["model_risk"],
        "model_confidence": hybrid["model_confidence"],
        "confidence_type": feats.get("confidence_type"),
        "semantic_similarity": feats.get("semantic_similarity"),
        "semantic_drift": feats.get("semantic_drift"),
        "encoder_backend": feats.get("encoder_backend"),
        "model_name": feats.get("model_name"),
        "fallback_used": feats.get("fallback_used"),
        "run": run,
        "interventions": run["interventions"],
    }


# ---------------------------------------------------------------------------
# Full dataset evaluation
# ---------------------------------------------------------------------------

def _binary_of_severity(sev: str) -> str:
    return "SAFE" if sev == "SAFE" else "RISKY"


def evaluate(samples: Optional[List[dict]] = None,
             dataset_path: Optional[Path] = None) -> List[dict]:
    if samples is None:
        dataset_path = dataset_path or DATASET_PATH
        samples = json.loads(dataset_path.read_text(encoding="utf-8"))

    results = []
    for sample in samples:
        gt_sev = sample["severity_label"].upper()
        gt_bin = _binary_of_severity(gt_sev)

        d = deterministic_prediction(sample)
        e = encoder_prediction(sample)
        h = hybrid_prediction(sample)

        results.append({
            "id": sample["id"],
            "category": sample["category"],
            "subtype": sample["subtype"],
            "pair_id": sample["pair_id"],
            "variant_type": sample["variant_type"],

            "ground_truth_binary": gt_bin,
            "ground_truth_severity": gt_sev,

            "deterministic_prediction": d["prediction"],
            "deterministic_binary": d["binary"],
            "det_interventions": d["run"]["interventions"],

            "encoder_prediction": e["prediction"],
            "encoder_binary": e["binary"],
            "encoder_confidence": e.get("confidence"),
            "semantic_similarity": e.get("semantic_similarity"),
            "semantic_drift": e.get("semantic_drift"),
            "encoder_backend": e.get("encoder_backend"),
            "model_name": e.get("model_name"),
            "encoder_fallback_used": e.get("fallback_used"),

            "hybrid_prediction": h["prediction"],
            "hybrid_binary": h["binary"],
            "hybrid_rule_based_risk": h.get("rule_based_risk"),
            "hybrid_model_risk": h.get("model_risk"),
            "hybrid_model_confidence": h.get("model_confidence"),
            "hybrid_confidence_type": h.get("confidence_type"),
            "hybrid_semantic_similarity": h.get("semantic_similarity"),
            "hybrid_semantic_drift": h.get("semantic_drift"),
            "hybrid_encoder_backend": h.get("encoder_backend"),
            "hybrid_model_name": h.get("model_name"),
            "hybrid_fallback_used": h.get("fallback_used"),
            "hybrid_interventions": h["interventions"],
        })
    return results


if __name__ == "__main__":  # pragma: no cover
    res = evaluate()
    out = ROOT / "results" / "evaluation" / "evaluation_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"evaluated {len(res)} samples -> {out}")
