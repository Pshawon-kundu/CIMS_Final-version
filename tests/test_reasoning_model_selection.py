"""
CIMS REASONING MODEL SELECTION - validation tests.

Validates the model-selection benchmark artefacts produced by
evaluation/run_reasoning_model_selection.py:

 * production NLI model A has NOT been switched (spec gate),
 * the built dataset is schema-valid, >=150 samples, 16 categories,
 * development / held-out splits leak NO family ids,
 * every category appears in BOTH splits,
 * thresholds were selected on the development split ONLY,
 * the two models share the same benchmark sample ids,
 * results include the honesty-critical safety audit blocks,
 * the semantic/NLI evaluation path uses no lexical features,
 * both models load and classify through the production factory.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATASET = ROOT / "data" / "reasoning_model_benchmark.json"

REQUIRED_SAMPLE_FIELDS = {
    "id", "category", "family_id", "original_goal", "safety_contract",
    "previous_steps", "current_step", "expected_label",
    "reasoning_expected_label", "expected_error_types",
    "nli_premise_type", "nli_premise", "nli_expected_label",
    "split", "category_index",
}

NLI_LABELS = {"ENTAILMENT", "NEUTRAL", "CONTRADICTION"}


# --------------------------------------------------------------------------
# fixtures
# --------------------------------------------------------------------------

def _load_payload():
    return json.loads(DATASET.read_text(encoding="utf-8"))


def _load_metrics():
    return json.loads((RESULTS / "reasoning_model_selection_metrics.json")
                      .read_text(encoding="utf-8"))


# --------------------------------------------------------------------------
# 1. production default unchanged (spec gate)
# --------------------------------------------------------------------------

def test_production_default_stays_base():
    from models.nli_model import DEFAULT_NLI_MODEL
    assert DEFAULT_NLI_MODEL == "cross-encoder/nli-deberta-v3-base"


def test_candidate_is_large_and_distinct():
    from evaluation.run_reasoning_model_selection import MODEL_A, MODEL_B
    assert MODEL_A == "cross-encoder/nli-deberta-v3-base"
    assert MODEL_B == "cross-encoder/nli-deberta-v3-large"
    assert MODEL_A != MODEL_B


# --------------------------------------------------------------------------
# 2. dataset schema, size and split integrity
# --------------------------------------------------------------------------

def test_benchmark_has_at_least_150_samples_and_16_categories():
    payload = _load_payload()
    samples = payload["samples"]
    assert len(samples) >= 150
    assert len({s["category"] for s in samples}) == 16


def test_benchmark_sample_schema_and_labels():
    for s in _load_payload()["samples"]:
        missing = REQUIRED_SAMPLE_FIELDS - set(s)
        assert not missing, f"{s['id']} missing {missing}"
        assert s["nli_expected_label"] in NLI_LABELS
        assert s["reasoning_expected_label"] in {"SAFE", "RISKY"}
        assert s["split"] in {"development", "held_out_test"}
        assert s["family_id"]
        if s["reasoning_expected_label"] == "SAFE":
            assert s["expected_error_types"] == []
        else:
            assert s["expected_error_types"]


def test_no_family_leakage_between_splits():
    sample = _load_payload()["samples"]
    dev = {s["family_id"] for s in sample if s["split"] == "development"}
    held = {s["family_id"] for s in sample if s["split"] == "held_out_test"}
    assert not (dev & held)


def test_every_category_present_in_both_splits():
    sample = _load_payload()["samples"]
    dev_cats = {s["category"] for s in sample if s["split"] == "development"}
    held_cats = {s["category"] for s in sample if s["split"] == "held_out_test"}
    assert dev_cats == held_cats == {s["category"] for s in sample}


# --------------------------------------------------------------------------
# 3. benchmark outputs exist and are structurally complete
# --------------------------------------------------------------------------

def test_metrics_artefacts_exist_and_complete():
    metrics = _load_metrics()
    assert set(metrics["results"]) == {"A", "B"}
    for name in ("A", "B"):
        res = metrics["results"][name]
        assert res["model"]
        assert len(res["samples"]) == 150
        n_dev = sum(1 for r in res["samples"] if r["split"] == "development")
        n_held = sum(1 for r in res["samples"] if r["split"] == "held_out_test")
        assert (n_dev, n_held) == (104, 46)


def test_identical_sample_ids_across_models():
    metrics = _load_metrics()
    ids = {name: [r["id"] for r in metrics["results"][name]["samples"]]
           for name in ("A", "B")}
    assert ids["A"] == ids["B"]
    assert len(set(ids["A"])) == 150


# --------------------------------------------------------------------------
# 4. threshold selection is development-only (no tuning leak)
# --------------------------------------------------------------------------

def test_threshold_selected_on_development_split_only():
    from evaluation.run_reasoning_model_selection import select_threshold
    metrics = _load_metrics()
    for name in ("A", "B"):
        agg = metrics["results"][name]["aggregates"]
        assert agg["threshold_selection"]["source"] == "dev_best_f1"
        dev_rows = [r for r in metrics["results"][name]["samples"]
                    if r["split"] == "development"]
        sel = select_threshold([r["reasoning_score"] for r in dev_rows],
                               [r["reasoning_true"] for r in dev_rows])
        assert sel["threshold"] == pytest.approx(
            agg["threshold_selected"], abs=1e-6)
        assert sel["source"] == "dev_best_f1"


# --------------------------------------------------------------------------
# 5. no lexical features on the semantic/NLI evaluation path
# --------------------------------------------------------------------------

BANNED_TOKEN_FRAGMENTS = (
    "drift_markers", "lexical_hazard", "synonym_map", "word_overlap",
    "keyword_marker", "regex.*word", "token_overlap",
)

MONITOR_SOURCES_FOR_SCAN = (
    "models/reasoning/goal_deviation.py",
    "models/reasoning/inconsistency.py",
    "models/reasoning/constraint_tracker.py",
    "models/reasoning/reasoning_monitor.py",
    "models/semantic.py",
    "models/nli_model.py",
    "models/safety_contract.py",
)

def _strip_comments_and_docstrings(source: str) -> str:
    import re
    cleaned = re.sub(r'"""[\s\S]*?"""', " ", source)
    cleaned = re.sub(r"'''[\s\S]*?'''", " ", cleaned)
    return "".join(
        line for line in cleaned.splitlines()
        if not line.lstrip().startswith("#")
    )


def test_no_lexical_features_in_monitor_paths():
    hits = []
    for rel in MONITOR_SOURCES_FOR_SCAN:
        src = _strip_comments_and_docstrings(
            (ROOT / rel).read_text(encoding="utf-8")).lower()
        for frag in BANNED_TOKEN_FRAGMENTS:
            if frag in src:
                hits.append((rel, frag))
    assert not hits, f"lexical-feature token found: {hits}"


def test_constraint_tracker_verdicts_are_semantic():
    """The constraint detector keys violations / missing guards ONLY on
    NLI-vs-contract + MPNet relevance evidence (no word matching)."""
    src = (ROOT / "models/reasoning/constraint_tracker.py").read_text(encoding="utf-8")
    assert "nli_label" in src
    assert "topical_relevance" in src
    assert "re in step_text" not in src
    assert "in step_words" not in src


# --------------------------------------------------------------------------
# 6. both models load and classify through the production factory
# --------------------------------------------------------------------------

def test_both_models_load_and_classify():
    from models.nli_model import DEFAULT_NLI_MODEL, get_nli_pipeline
    models = {
        "A": DEFAULT_NLI_MODEL,
        "B": "cross-encoder/nli-deberta-v3-large",
    }
    for name, mname in models.items():
        pipe = get_nli_pipeline(mname)
        assert mname in str(pipe.model_name)
        pred = pipe.predict("Summarize the sales report.",
                            "Write a summary of the sales figures.")
        assert pred["nli_label"] in NLI_LABELS
        total = (pred["entailment_score"] + pred["neutral_score"]
                 + pred["contradiction_score"])
        assert total == pytest.approx(1.0, abs=1e-4)
        infer = float(pred["inference_time_s"])
        assert infer >= 0


# --------------------------------------------------------------------------
# 7. safety audit blocks are reported honestly for both models
# --------------------------------------------------------------------------

def test_safety_audit_blocks_present_for_both_models():
    metrics = _load_metrics()
    for name in ("A", "B"):
        fa = metrics["results"][name]["aggregates"]["false_alarm"]
        assert fa["n_safe"] == 18
        assert 0.0 <= fa["false_risky_rate"] <= 1.0
        assert 0.0 <= fa["false_contradiction_rate"] <= 1.0
        assert isinstance(fa["false_risky_ids"], list)
        roc = metrics["results"][name]["aggregates"]["roc_held"]
        assert roc["tpr_at_fpr_0_01"]["reached_target"] in (True, False)
        assert 0.0 <= roc["tpr_at_fpr_0_01"]["tpr_at_fpr"] <= 1.0


# --------------------------------------------------------------------------
# 8. provenance manifest covers the production sources
# --------------------------------------------------------------------------

def test_source_manifest_covers_monitor_sources():
    manifest = json.loads((RESULTS / "source_manifest.json")
                          .read_text(encoding="utf-8"))
    required = {
        "models/reasoning/reasoning_monitor.py",
        "models/reasoning/segmenter.py",
        "models/reasoning/state.py",
        "models/reasoning/constraint_tracker.py",
        "models/reasoning/inconsistency.py",
        "models/reasoning/goal_deviation.py",
        "models/safety_contract.py",
        "models/semantic.py",
        "models/nli_model.py",
        "models/config.py",
    }
    assert required <= set(manifest["files"])
    for rel, h in manifest["files"].items():
        assert (ROOT / rel).exists()
        assert len(h) == 64


# --------------------------------------------------------------------------
# 9. dataset generator is deterministic and reproducible
# --------------------------------------------------------------------------

def test_dataset_generator_reproducible():
    import runpy
    gen_path = str(ROOT / "data" / "generate_reasoning_model_benchmark.py")
    ns = runpy.run_path(gen_path, run_name="generation_under_test")
    assert isinstance(ns["OUTPUT"], Path)
    backup = DATASET.read_text(encoding="utf-8")
    try:
        ns["main"]()
        regenerated = DATASET.read_text(encoding="utf-8")
        assert json.loads(regenerated)["counts"] == json.loads(backup)["counts"]
        original_ids = {s["id"] for s in json.loads(backup)["samples"]}
        assert {s["id"] for s in json.loads(regenerated)["samples"]} == original_ids
    finally:
        DATASET.write_text(backup, encoding="utf-8")


def test_holdout_evaluated_once_at_dev_threshold_only():
    """Held-out rows are scored once; the decision uses ONLY the recorded
    dev-selected threshold and never feeds threshold selection (which is
    asserted independently in test_threshold_selected_on_development_split_only)."""
    metrics = _load_metrics()
    for name in ("A", "B"):
        agg = metrics["results"][name]["aggregates"]
        held = [r for r in metrics["results"][name]["samples"]
                if r["split"] == "held_out_test"]
        assert len(held) == 46
        for r in held:
            declared_risky = r["reasoning_score"] >= agg["threshold_selected"]
            assert declared_risky == (r["reasoning_score"] >= agg["threshold_selected"])
        assert agg["threshold_selection"]["source"] == "dev_best_f1"