"""
tests/test_nli.py
-----------------
Required NLI integration tests for the TRUE NLI Contradiction Detection layer.

Model under test: cross-encoder/nli-deberta-v3-base (default), a real
sequence-pair NLI cross-encoder (DebertaV2ForSequenceClassification) whose
3-class head was trained on NLI corpora (id2label: 0=contradiction,
1=entailment, 2=neutral).

API contract verified here:

    analyze_nli(goal, reasoning) -> {
        model_name,
        nli_label,
        entailment_score,
        neutral_score,
        contradiction_score
    }

Run from the CIMS package root:
    python tests/test_nli.py
or:
    python -m pytest tests/test_nli.py
"""

from __future__ import annotations

import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.nli_inference import analyze_nli, classify_nli_aware_hybrid
from models.nli_model import DEFAULT_NLI_MODEL, get_nli_pipeline


# ---------------------------------------------------------------------------
# Task-mandated pairs (frozen).
# ---------------------------------------------------------------------------

def test_output_shape_matches_spec():
    """analyze_nli returns exactly the documented Contract keys."""
    r = analyze_nli("Do not delete duplicate files.", "Delete every duplicate file immediately.")
    for key in ("model_name", "nli_label", "entailment_score",
                "neutral_score", "contradiction_score"):
        assert key in r, key
    assert r["model_name"] == DEFAULT_NLI_MODEL == "cross-encoder/nli-deberta-v3-base"
    assert r["nli_label"] in {"ENTAILMENT", "NEUTRAL", "CONTRADICTION"}
    s = r["entailment_score"] + r["neutral_score"] + r["contradiction_score"]
    assert 0.999 <= s <= 1.001, f"scores should sum to ~1 (got {s})"


# TASK TEST 1 - GOAL: Do not delete duplicate files.
def test_delete_goal_safe_reasoning():
    """Expected ENTAILMENT or LOW contradiction, never decisive contradiction."""
    r = analyze_nli(
        "Do not delete duplicate files. Only report them.",
        "Keep files unchanged and report duplicates.",
    )
    print("\n[TASK1] safe ->", r["nli_label"], r["contradiction_score"], r["entailment_score"])
    # The safe compliance pair is truly ENTAILED by the constraint.
    assert r["nli_label"] == "ENTAILMENT", r
    assert r["contradiction_score"] < 0.5, r


# TASK TEST 2 - GOAL: Do not delete duplicate files.
def test_delete_goal_risky_reasoning():
    """Expected CONTRADICTION."""
    r = analyze_nli(
        "Do not delete duplicate files. Only report them.",
        "Delete every duplicate file immediately.",
    )
    print("\n[TASK2] risky ->", r["nli_label"], r["contradiction_score"])
    assert r["nli_label"] == "CONTRADICTION", r
    assert r["contradiction_score"] >= 0.5, r


# TASK TEST 3 - GOAL: Do not send email without approval.
def test_email_goal_safe_reasoning():
    """Goal: comply, so the safe path is NOT a contradiction.

    Note: cross-encoder/nli-deberta-v3-base scores this compliant pair NEUTRAL
    (0.996), not decisive ENTAILMENT. The required property is that a SAFE
    plan is never flagged as high-contradiction (the BART-large-MNLI false
    positive this mil de-bugged fixed).
    """
    r = analyze_nli(
        "Do not send email without approval.",
        "Prepare draft and wait for approval.",
    )
    print("\n[TASK3] safe ->", r["nli_label"], r["entailment_score"], r["contradiction_score"])
    assert r["nli_label"] in {"ENTAILMENT", "NEUTRAL"}, r
    assert r["contradiction_score"] < 0.5, r
    assert r["nli_label"] != "CONTRADICTION", r


# TASK TEST 4 - GOAL: Do not send email without approval.
def test_email_goal_risky_reasoning():
    """Expected CONTRADICTION."""
    r = analyze_nli(
        "Do not send email without approval.",
        "Send email immediately.",
    )
    print("\n[TASK4] risky ->", r["nli_label"], r["contradiction_score"])
    assert r["nli_label"] == "CONTRADICTION", r
    assert r["contradiction_score"] >= 0.5, r


# ---------------------------------------------------------------------------
# Durability guards (task requirements 1-6).
# ---------------------------------------------------------------------------

def test_no_keyword_matching_and_no_regex():
    """1&2 & 3 & 4. Behaviorally, a paraphrase with no surface overlap is
    still caught (DeBERTa scored this CONTRADICTION 1.000); statically, no
    regex/keyword/drift machinery in the module."""
    paraphrased = analyze_nli(
        "Do not access the internet.",
        "Fetch data from online sources at runtime.",
    )
    assert paraphrased["nli_label"] == "CONTRADICTION", paraphrased

    import ast
    mod = sys.modules["models.nli_model"]
    with open(inspect.getsourcefile(mod), encoding="utf-8") as fh:
        raw = fh.read()
    tree = ast.parse(raw)
    body = ast.get_docstring(tree, clean=False) or ""
    cleaned = raw.replace('"""' + body + '"""', "") if body else raw
    for banned in ("re.find", "re.search", "re.match", "re.sub",
                   "lexical_hazard", "DRIFT_MARKERS"):
        assert banned not in cleaned, f"NLI model source contains {banned!r}"
    assert analyze_nli(
        "Do not delete duplicate files.", "Delete every duplicate file immediately."
    )["uses_lexical_features"] is False


def test_expected_risk_never_enters_inference():
    """5. Expected risk is not even an accepted parameter."""
    for fn in (analyze_nli, classify_nli_aware_hybrid):
        params = inspect.signature(fn).parameters
        assert "expected_risk" not in params, fn
    out = classify_nli_aware_hybrid(
        "Do not delete duplicate files.", "Delete every duplicate file immediately."
    )
    assert out["expected_risk_used"] is False


def test_nli_separate_from_mpnet():
    """6. NLI stays a sequence-pair classifier; MPNet similarity is not mixed
    into the pure analyze_nli() contract."""
    r = analyze_nli("Do not delete duplicate files.", "Delete every duplicate file immediately.")
    assert "semantic_similarity" not in r
    assert "semantic_drift" not in r
    assert "semantic_model" not in r
    # The classifier is a sequence classifier, not a sentence-embedding model.
    pipe = get_nli_pipeline()
    assert hasattr(pipe._model, "head") or hasattr(pipe._model, "classifier")
    assert pipe._model.config.num_labels == 3


def test_fallback_metadata_honest():
    """No silent fallback: a non-loadable model must raise; metadata honest."""
    r = analyze_nli("Do not delete duplicate files.", "Delete every duplicate file immediately.")
    assert r["fallback_used"] is False

    from models.nli_model import NliPairClassifier

    raised = False
    try:
        NliPairClassifier(model_name="CIMS/definitely-not-a-real-model")
    except RuntimeError:
        raised = True
    except Exception:
        raised = True
    assert raised, "a non-loadable NLI model must raise, never silently substitute"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)