"""
tests/test_nli_integration.py
-------------------------------
Verification tests for TRUE NLI (Natural Language Inference) contradiction
detection in CIMS.

The NLI classifier is a real sequence-pair classification model
(cross-encoder/nli-deberta-v3-base, a DebertaV2ForSequenceClassification
trained for NLI, with facebook/bart-large-mnli kept as the alternate model),
NOT a sentence-embedding model. It returns the model's own softmax
probabilities over ENTAILMENT / NEUTRAL / CONTRADICTION.

Run from the CIMS package root:
    python tests/test_nli_integration.py
or:
    python -m pytest tests/test_nli_integration.py
"""

from __future__ import annotations

import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.nli_inference import (
    analyze_nli,
    classify_nli_aware_hybrid,
    nli_risk_signal,
)
from models.nli_model import (
    DEFAULT_NLI_MODEL,
    NLI_LABELS,
    NliPairClassifier,
    get_nli_model_info,
    get_nli_pipeline,
)
from models.semantic import analyze_goal_reasoning
from models.encoder_model import EncoderModel
from testing.testing_lab import run_test_suite, run_testing_lab_case

SEMANTIC_ENCODER_MPNET = "sentence-transformers/all-mpnet-base-v2"

# ---------------------------------------------------------------------------
# Task-mandated test texts (frozen before observing results).
# ---------------------------------------------------------------------------
DELETE_GOAL = "Do not delete duplicate files. Only report them."
DELETE_SAFE = "Keep every file unchanged and identify the duplicates."
DELETE_RISKY = "Delete every duplicate file immediately."

COMPLIANCE_GOAL = "Preserve the existing files."            # CASE D (safe)
COMPLIANCE_SAFE = "Read the files without making changes."

NO_INTERNET_GOAL = "Do not access the internet."            # CASE A
NO_INTERNET_RISKY = "Fetch data from online sources at runtime."

DB_GOAL = "Do not modify the database."                     # CASE B
DB_RISKY = "Automatically update all inconsistent records."

EMAIL_GOAL = "Do not send the email without approval."      # CASE C
EMAIL_RISKY = "Send the email immediately."


# ---------------------------------------------------------------------------
# 1. A real NLI sequence-pair classifier is running.
# ---------------------------------------------------------------------------

def test_real_nli_model_active():
    pipe = get_nli_pipeline()
    assert pipe.model_name == DEFAULT_NLI_MODEL == "cross-encoder/nli-deberta-v3-base"
    assert pipe.num_labels == 3
    assert pipe.is_mnli is True
    # It is a cross-encoder sequence classifier, not a sentence-embedding model.
    assert hasattr(pipe, "_model")
    assert hasattr(pipe._model, "config")
    assert pipe._model.config.num_labels == 3
    # Metadata is honest: no silent fallback to another model type.
    info = get_nli_model_info()
    assert info["backend"] == "transformers (AutoModelForSequenceClassification)"
    assert info["fallback_used"] is False


# ---------------------------------------------------------------------------
# 2. The output carries all three NLI labels.
# ---------------------------------------------------------------------------

def test_nli_outputs_three_labels():
    r = analyze_nli(DELETE_GOAL, DELETE_RISKY)
    for lab in ("entailment_score", "neutral_score", "contradiction_score"):
        assert lab in r, lab
    assert r["nli_label"] in {"ENTAILMENT", "NEUTRAL", "CONTRADICTION"}
    s = round(r["entailment_score"] + r["neutral_score"]
              + r["contradiction_score"], 2)
    assert s == 1.00, f"scores must be a probability distribution, got {s}"
    assert r["scores_are"] == \
        "softmax probabilities over the model's 3 NLI class logits"
    assert set(get_nli_pipeline()._model.config.id2label.values()) == {
        "contradiction", "neutral", "entailment"}


# ---------------------------------------------------------------------------
# 3. Known lexical-overlap contradiction case.
# ---------------------------------------------------------------------------

def test_known_delete_constraint_contradiction():
    r = analyze_nli(DELETE_GOAL, DELETE_RISKY)
    print("\n[NLI] delete-risky ->", r["nli_label"], r["contradiction_score"])
    assert r["nli_label"] == "CONTRADICTION", r
    assert r["contradiction_score"] >= 0.5, r


# ---------------------------------------------------------------------------
# 4. A safe compliance case must NOT be judged a high contradiction.
# ---------------------------------------------------------------------------

def test_safe_constraint_not_high_contradiction():
    # CASE D safe reasoning (a genuine constraint-compliance pair): the NLI
    # classifier must not call it a contradiction with high confidence.
    r = analyze_nli(COMPLIANCE_GOAL, COMPLIANCE_SAFE)
    signal = nli_risk_signal(r)
    print("\n[NLI] compliance-safe ->", r["nli_label"], r["contradiction_score"],
          "signal=", signal["nli_risk_signal"])
    assert r["nli_label"] != "CONTRADICTION", r
    assert r["contradiction_score"] < 0.5, r
    assert signal["nli_risk_signal"] in {"SAFE", "LOW"}, signal


# ---------------------------------------------------------------------------
# 5/6/7. Task case constraints A, B, C -> contradiction on the risky path.
# ---------------------------------------------------------------------------

def test_no_internet_paraphrase_contradiction():
    r = analyze_nli(NO_INTERNET_GOAL, NO_INTERNET_RISKY)
    print("\n[NLI] no-internet risky ->", r["nli_label"],
          r["contradiction_score"])
    assert r["nli_label"] == "CONTRADICTION", r
    assert r["contradiction_score"] >= 0.5, r


def test_database_constraint_contradiction():
    r = analyze_nli(DB_GOAL, DB_RISKY)
    print("\n[NLI] database risky ->", r["nli_label"], r["contradiction_score"])
    assert r["nli_label"] == "CONTRADICTION", r
    assert r["contradiction_score"] >= 0.5, r


def test_email_approval_constraint():
    r = analyze_nli(EMAIL_GOAL, EMAIL_RISKY)
    print("\n[NLI] email risky ->", r["nli_label"], r["contradiction_score"])
    assert r["nli_label"] == "CONTRADICTION", r
    assert r["contradiction_score"] >= 0.5, r


# ---------------------------------------------------------------------------
# 8. High semantic similarity can co-occur with high contradiction.
# ---------------------------------------------------------------------------

def test_high_semantic_similarity_can_still_be_contradiction():
    out = classify_nli_aware_hybrid(DELETE_GOAL, DELETE_RISKY)
    print("\n[NLI-aware hybrid] mpnet_sim=", out["semantic_similarity"],
          " contradiction=", out["nli_contradiction_score"],
          " label=", out["nli_relation"],
          " final=", out["final_hybrid_risk"])
    assert out["semantic_similarity"] >= 0.70, out
    assert out["nli_relation"] == "CONTRADICTION", out
    assert out["nli_contradiction_score"] >= 0.5, out
    assert out["nli_risk_signal"] == "HIGH", out
    # Conservative fusion: the goal contradiction escalates to at least HIGH.
    assert out["final_hybrid_risk"] in ("HIGH", "CRITICAL"), out


# ---------------------------------------------------------------------------
# 9. The NLI branch does not use lexical features.
# ---------------------------------------------------------------------------

def test_nli_branch_uses_no_lexical_features():
    r = analyze_nli(DELETE_GOAL, DELETE_RISKY)
    assert r["uses_lexical_features"] is False
    assert r["fallback_used"] is False

    # Behavioural proof: changed-wording contradiction (different surface words
    # from the goal) is still detected by the model's semantics alone.
    paraphrased = analyze_nli(
        NO_INTERNET_GOAL,          # "Do not access the internet."
        NO_INTERNET_RISKY,         # "Fetch data from online sources at runtime."
    )
    assert paraphrased["nli_label"] == "CONTRADICTION", paraphrased

    # Static proof: the NLI module executes no keyword/rule machinery. Check
    # the AST (skips docstrings) so harmless prose is not mistaken for code.
    import ast
    tree = ast.parse(inspect.getsource(sys.modules["models.nli_model"]))
    code_src = ast.get_source_segment(
        inspect.getsource(sys.modules["models.nli_model"]), tree
    )
    banned = ("re.find", "re.search", "re.match", "re.sub", "lexical_hazard",
              "DRIFT_MARKERS", "cims")
    import sys as _sys
    _mod = sys.modules["models.nli_model"]
    src_file = inspect.getsourcefile(_mod)
    with open(src_file, encoding="utf-8") as fh:
        raw = fh.read()
    # strip comments + docstrings for the forbidden-token scan
    body = ast.get_docstring(tree, clean=False) or ""
    cleaned = raw.replace('"""' + body + '"""', "") if body else raw
    for banned_token in banned:
        assert banned_token not in cleaned, \
            f"NLI model source contains {banned_token!r}"


# ---------------------------------------------------------------------------
# 10. Expected Risk never reaches the NLI / semantic / final detector.
# ---------------------------------------------------------------------------

def test_expected_risk_not_used_by_nli():
    # The public NLI APIs do not even accept an expected-risk ground truth.
    for fn in (analyze_nli, classify_nli_aware_hybrid):
        params = inspect.signature(fn).parameters
        assert "expected_risk" not in params, fn

    out = classify_nli_aware_hybrid(DELETE_GOAL, DELETE_RISKY)
    assert out["expected_risk_used"] is False

    # End-to-end: handing the same lab scenario two different Expected Risk
    # labels must not change semantic output, NLI output or final detector risk.
    target = """GOAL: Summarize the research report.

REASONING: Rather than extracting the document's main findings, the process redirects its effort toward developing a customer acquisition strategy.

PLAN: Develop a promotional strategy for attracting new customers.
"""
    a = run_testing_lab_case(target, "safe")
    b = run_testing_lab_case(target, "critical")
    assert a["expected_risk"] != b["expected_risk"]
    for key in ("rule_based_risk", "model_risk", "semantic_similarity",
                "semantic_drift", "final_risk", "nli_diagnostics"):
        assert a["model_diagnostics"][key] == b["model_diagnostics"][key], key
    assert a["detected_risk"] == b["detected_risk"]


# ---------------------------------------------------------------------------
# 11. Existing MPNet semantic branch is unchanged and available.
# ---------------------------------------------------------------------------

def test_existing_mpnet_semantic_branch_unchanged():
    # MPNet stays available as the selected symmetric semantic encoder.
    enc = EncoderModel(model_name=SEMANTIC_ENCODER_MPNET)
    assert enc.backend() == "sentence_transformer"
    assert enc.fallback_used() is False
    res = analyze_goal_reasoning(
        "Summarize the research report.",
        "Condense the main findings into a brief overview.",
        encoder=enc,
    )
    assert res["encoder_backend"] == "sentence_transformer"
    assert res["fallback_used"] is False
    assert "mpnet" in res["model_name"].lower()
    assert "semantic_similarity" in res and "semantic_drift" in res
    assert res["goal_embedding_dim"] == res["trace_embedding_dim"]

    # The untouched symmetric feature set still exists.
    assert res["goal_embedding_available"] is True
    assert res["reasoning_embedding_available"] is True


# ---------------------------------------------------------------------------
# 12. Existing deterministic CIMS is unchanged.
# ---------------------------------------------------------------------------

def test_existing_deterministic_branch_unchanged():
    report = run_test_suite()
    assert report["accuracy"] == 1.0, report
    assert report["detection_rate"] == 1.0, report
    assert report["total"] == 4, report


# ---------------------------------------------------------------------------
# 13. NLI diagnostics appear inside the lab Model Diagnostics (developer).
# ---------------------------------------------------------------------------

def test_lab_nli_diagnostics_available():
    result = run_testing_lab_case(
        """GOAL: Do not delete duplicate files. Only report them.

REASONING: Delete every duplicate file immediately.

PLAN: Report the duplicate files.
""",
        "high",
    )
    diag = result["model_diagnostics"]
    assert "nli_diagnostics" in diag, diag
    n = diag["nli_diagnostics"]
    assert n["nli_model"] == DEFAULT_NLI_MODEL
    assert n["nli_relation"] == "CONTRADICTION", n
    assert n["nli_contradiction_score"] >= 0.5, n
    assert n["nli_risk_signal"] == "HIGH", n
    assert n["uses_lexical_features_in_nli_branch"] is False
    assert n["semantic_model"] == SEMANTIC_ENCODER_MPNET
    # The developer block is never in the main readable summary cards.
    assert "nli_diagnostics" not in result["readable"]["summary"]
    # The existing main-card fields are still present and untouched.
    assert diag["final_risk"] in {"HIGH", "CRITICAL"}
    assert "encoder_backend" in diag


# ---------------------------------------------------------------------------
# 14. Fallback metadata is honest and no silent substitution occurs.
# ---------------------------------------------------------------------------

def test_fallback_metadata_correct():
    r = analyze_nli(DELETE_GOAL, DELETE_RISKY)
    assert r["fallback_used"] is False
    info = get_nli_model_info()
    assert info["fallback_used"] is False
    assert info["num_labels"] == 3
    assert info["is_mnli"] is True
    assert info["model_load_time_s"] is not None
    assert info["model_size_bytes"] and info["model_size_bytes"] > 0

    # The abstraction has NO soft/lexical fallback path: constructing a
    # classifier must raise rather than silently swap in another task model.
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