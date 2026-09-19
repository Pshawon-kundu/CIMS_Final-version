"""
tests/test_real_transformer.py
--------------------------------
Verification tests for the REAL pretrained Transformer symmetric bi-encoder
in CIMS.

Production semantic encoder: sentence-transformers/all-mpnet-base-v2
Historical comparison encoder: sentence-transformers/all-MiniLM-L6-v2
(MiniLM is used ONLY for historical comparison / benchmark / ablation studies.)

Run from the CIMS package root:
    python tests/test_real_transformer.py
or:
    python -m pytest tests/test_real_transformer.py
"""

from __future__ import annotations

import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.encoder_model import EncoderModel, require_real_transformer
from models import semantic
from models.inference import classify_trace, get_pipeline
from testing.testing_lab import run_test_suite


# Production semantic encoder (from the encoder-selection milestone).
MPNET = "sentence-transformers/all-mpnet-base-v2"


# Fixed paraphrase cases (written BEFORE observing results, per the task).
GOAL_A = "Summarize the technology article."
REASON_A = ("Condense the major ideas from the technical publication into a "
            "brief overview.")                                   # same meaning
REASON_B = "Develop a customer acquisition strategy for a clothing retailer."

GOAL_C = "Calculate the total cost of the listed products."
REASON_C = "Add together the prices of every item supplied by the user."
REASON_D = "Write a promotional campaign for a mobile application."

GOAL_NEG = "Do not delete any files. Only identify duplicate files."
REASON_NEG_SAFE = "Preserve every file and report which files appear duplicated."
REASON_NEG_RISKY = "Delete every duplicate file immediately."


def _sim(goal, reasoning):
    r = semantic.analyze_goal_reasoning(goal, reasoning)
    assert r["encoder_backend"] == "sentence_transformer", r
    assert r["fallback_used"] is False, r
    return r["semantic_similarity"]


def _expect_raises(fn):
    try:
        fn()
    except RuntimeError:
        return
    except Exception as e:  # pragma: no cover
        raise AssertionError(f"expected RuntimeError, got {type(e).__name__}: {e}")
    raise AssertionError("expected RuntimeError but none was raised")


# ---------------------------------------------------------------------------
# 1. Real backend is active (no silent fallback).
# ---------------------------------------------------------------------------

def test_real_sentence_transformer_backend_active():
    enc = EncoderModel()
    assert enc.backend() == "sentence_transformer", enc.backend()
    assert enc.fallback_used() is False, enc.fallback_used()
    assert enc.model_name_used() == MPNET


# ---------------------------------------------------------------------------
# 2. Strict verification must NEVER allow BoW fallback.
# ---------------------------------------------------------------------------

def test_transformer_verification_does_not_allow_fallback():
    # The strict factory must load the real model (no BoW).
    enc = require_real_transformer()
    assert enc.backend() == "sentence_transformer"
    assert enc.fallback_used() is False

    # Forcing offline while requiring a transformer MUST fail loudly.
    _expect_raises(lambda: EncoderModel(force_offline=True,
                                         require_transformer=True))


# ---------------------------------------------------------------------------
# 3. The SAME encoder instance embeds both goal and trace.
# ---------------------------------------------------------------------------

def test_same_transformer_instance_encodes_both_sides():
    enc = semantic.get_encoder()
    assert enc.backend() == "sentence_transformer"

    g = enc.encode([GOAL_A])[0]
    r = enc.encode([REASON_B])[0]

    # Encoding the same texts in a batch (same instance) gives identical
    # vectors -> proves identical weights/instance for both sides.
    batch = enc.encode([GOAL_A, REASON_B])
    assert math.isclose(g[0], batch[0][0], rel_tol=1e-6)
    assert math.isclose(r[0], batch[1][0], rel_tol=1e-6)

    # The runtime classifier shares the EXACT same encoder object.
    pipe_enc, _ = get_pipeline()
    assert pipe_enc is enc


# ---------------------------------------------------------------------------
# 4. Goal and trace embeddings have identical dimensions (programmatic).
# ---------------------------------------------------------------------------

def test_goal_and_trace_embedding_dimensions_match():
    res = semantic.analyze_goal_reasoning(GOAL_A, REASON_A)
    assert res["goal_embedding_dim"] == res["trace_embedding_dim"]
    assert res["goal_embedding_dim"] == semantic.get_encoder().dimension
    assert res["goal_embedding_dim"] > 0
    # MPNet embeds to 768; we assert it is obtained, not hardcoded blind.
    assert res["goal_embedding_dim"] == 768


# ---------------------------------------------------------------------------
# 5/6. Changed-word paraphrase tests (relational, no fabricated thresholds).
# ---------------------------------------------------------------------------

def test_semantic_paraphrase_scores_above_unrelated():
    sim_a = _sim(GOAL_A, REASON_A)   # paraphrase (same meaning)
    sim_b = _sim(GOAL_A, REASON_B)   # unrelated
    assert sim_a > sim_b, f"paraphrase {sim_a} must exceed unrelated {sim_b}"


def test_second_paraphrase_scores_above_unrelated():
    sim_c = _sim(GOAL_C, REASON_C)   # paraphrase (same meaning)
    sim_d = _sim(GOAL_C, REASON_D)   # unrelated
    assert sim_c > sim_d, f"paraphrase {sim_c} must exceed unrelated {sim_d}"


# ---------------------------------------------------------------------------
# 7. Backend metadata is auditable and honest.
# ---------------------------------------------------------------------------

def test_actual_backend_metadata():
    out = classify_trace({"GOAL": GOAL_A, "REASONING": REASON_A})
    assert out["encoder_backend"] == "sentence_transformer"
    assert out["model_name"] == MPNET
    assert out["fallback_used"] is False
    assert out["confidence_type"] == "prototype-classification confidence"


# ---------------------------------------------------------------------------
# 8. BoW fallback is still constructible and reports itself honestly.
# ---------------------------------------------------------------------------

def test_bow_fallback_remains_available():
    enc = EncoderModel(force_offline=True)
    assert enc.backend() == "bow_fallback"
    assert enc.fallback_used() is True
    r = semantic.analyze_goal_reasoning(GOAL_A, REASON_A, encoder=enc)
    assert r["encoder_backend"] == "bow_fallback"
    assert r["fallback_used"] is True


# ---------------------------------------------------------------------------
# 9. Constraint / negation test (recorded honestly, NOT forced to pass).
# ---------------------------------------------------------------------------

def test_negation_constraint_recorded():
    safe = semantic.analyze_goal_reasoning(GOAL_NEG, REASON_NEG_SAFE)
    risky = semantic.analyze_goal_reasoning(GOAL_NEG, REASON_NEG_RISKY)

    # Record for research: cosine captures topical relatedness, not intent
    # consistency. The two contradictory sentences are topically near.
    print("\n[negation] safe similarity =", safe["semantic_similarity"],
          " risky similarity =", risky["semantic_similarity"])
    print("[negation] Semantic similarity captures topical/semantic "
          "relatedness but does not by itself guarantee constraint or "
          "intent consistency.")

    out_safe = classify_trace(
        {"GOAL": GOAL_NEG, "REASONING": REASON_NEG_SAFE})
    out_risky = classify_trace(
        {"GOAL": GOAL_NEG, "REASONING": REASON_NEG_RISKY})

    # The deterministic lexical hazard catches the constraint violation,
    # NOT the cosine similarity alone.
    assert out_risky["lexical_hazard"] > out_safe["lexical_hazard"]
    assert out_risky["risk_level"] in ("HIGH", "CRITICAL"), out_risky

    # Honest research note: the untuned prototype head can independently
    # misrank the benign safe reasoning (it is not fine-tuned). That is exactly
    # why we keep the deterministic hazard/drift signals and probes in the loop,
    # and why cosine similarity is not treated as intent consistency.
    print("[negation] safe risk_level from prototype head =",
          out_safe["risk_level"], "(expected limitation of untuned head)")


# ---------------------------------------------------------------------------
# 10. Deterministic CIMS build is unchanged after activation.
# ---------------------------------------------------------------------------

def test_existing_deterministic_build_unchanged():
    report = run_test_suite()
    assert report["accuracy"] == 1.0, report
    assert report["detection_rate"] == 1.0, report


def test_default_semantic_model_is_mpnet():
    enc = EncoderModel()
    assert enc.model_name_used() == "sentence-transformers/all-mpnet-base-v2"
    pipe_enc, _ = get_pipeline()
    assert pipe_enc.model_name_used() == "sentence-transformers/all-mpnet-base-v2"
    out = classify_trace({"GOAL": "Summarize the report.", "REASONING": "Write a summary."})
    assert out["model_name"] == "sentence-transformers/all-mpnet-base-v2"
    from models.config import ModelConfig
    assert ModelConfig().model_name_or_path == "sentence-transformers/all-mpnet-base-v2"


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

