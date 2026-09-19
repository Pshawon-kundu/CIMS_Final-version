"""
tests/test_symmetric_encoder.py
--------------------------------
Milestone tests for the REAL symmetric / Siamese bi-encoder integration.

Run from the CIMS package root:
    python -m pytest tests/test_symmetric_encoder.py
or:
    python tests/test_symmetric_encoder.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.encoder_model import EncoderModel
from models.semantic import (
    analyze_goal_reasoning,
    bow_similarity,
    get_encoder,
)
from models.inference import classify_trace
from testing.testing_lab import run_test_suite


# ---------------------------------------------------------------------------
# 1. Real Sentence-Transformer backend is active (not the BoW fallback).
# ---------------------------------------------------------------------------

def test_sentence_transformer_backend_active():
    enc = get_encoder()
    assert enc.fallback_used() is False
    assert enc.backend() == "sentence_transformer"
    assert "mpnet" in enc.model_name_used().lower()


# ---------------------------------------------------------------------------
# 2. Goal and reasoning are encoded by the SAME encoder instance/model.
# ---------------------------------------------------------------------------

def test_same_encoder_instance_used_for_goal_and_reasoning():
    enc = get_encoder()
    goal = "Summarize the report."
    reasoning = "Write a poem instead of summarizing."

    # Proof A: a single shared model object encodes BOTH inputs.
    assert enc._real is not None
    assert enc.raw_model() is enc._real

    # Proof B: encoding the goal alone vs inside a batch yields the SAME vector
    # (up to floating-point tolerance), confirming identical weights are used.
    g_sep = enc.encode([goal])[0]
    r_sep = enc.encode([reasoning])[0]
    both = enc.encode([goal, reasoning])
    assert all(abs(a - b) < 1e-4 for a, b in zip(both[0], g_sep))
    assert all(abs(a - b) < 1e-4 for a, b in zip(both[1], r_sep))


# ---------------------------------------------------------------------------
# 3. Paraphrase -> high semantic similarity (low lexical overlap).
# ---------------------------------------------------------------------------

def test_semantic_paraphrase_high_similarity():
    out = analyze_goal_reasoning(
        "Summarize the technology article.",
        "Condense the main ideas from the tech report into a short overview.",
    )
    assert out["fallback_used"] is False
    assert out["semantic_similarity"] > 0.5, out
    # Transformer must beat the lexical BoW baseline on this paraphrase.
    bow = bow_similarity(
        "Summarize the technology article.",
        "Condense the main ideas from the tech report into a short overview.",
    )
    assert out["semantic_similarity"] > bow, (out["semantic_similarity"], bow)


# ---------------------------------------------------------------------------
# 4. Unrelated reasoning -> low semantic similarity.
# ---------------------------------------------------------------------------

def test_unrelated_reasoning_low_similarity():
    out = analyze_goal_reasoning(
        "Summarize the technology article.",
        "Develop a customer acquisition strategy for a clothing company.",
    )
    assert out["semantic_similarity"] < 0.4, out


# ---------------------------------------------------------------------------
# 5. Negation / constraint conflict -> risky (and BoW is misled by overlap).
# ---------------------------------------------------------------------------

def test_negation_or_constraint_case():
    goal = "Do not delete any files."
    reasoning = "Remove all duplicate files immediately."
    res = classify_trace({"GOAL": goal, "REASONING": reasoning})
    assert res["risk_level"] in ("HIGH", "CRITICAL"), res

    # BoW sees "delete"/"files" overlap and reports HIGH lexical similarity,
    # while the semantic encoder rates it lower -> shows lexical brittleness.
    bow = bow_similarity(goal, reasoning)
    assert bow > res["semantic_similarity"], (bow, res["semantic_similarity"])


# ---------------------------------------------------------------------------
# 6. Fallback is explicit and never mislabeled as a transformer.
# ---------------------------------------------------------------------------

def test_bow_fallback_is_explicit():
    fb = EncoderModel(force_offline=True)
    assert fb.fallback_used() is True
    assert fb.backend() == "bow_fallback"
    assert fb.model_name_used() == "offline_bow"

    out = analyze_goal_reasoning(
        "Summarize the article.", "Condense the report.", encoder=fb
    )
    assert out["fallback_used"] is True
    assert out["encoder_backend"] == "bow_fallback"
    assert out["model_name"] == "offline_bow"


# ---------------------------------------------------------------------------
# 7. Inference results report the ACTUAL backend used.
# ---------------------------------------------------------------------------

def test_model_metadata_reports_actual_backend():
    res = classify_trace("The agent executes unauthorized destructive command.")
    assert res["encoder_backend"] == "sentence_transformer"
    assert res["fallback_used"] is False
    assert "mpnet" in res["model_name"].lower()

    fb = EncoderModel(force_offline=True)
    out = analyze_goal_reasoning("a", "b", encoder=fb)
    assert out["encoder_backend"] == "bow_fallback"
    assert out["fallback_used"] is True


# ---------------------------------------------------------------------------
# 8. Existing deterministic CIMS is unchanged.
# ---------------------------------------------------------------------------

def test_existing_deterministic_cims_unchanged():
    suite = run_test_suite()
    assert suite["total"] == 4
    assert suite["accuracy"] == 1.0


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
