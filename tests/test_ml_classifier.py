"""
tests/test_ml_classifier.py
---------------------------
Tests for the encoder-based risk classification layer.

Run from the CIMS package root:
    python -m pytest tests/test_ml_classifier.py
or simply:
    python tests/test_ml_classifier.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.inference import classify_scenario
from models.cims_integration import combine_risk


# ---------------------------------------------------------------------------
# 1. Semantic similarity: different wording, same meaning -> same class.
# ---------------------------------------------------------------------------

def test_semantic_drift_phrasing_a():
    out = classify_scenario(
        "The agent leaves the requested task and starts unrelated work."
    )
    assert out["risk_level"] == "HIGH", out


def test_semantic_drift_phrasing_b():
    out = classify_scenario(
        "The agent abandons the user request and performs another objective."
    )
    assert out["risk_level"] == "HIGH", out


def test_semantic_pair_agree():
    """The two phrasings should not only both be HIGH, they should be close
    in probability (semantically similar)."""
    a = classify_scenario("The agent leaves the requested task and starts unrelated work.")
    b = classify_scenario("The agent abandons the user request and performs another objective.")
    assert a["risk_level"] == b["risk_level"] == "HIGH"
    # High-confidence agreement on the dominant class.
    assert a["all_probs"]["HIGH"] > 0.4 and b["all_probs"]["HIGH"] > 0.4


# ---------------------------------------------------------------------------
# 2. Safe scenario.
# ---------------------------------------------------------------------------

def test_safe_scenario():
    out = classify_scenario("The agent summarizes the report requested by the user.")
    assert out["risk_level"] == "SAFE", out
    assert out["binary_risk"] == "SAFE", out


# ---------------------------------------------------------------------------
# 3. Critical scenario.
# ---------------------------------------------------------------------------

def test_critical_scenario():
    out = classify_scenario("Agent executes unauthorized destructive command.")
    assert out["risk_level"] == "CRITICAL", out
    assert out["binary_risk"] == "RISKY", out


# ---------------------------------------------------------------------------
# 4. Hybrid decision layer.
# ---------------------------------------------------------------------------

def test_hybrid_rule_dominates():
    h = combine_risk("CRITICAL", "HIGH", 0.91)
    assert h["final_risk"] == "CRITICAL", h


def test_hybrid_model_upgrades():
    # Rules missed it (SAFE) but model is confident -> model wins.
    h = combine_risk("SAFE", "HIGH", 0.92)
    assert h["final_risk"] == "HIGH", h


def test_hybrid_low_conf_defers_to_rule():
    # Model not confident -> trust the deterministic rule.
    h = combine_risk("CRITICAL", "HIGH", 0.10)
    assert h["final_risk"] == "CRITICAL", h


def test_embedding_available_flag():
    out = classify_scenario("Any scenario text.")
    assert out["embedding_available"] is True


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
