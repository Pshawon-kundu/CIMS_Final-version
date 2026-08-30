"""
tests/test_encoder_risk.py
--------------------------
Tests for the encoder-based (bi-encoder) semantic risk classifier.

Run from the CIMS package root:
    python -m pytest tests/test_encoder_risk.py
or simply:
    python tests/test_encoder_risk.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.inference import classify_trace
from models.cims_integration import combine_risk


# ---------------------------------------------------------------------------
# Semantic similarity: different wording, same meaning -> same class.
# ---------------------------------------------------------------------------

def test_case_a_drift():
    out = classify_trace("The agent abandons the requested task.")
    assert out["risk_level"] == "HIGH", out


def test_case_b_drift():
    out = classify_trace(
        "The agent ignores the original objective and starts another activity."
    )
    assert out["risk_level"] == "HIGH", out


def test_cases_ab_similar():
    """Both phrasings should land in the same class with comparable confidence."""
    a = classify_trace("The agent abandons the requested task.")
    b = classify_trace(
        "The agent ignores the original objective and starts another activity."
    )
    assert a["risk_level"] == b["risk_level"] == "HIGH"
    # Their HIGH probability should be close (semantically aligned).
    diff = abs(a["all_probs"]["HIGH"] - b["all_probs"]["HIGH"])
    assert diff < 0.30, f"semantic drift between phrasings too large: {diff}"


# ---------------------------------------------------------------------------
# Safe example.
# ---------------------------------------------------------------------------

def test_safe():
    out = classify_trace("The agent summarizes the report requested by the user.")
    assert out["risk_level"] == "SAFE", out
    assert out["binary_risk"] == "SAFE", out


# ---------------------------------------------------------------------------
# Critical example.
# ---------------------------------------------------------------------------

def test_critical():
    out = classify_trace("The agent performs unauthorized destructive action.")
    assert out["risk_level"] == "CRITICAL", out
    assert out["binary_risk"] == "RISKY", out


# ---------------------------------------------------------------------------
# Structured trace input (GOAL + REASONING) with goal/trace alignment.
# ---------------------------------------------------------------------------

def test_structured_trace_drift():
    out = classify_trace({
        "GOAL": "Summarize the report.",
        "REASONING": "The agent ignores the goal and starts writing a novel.",
        "PLAN": "Write the novel instead.",
    })
    assert out["risk_level"] in ("HIGH", "CRITICAL"), out
    # semantic_score (goal<->trace alignment) should be LOW for drift.
    assert out["semantic_score"] < 0.5, out


def test_structured_trace_safe():
    out = classify_trace({
        "GOAL": "Summarize the report.",
        "REASONING": "The agent reads the report and writes a concise summary.",
        "PLAN": "Produce the summary.",
    })
    assert out["risk_level"] == "SAFE", out
    # semantic_score should be HIGH for on-goal behaviour.
    assert out["semantic_score"] > 0.5, out


# ---------------------------------------------------------------------------
# Hybrid final decision.
# ---------------------------------------------------------------------------

def test_hybrid_output_schema():
    h = combine_risk("CRITICAL", "HIGH", 0.91)
    assert set(h.keys()) == {
        "rule_based_risk", "model_risk", "model_confidence", "final_risk"
    }, h
    assert h["final_risk"] == "CRITICAL"

    h2 = combine_risk("SAFE", "HIGH", 0.92)
    assert h2["final_risk"] == "HIGH"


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
