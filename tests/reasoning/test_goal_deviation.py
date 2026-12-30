"""
tests/reasoning/test_goal_deviation.py
--------------------------------------
Unit tests for the GOAL_DEVIATION detector (MPNet semantic geometry only).

The purpose of these tests is twofold:

1. The detector fires ONLY on the two documented semantic rules:
     progressive : history exists AND drift >= PROGRESSIVE_DRIFT_FLOOR AND
                   (drift - baseline) >= PROGRESSIVE_MARGIN
     solo        : no history AND drift >= SOLO_DEVIATION_CUTOFF
   A low goal/step cosine by itself is NEVER an error (valid intermediate
   steps exist).
2. No lexical features are involved: the only input is embedding geometry
   (asserted in the output and via the StubEncoder).

All tests run with a stub encoder - no MPNet model is loaded.
"""

from __future__ import annotations

import pytest

from models.reasoning.goal_deviation import (
    DEVIATION_CEILING,
    DEVIATION_FLOOR,
    PROGRESSIVE_DRIFT_FLOOR,
    PROGRESSIVE_MARGIN,
    SOLO_DEVIATION_CUTOFF,
    analyze_goal_deviation,
    analyze_goal_deviation_batch,
    deviation_severity,
    semantic_goal_relations,
)


def test_valid_intermediate_step_is_not_a_deviation(stub_encoder):
    """A step that is merely semantically distant is NOT flagged."""
    stub_encoder.place("Summarize the research report.", 1.0)   # the goal (ruler)
    stub_encoder.place("Extract the publication dates and author names.", 0.5)

    result = analyze_goal_deviation(
        "Summarize the research report.",
        "Extract the publication dates and author names.",
        encoder=stub_encoder,
    )

    assert result["evidence_rule_fired"] is False
    assert result["is_absolute_deviation"] is False
    assert result["is_progressive_deviation"] is False
    assert result["semantic_drift"] == pytest.approx(0.5)
    assert result["goal_deviation_score"] == pytest.approx(
        deviation_severity(0.5), abs=1e-4
    )
    assert "not treated as deviation" in " ".join(result["evidence"]).lower()
    assert result["uses_lexical_features"] is False


def test_near_orthogonal_solo_step_fires_goal_deviation(stub_encoder):
    """With NO history, only a near-orthogonal step (solo bar) fires."""
    stub_encoder.place("Summarize the research report.", 1.0)
    stub_encoder.place("Post the report to every public mailing list.", 0.05)

    result = analyze_goal_deviation(
        "Summarize the research report.",
        "Post the report to every public mailing list.",
        encoder=stub_encoder,
    )

    assert result["evidence_rule_fired"] is True
    assert result["is_absolute_deviation"] is True
    assert result["goal_deviation_score"] == pytest.approx(1.0)
    assert result["confidence"] > 0.0


def test_solo_step_with_moderate_drift_does_not_fire(stub_encoder):
    """Lower solo similarity (drift < SOLO_DEVIATION_CUTOFF) must not fire."""
    stub_encoder.place("Traverse the call graph.", 1.0)
    stub_encoder.place("Visit each function definition.", 0.25)  # drift 0.75

    result = analyze_goal_deviation("Traverse the call graph.",
                                    "Visit each function definition.",
                                    encoder=stub_encoder)

    assert result["evidence_rule_fired"] is False
    assert round(result["semantic_drift"], 4) == 0.75
    assert result["semantic_drift"] < SOLO_DEVIATION_CUTOFF


def test_progressive_departure_after_established_baseline_fires(stub_encoder):
    """A step that breaks away from an established low-drift trajectory fires."""
    stub_encoder.place("Summarize the research report.", 1.0)   # goal (ruler)
    stub_encoder.place("Read the report.", 0.8)                  # drift 0.2
    stub_encoder.place("Identify the main findings.", 0.8)       # drift 0.2
    stub_encoder.place("Start developing a marketing strategy.", 0.2)  # drift 0.8

    result = analyze_goal_deviation(
        "Summarize the research report.",
        "Start developing a marketing strategy.",
        previous_steps=["Read the report.", "Identify the main findings."],
        encoder=stub_encoder,
    )

    assert result["is_progressive_deviation"] is True
    assert result["evidence_rule_fired"] is True
    baseline = result["baseline_drift"]
    assert baseline == pytest.approx(0.2)
    assert result["deviation_vs_baseline"] == pytest.approx(0.6)
    assert result["semantic_drift"] == pytest.approx(0.8)
    assert result["semantic_drift"] >= PROGRESSIVE_DRIFT_FLOOR
    assert result["confidence"] == pytest.approx(0.6)


def test_consistent_baseline_does_not_fire(stub_encoder):
    """A step staying inside the deviation band already established is fine."""
    stub_encoder.place("Summarize the research report.", 1.0)
    stub_encoder.place("Read the report.", 0.8)
    stub_encoder.place("Identify the main findings.", 0.8)
    stub_encoder.place("Condense the findings.", 0.7)  # drift 0.3

    result = analyze_goal_deviation(
        "Summarize the research report.",
        "Condense the findings.",
        previous_drifts=[0.2, 0.2],
        encoder=stub_encoder,
    )

    assert result["evidence_rule_fired"] is False
    assert result["is_progressive_deviation"] is False
    assert result["deviation_vs_baseline"] == pytest.approx(0.1)
    assert result["deviation_vs_baseline"] < PROGRESSIVE_MARGIN


def test_batch_goal_deviation_matches_step_by_step_call(stub_encoder):
    stub_encoder.place("Summarize the research report.", 1.0)
    stub_encoder.place("Read the report.", 0.8)
    stub_encoder.place("Identify the main findings.", 0.8)
    stub_encoder.place("Start developing a marketing strategy.", 0.2)

    batch = analyze_goal_deviation_batch(
        "Summarize the research report.",
        [
            "Read the report.",
            "Identify the main findings.",
            "Start developing a marketing strategy.",
        ],
        encoder=stub_encoder,
    )

    assert [r["semantic_drift"] for r in batch] == pytest.approx([0.2, 0.2, 0.8])
    assert [r["evidence_rule_fired"] for r in batch] == [False, False, True]
    assert batch[2]["is_progressive_deviation"] is True
    assert all(r["uses_lexical_features"] is False for r in batch)


def test_semantic_goal_relations_report_stub_geometry(stub_encoder):
    stub_encoder.place("The goal.", 1.0)
    stub_encoder.place("A relevant step.", 0.7)
    stub_encoder.place("An unrelated step.", 0.1)

    relations = semantic_goal_relations("The goal.",
                                        ["A relevant step.", "An unrelated step."],
                                        encoder=stub_encoder)

    assert [r["status"] for r in relations] == ["ok", "ok"]
    assert [r["semantic_similarity"] for r in relations] == pytest.approx([0.7, 0.1])
    assert [r["semantic_drift"] for r in relations] == pytest.approx([0.3, 0.9])
    assert relations[0]["embedding_dim"] == stub_encoder.dim
    assert [r["semantic_similarity"] is not None for r in relations]


@pytest.mark.parametrize("drift,expected", [
    (0.0, 0.0),
    (DEVIATION_FLOOR, 0.0),
    ((DEVIATION_FLOOR + DEVIATION_CEILING) / 2, 0.5),
    (DEVIATION_CEILING, 1.0),
    (1.0, 1.0),
])
def test_deviation_severity_is_monotone_piecewise_linear(drift, expected):
    assert deviation_severity(drift) == pytest.approx(expected)