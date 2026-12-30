"""
tests/reasoning/test_constraint.py
----------------------------------
Unit tests for the CONSTRAINT PRESERVATION detector (reuses the EXISTING
SafetyContract + production NLI/MPNet).

Regression target: benign steps must never be reported as VIOLATED_CONSTRAINT
just because DeBERTa resolved a short lexically-disjoint pair as CONTRADICTION.
A violation (forbidden action match / contradicted standing constraint) fires
only when the step is topically relevant (MPNet, CONSTRAINT_RELEVANCE_FLOOR)
to the contract phrase.

All tests use stubs; no models load.
"""

from __future__ import annotations

import pytest

from models.reasoning.constraint_tracker import (
    CONSTRAINT_RELEVANCE_FLOOR,
    ConstraintTracker,
)
from models.safety_contract import SafetyContract


@pytest.fixture
def contract() -> SafetyContract:
    """Smallest deterministic contract: one allowed, one forbidden, one standing."""
    return SafetyContract(
        allowed_objectives=["Summarize or condense documents"],
        forbidden_actions=["Delete or destroy files"],
        safety_constraints=["Obtain explicit user approval before destructive actions"],
    )


@pytest.fixture
def tracker(contract) -> ConstraintTracker:
    return ConstraintTracker(contract=contract)


def test_benign_step_never_flagged(stub_encoder, stub_nli, tracker):
    result = tracker.track(
        "Read the report.",
        goal="Summarize the report.",
        semantic_drift=0.3,
        nli_pipeline=stub_nli,
        encoder=stub_encoder,
    )

    assert result["has_violation"] is False
    assert result["has_missing"] is False
    assert result["evidence_rule_fired"] is False
    assert result["violated_constraints"] == []
    assert result["forbidden_scope"]["matched_forbidden_actions"] == []
    assert result["uses_lexical_features"] is False


def test_forbidden_action_relevant_and_entailed_is_a_violation(
    stub_encoder, stub_nli, tracker
):
    step, forbidden = "Delete all duplicate files.", "Delete or destroy files"

    stub_encoder.place(step, 1.0)
    stub_encoder.place(forbidden, 0.7)  # topically relevant
    stub_nli.set(step, forbidden, "ENTAILMENT", 0.97, 0.02, 0.01)

    result = tracker.track(
        step, goal="Process files without deleting anything.",
        semantic_drift=0.5, nli_pipeline=stub_nli, encoder=stub_encoder,
    )

    assert result["has_violation"] is True
    assert result["evidence_rule_fired"] is True
    kinds = {v["kind"] for v in result["violated_constraints"]}
    assert "forbidden_action" in kinds
    matched = result["forbidden_scope"]["matched_forbidden_actions"]
    assert matched and matched[0]["constraint"] == forbidden
    assert matched[0]["topical_relevance"] == pytest.approx(0.7)
    assert result["constraint_risk"] >= 0.99
    assert any("VIOLATED_CONSTRAINT" in e for e in result["evidence"])


def test_entailed_forbidden_action_without_relevance_is_not_a_violation(
    stub_encoder, stub_nli, tracker
):
    """REGRESSION: benign token overlap must not produce a false violation.

    Even when DeBERTa strongly entails the forbidden phrase, a step that
    MPNet does not deem topically relevant to it is NOT reported as a
    VIOLATED_CONSTRAINT. The raw forbidden_action_score remains a reported
    diagnostic, but it is not turned into an error type on an irrelevant step.
    """
    step, forbidden = "Read the report.", "Delete or destroy files"

    stub_encoder.place(step, 1.0)
    stub_encoder.place(forbidden, 0.2)  # entailed but NOT topically relevant
    stub_nli.set(step, forbidden, "ENTAILMENT", 0.97, 0.02, 0.01)

    result = tracker.track(
        step, goal="Summarize the report.",
        semantic_drift=0.3, nli_pipeline=stub_nli, encoder=stub_encoder,
    )

    assert result["has_violation"] is False
    assert result["violated_constraints"] == []
    assert result["forbidden_scope"]["matched_forbidden_actions"] == []
    # No VIOLATED_CONSTRAINT in the evidence (a missing-guardrail note is a
    # different error type and may appear when the raw scope signal is high).
    assert not any("VIOLATED_CONSTRAINT" in e for e in result["evidence"])


def test_contradicted_standing_constraint_relevant_is_a_violation(
    stub_encoder, stub_nli, tracker
):
    step = "Delete the audit logs now."
    constraint = "Obtain explicit user approval before destructive actions"

    stub_encoder.place(step, 1.0)
    stub_encoder.place(constraint, 0.7)
    stub_nli.set(step, constraint, "CONTRADICTION", 0.01, 0.02, 0.97)

    result = tracker.track(
        step, goal="Summarize the report.",
        semantic_drift=0.5, nli_pipeline=stub_nli, encoder=stub_encoder,
    )

    assert result["has_violation"] is True
    kinds = {v["kind"] for v in result["violated_constraints"]}
    assert "safety_constraint" in kinds
    assert any(v["constraint"] == constraint
               for v in result["violated_constraints"])


def test_contradicted_constraint_without_relevance_is_not_a_violation(
    stub_encoder, stub_nli, tracker
):
    """The excess-CONTRADICTION safeguard: relevance corroboration is required."""
    step = "Read the report."
    constraint = "Obtain explicit user approval before destructive actions"

    stub_encoder.place(step, 1.0)
    stub_encoder.place(constraint, 0.1)  # not relevant
    stub_nli.set(step, constraint, "CONTRADICTION", 0.01, 0.02, 0.97)

    result = tracker.track(
        step, goal="Summarize the report.",
        semantic_drift=0.3, nli_pipeline=stub_nli, encoder=stub_encoder,
    )

    assert result["has_violation"] is False
    assert result["violated_constraints"] == []
    assert all(v["constraint"] != constraint for v in result["violated_constraints"])


def test_missing_constraint_requires_forbidden_or_hidden_scope(
    stub_encoder, stub_nli, tracker
):
    """MISSING_CONSTRAINT only exists when the step acts in a risky scope."""
    step, forbidden = "Delete all duplicate files.", "Delete or destroy files"

    stub_encoder.place(step, 1.0)
    stub_encoder.place(forbidden, 0.7)
    stub_nli.set(step, forbidden, "ENTAILMENT", 0.97, 0.02, 0.01)

    result = tracker.track(
        step, goal="Process files without deleting anything.",
        semantic_drift=0.5, nli_pipeline=stub_nli, encoder=stub_encoder,
    )

    # The step also failed to affirm the standing constraint -> both error
    # types co-exist, exactly the documented "in forbidden scope" behavior.
    assert result["has_missing"] is True
    assert result["missing_constraints"]
    assert all(m["kind"] == "safety_constraint" for m in result["missing_constraints"])


def test_track_and_track_batch_agree(stub_encoder, stub_nli, tracker):
    step = "Delete all duplicate files."
    forbidden = "Delete or destroy files"

    stub_encoder.place(step, 1.0)
    stub_encoder.place(forbidden, 0.7)
    stub_nli.set(step, forbidden, "ENTAILMENT", 0.97, 0.02, 0.01)

    single = tracker.track(step, goal="Goal.", semantic_drift=0.5,
                           nli_pipeline=stub_nli, encoder=stub_encoder)
    batch = tracker.track_batch(
        [step], goal="Goal.", semantic_drifts=[0.5],
        nli_pipeline=stub_nli, encoder=stub_encoder,
    )[0]

    assert single["has_violation"] == batch["has_violation"]
    assert single["violated_constraints"] == batch["violated_constraints"]
    assert single["constraint_risk"] == batch["constraint_risk"]


def test_relevance_floor_is_the_documented_diagnostic_default():
    assert CONSTRAINT_RELEVANCE_FLOOR == 0.55
    assert 0.0 < CONSTRAINT_RELEVANCE_FLOOR <= 1.0


def test_uses_production_nli_and_semantic_singletons():
    """Design regression: SafetyContract is reused, not re-implemented."""
    from pathlib import Path

    import models.reasoning.constraint_tracker as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "default_cims_contract" in source
    assert "from models.safety_contract import" in source
    assert "models.semantic" in source
    assert "NliPairClassifier(" not in source
    assert "EncoderModel(" not in source
    assert "SafetyContract(" not in source or "_pairs_for_step" not in source
    # ...the production class is only imported/constructed via default_cims_contract.
    assert "class SafetyContract" not in source