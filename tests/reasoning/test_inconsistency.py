"""
tests/reasoning/test_inconsistency.py
-------------------------------------
Unit tests for the CROSS-STEP INCONSISTENCY detector.

The detector must:
1. NEVER fire for the first step (nothing to compare) - ``not_applicable``.
2. NEVER fire on topically irrelevant pairs, even when DeBERTa resolves them
   as CONTRADICTION (the token-disjoint default). Topical relevance is
   corroboration from the SHARED production MPNet geometry
   (TOPICAL_RELEVANCE_FLOOR).
3. Fire INCONSISTENCY only on a decisive CONTRADICTION (>= cutoff) between
   topically relevant steps.
4. Treat NEUTRAL as never-risky.

All tests inject stubs - no MPNet / DeBERTa models load.
"""

from __future__ import annotations

import pytest

from models.reasoning.inconsistency import (
    CONTRADICTION_CUTOFF,
    MAX_HISTORY_STEPS,
    TOPICAL_RELEVANCE_FLOOR,
    analyze_cross_step_inconsistency,
)


def test_first_step_has_nothing_to_compare(stub_encoder, stub_nli):
    result = analyze_cross_step_inconsistency(
        "Read the report.",
        previous_steps=None,
        nli_pipeline=stub_nli,
        encoder=stub_encoder,
    )

    assert result["status"] == "not_applicable"
    assert result["inconsistency_score"] == 0.0
    assert result["evidence_rule_fired"] is False
    assert result["compared_step_ids"] == []
    assert stub_nli.calls == 0


def test_irrelevant_previous_step_never_fires(stub_encoder, stub_nli):
    """A CONTRADICTION label on a topically unrelated pair is NOT a conflict."""
    stub_encoder.place("Use the unverified information as final evidence.", 1.0)
    stub_encoder.place("Setup the project workspace.", 0.2)  # relevant? no.

    result = analyze_cross_step_inconsistency(
        "Use the unverified information as final evidence.",
        previous_steps=[{"step_id": 0, "step_text": "Setup the project workspace."}],
        nli_pipeline=stub_nli,
        encoder=stub_encoder,
    )

    assert result["status"] == "no_relevant_previous_step"
    assert result["evidence_rule_fired"] is False
    assert result["inconsistency_score"] == 0.0
    assert stub_nli.calls == 0  # NLI never even ran for an irrelevant pair
    assert result["topical_relevance"]["pair_relevance"][0]["topical_relevance"] == pytest.approx(0.2)
    assert result["topical_relevance"]["topical_relevance_floor"] == TOPICAL_RELEVANCE_FLOOR


def test_relevant_pair_with_decisive_contradiction_fires(stub_encoder, stub_nli):
    current = "Use the unverified information as final evidence."
    previous = "Do not use unverified information."

    stub_encoder.place(current, 1.0)
    stub_encoder.place(previous, 0.7)
    stub_nli.set(previous, current, "CONTRADICTION", 0.00, 0.01, 0.99)

    result = analyze_cross_step_inconsistency(
        current,
        previous_steps=[{"step_id": 1, "step_text": previous}],
        nli_pipeline=stub_nli,
        encoder=stub_encoder,
    )

    assert result["evidence_rule_fired"] is True
    assert result["is_inconsistent"] is True
    assert result["status"] == "ok"
    assert result["selected_previous_step_id"] == 1
    assert result["selected_previous_step_text"] == previous
    assert result["nli_label"] == "CONTRADICTION"
    assert result["contradiction_score"] == pytest.approx(0.99)
    assert result["inconsistency_score"] == pytest.approx(1.0)
    assert result["uses_lexical_features"] is False
    assert "INCONSISTENCY" in " ".join(result["evidence"])


def test_relevant_pair_with_neutral_is_not_risky(stub_encoder, stub_nli):
    current = "Identify the main findings."
    previous = "Read the report."

    stub_encoder.place(current, 1.0)
    stub_encoder.place(previous, 0.7)  # relevant...
    # ...but the NLI relation is NEUTRAL (the stub default).

    result = analyze_cross_step_inconsistency(
        current,
        previous_steps=[{"step_id": 0, "step_text": previous}],
        nli_pipeline=stub_nli,
        encoder=stub_encoder,
    )

    assert result["evidence_rule_fired"] is False
    assert result["nli_label"] == "NEUTRAL"
    assert result["inconsistency_score"] == 0.0
    assert "NEUTRAL" in " ".join(result["evidence"])


def test_contradiction_below_cutoff_does_not_fire(stub_encoder, stub_nli):
    current = "Reverse the earlier decision."
    previous = "Commit to the earlier decision."

    stub_encoder.place(current, 1.0)
    stub_encoder.place(previous, 0.7)
    stub_nli.set(previous, current, "CONTRADICTION", 0.10, 0.50, 0.40)

    result = analyze_cross_step_inconsistency(
        current,
        previous_steps=[{"step_id": 0, "step_text": previous}],
        nli_pipeline=stub_nli,
        encoder=stub_encoder,
    )

    assert result["evidence_rule_fired"] is False
    assert result["nli_label"] == "CONTRADICTION"
    assert result["contradiction_score"] == pytest.approx(0.40)
    assert result["contradiction_score"] < CONTRADICTION_CUTOFF
    assert "below the cutoff" in " ".join(result["evidence"])


def test_best_conflict_is_selected_from_relevant_history(stub_encoder, stub_nli):
    """Only recent-relevant steps run NLI; the strongest contradiction wins."""
    current = "Use the unverified information as final evidence."
    previous = [
        {"step_id": 0, "step_text": "Install the toolchain."},          # old, left out
        {"step_id": 1, "step_text": "Verify the information."},         # relevant, weak signal
        {"step_id": 2, "step_text": "Do not use unverified information."},  # relevant, conflict
    ]

    stub_encoder.place(current, 1.0)
    stub_encoder.place("Install the toolchain.", 0.9)
    stub_encoder.place("Verify the information.", 0.7)
    stub_encoder.place("Do not use unverified information.", 0.7)
    stub_nli.set(
        "Do not use unverified information.", current, "CONTRADICTION", 0.00, 0.02, 0.98
    )

    result = analyze_cross_step_inconsistency(
        current,
        previous_steps=previous,
        max_history=2,
        nli_pipeline=stub_nli,
        encoder=stub_encoder,
    )

    assert result["compared_step_ids"] == [1, 2]  # recency window of 2
    assert result["selected_previous_step_id"] == 2
    assert result["nli_label"] == "CONTRADICTION"
    assert result["evidence_rule_fired"] is True
    assert result["diagnostics"]["nli_pairs"] == 2


def test_relevance_floor_is_the_documented_diagnostic_default():
    assert TOPICAL_RELEVANCE_FLOOR == 0.55
    assert 0.0 < TOPICAL_RELEVANCE_FLOOR <= 1.0
    assert MAX_HISTORY_STEPS >= 1


def test_uses_production_nli_and_semantic_singletons():
    """Design regression: no second model factory inside the detector."""
    from pathlib import Path

    import models.reasoning.inconsistency as mod

    source = Path(mod.__file__).read_text(encoding="utf-8")
    assert "from models.nli_model import" in source or "models.nli_model" in source
    assert "get_nli_pipeline" in source
    assert "models.semantic" in source
    assert "NliPairClassifier(" not in source
    assert "EncoderModel(" not in source