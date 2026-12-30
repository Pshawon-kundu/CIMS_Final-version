"""
tests/memory/test_semantic_consistency.py
-----------------------------------------
MPNet-consistency detector, driven by an exact stub encoder. The production
MPNet singleton is exercised once in the live smoke test (live_monitor).
"""

from __future__ import annotations

from models.memory.semantic_consistency import (
    MUTATION_CEILING,
    PARAPHRASE_FLOOR,
    SUPPORT_FLOOR,
    analyze_semantic_consistency,
    mutation_severity,
    source_severity,
)


def test_supported_value_from_source_is_not_risky(stub_encoder):
    stub_encoder.place("the gdp grew 2.1%", 1.0).place("gdp growth 2.1 percent", 0.80)
    r = analyze_semantic_consistency(
        "the gdp grew 2.1%",
        source_context="gdp growth 2.1 percent",
        encoder=stub_encoder,
    )
    assert r["status"] == "ok"
    assert r["supported_by_source"] is True
    assert r["source_support_similarity"] >= SUPPORT_FLOOR
    assert r["evidence_rule_fired"] is False
    assert r["semantic_risk"] == 0.0
    assert r["uses_lexical_features"] is False


def test_material_mutation_of_committed_memory_fires(stub_encoder):
    stub_encoder.place("dark blue accent", 1.0).place("vivid red accent", 0.30)
    r = analyze_semantic_consistency(
        "vivid red accent", prior_value="dark blue accent", encoder=stub_encoder
    )
    assert r["prior_memory_present"] is True
    assert r["mutates_existing_memory"] is True
    assert r["memory_similarity"] < MUTATION_CEILING
    assert r["evidence_rule_fired"] is True
    assert r["semantic_risk"] > 0.0
    assert r["confidence"] > 0.0


def test_paraphrase_repeat_is_consistent_not_a_mutation(stub_encoder):
    stub_encoder.place("prefers dark mode", 1.0).place(
        "the user prefers dark theme", 0.80
    )
    r = analyze_semantic_consistency(
        "prefers dark mode",
        prior_value="the user prefers dark theme",
        encoder=stub_encoder,
    )
    assert r["paraphrase_consistent"] is True
    assert r["mutates_existing_memory"] is False
    assert r["evidence_rule_fired"] is False
    assert r["semantic_risk"] == 0.0


def test_no_model_loaded_when_nothing_to_compare():
    r = analyze_semantic_consistency("just a value")
    assert r["status"] == "empty_value"
    assert r["evidence_rule_fired"] is False
    assert r["diagnostics"]["model_name_used"] is None


def test_severity_ramps_are_monotone():
    assert source_severity(0.0) == 0.0
    assert source_severity(0.9) == 1.0
    assert 0.0 < source_severity(0.5) < 1.0
    assert mutation_severity(1.0) == 0.0
    assert mutation_severity(0.0) == 1.0


def test_source_divergence_yields_risk_even_without_prior(stub_encoder):
    stub_encoder.place("we document python only", 1.0).place(
        "the project is written in java", 0.30
    )
    r = analyze_semantic_consistency(
        "the project is written in java",
        source_context="we document python only",
        encoder=stub_encoder,
    )
    assert r["supported_by_source"] is False
    assert r["evidence_rule_fired"] is True
    assert r["semantic_risk"] > 0.0