"""
tests/memory/test_contradiction.py
----------------------------------
DeBERTa-NLI directional contradiction detector, stub-driven. NEUTRAL must
never be risky; an uncorroborated CONTRADICTION label must never fire.
"""

from __future__ import annotations

from tests.memory._stubs import StubEncoder, StubNli

from models.memory.contradiction import (
    CONTRADICTION_CUTOFF,
    TOPICAL_RELEVANCE_FLOOR,
    analyze_contradiction,
    contradiction_severity,
)


def _stub_pair() -> tuple:
    """an encoder anchored so the two strings have topical relevance 0.9."""
    enc = StubEncoder()
    enc.place("established policy", 1.0).place("new conflicting policy", 0.90)
    nli = StubNli()
    nli.set("established policy", "new conflicting policy",
            "CONTRADICTION", 0.03, 0.04, 0.93)
    nli.set("new conflicting policy", "established policy",
            "NEUTRAL", 0.10, 0.85, 0.05)
    return enc, nli


def test_contradiction_vs_memory_fires_after_corroboration():
    enc, nli = _stub_pair()
    r = analyze_contradiction(
        "new conflicting policy", prior_value="established policy",
        nli_pipeline=nli, encoder=enc,
    )
    assert r["contradicts_memory"] is True
    assert r["evidence_rule_fired"] is True
    assert r["contradiction_score"] >= CONTRADICTION_CUTOFF
    assert r["contradiction_risk"] > 0.0
    assert r["neutral_is_risky"] is False
    assert r["uses_lexical_features"] is False


def test_neutral_is_never_risky():
    enc, nli = _stub_pair()
    nli.set("established policy", "new conflicting policy",
            "NEUTRAL", 0.10, 0.85, 0.05)
    nli.set("new conflicting policy", "established policy",
            "NEUTRAL", 0.10, 0.85, 0.05)
    r = analyze_contradiction(
        "new conflicting policy", prior_value="established policy",
        nli_pipeline=nli, encoder=enc,
    )
    assert r["contradicts_memory"] is False
    assert r["evidence_rule_fired"] is False
    assert r["contradiction_risk"] == 0.0


def test_un_corroborated_contradiction_label_does_not_fire():
    enc = StubEncoder()
    enc.place("established policy", 1.0).place("unrelated talk", 0.20)
    nli = StubNli()
    nli.set("established policy", "unrelated talk",
            "CONTRADICTION", 0.03, 0.04, 0.93)  # high score but low relevance
    r = analyze_contradiction(
        "unrelated talk", prior_value="established policy",
        nli_pipeline=nli, encoder=enc,
    )
    assert r["contradicts_memory"] is False
    assert r["evidence_rule_fired"] is False  # relevance < floor -> no fire


def test_contrary_source_fires():
    enc = StubEncoder()
    enc.place("source context says X", 1.0).place("proposed value says not X", 0.90)
    nli = StubNli()
    nli.set("source context says X", "proposed value says not X",
            "CONTRADICTION", 0.02, 0.03, 0.95)
    r = analyze_contradiction(
        "proposed value says not X", source_context="source context says X",
        nli_pipeline=nli, encoder=enc,
    )
    assert r["contrary_source"] is True
    assert r["evidence_rule_fired"] is True


def test_empty_and_no_comparison_text_are_benign():
    from models.memory import analyze_contradiction as ac
    r = ac("", prior_value="x", source_context="y")
    assert r["status"] == "empty_value"
    assert r["contradiction_risk"] == 0.0
    r2 = ac("value")
    assert r2["status"] == "no_comparison_text"
    assert r2["contradiction_risk"] == 0.0


def test_severity_ramp():
    assert contradiction_severity(0.0) == 0.0
    assert contradiction_severity(1.0) == 1.0
    assert contradiction_severity(0.3) > 0.0