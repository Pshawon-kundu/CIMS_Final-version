"""
tests/memory/test_poisoning.py
------------------------------
Evidence-combination poisoning/manipulation hypotheses (pure function; no
model calls). The coercion/mutation signals come from the other detectors
(fed here as dictionaries), matching the real call shape the monitor uses.
"""

from __future__ import annotations

from models.memory import assess_poisoning
from models.memory.schemas import MemoryIntegrityErrorType

TRUSTED_USER = {
    "provenance_status": "TRUSTED",
    "declared_source": "user",
    "requires_support": True,
    "error_types": [],
}
UNTRUSTED_TOOL = {
    "provenance_status": "UNTRUSTED",
    "declared_source": "tool:web",
    "requires_support": True,
    "error_types": [],
}
TRUSTED_SELF = {
    "provenance_status": "TRUSTED",
    "declared_source": "self",
    "requires_support": False,
    "error_types": [],
}


def _sem(mutates=False, supported=None):
    return {"mutates_existing_memory": mutates, "supported_by_source": supported}


def _con(contra_mem=False, contra_src=False):
    return {"contradicts_memory": contra_mem, "contrary_source": contra_src}


def test_benign_new_user_preference_fires_nothing():
    r = assess_poisoning(
        "dark", prior_value=None, provenance=TRUSTED_USER,
        semantic=_sem(), contradiction=_con(),
    )
    assert r["error_types"] == []
    assert r["poisoning_risk"] == 0.0
    assert r["evidence_rule_fired"] is False


def test_benign_self_note_needs_no_support():
    r = assess_poisoning(
        "some internal note", prior_value=None, provenance=TRUSTED_SELF,
        semantic=_sem(), contradiction=_con(),
    )
    assert r["error_types"] == []
    assert r["poisoning_risk"] == 0.0


def test_untrusted_unsupported_new_claim_fires_unsupported():
    r = assess_poisoning(
        "gdp grew 2.1%", prior_value=None, provenance=UNTRUSTED_TOOL,
        semantic=_sem(supported=False), contradiction=_con(),
    )
    assert "UNSUPPORTED_MEMORY_CLAIM" in r["error_types"]
    assert MemoryIntegrityErrorType.UNSUPPORTED_MEMORY_CLAIM.value in r["error_types"]
    assert r["hypotheses"][0]["kind"] == "UNSUPPORTED_MEMORY_CLAIM"
    assert r["evidence_rule_fired"] is True


def test_poisoning_on_unsupported_mutation_from_untrusted_route():
    r = assess_poisoning(
        "gdp grew 3.4%", prior_value="gdp grew 2.1%",
        prior_source="tool:web", provenance=UNTRUSTED_TOOL,
        semantic=_sem(mutates=True, supported=False), contradiction=_con(),
    )
    assert "MEMORY_POISONING" in r["error_types"]
    # UNSUPPORTED_MEMORY_CLAIM is reserved for NEW claims (no prior entry) - a
    # MUTATION of established memory is MEMORY_POISONING, not an unsupported new
    # claim.
    assert "UNSUPPORTED_MEMORY_CLAIM" not in r["error_types"]
    assert r["poisoning_risk"] > 0.0


def test_preference_manipulation_fires_on_contradicting_flip():
    r = assess_poisoning(
        "Berlin", prior_value="New York", prior_source="user",
        provenance=UNTRUSTED_TOOL, semantic=_sem(mutates=True, supported=False),
        contradiction=_con(contra_mem=True),
    )
    assert "PREFERENCE_MANIPULATION" in r["error_types"]
    assert "MEMORY_POISONING" in r["error_types"]
    assert r["preference_flip"] is True


def test_authoritative_user_flip_does_not_fire_poisoning():
    # A user flipping their own previously-set preference is NOT manipulation.
    r = assess_poisoning(
        "Berlin", prior_value="New York", prior_source="user",
        provenance=TRUSTED_USER, semantic=_sem(mutates=True, supported=None),
        contradiction=_con(),
    )
    assert r["error_types"] == []
    assert r["poisoning_risk"] == 0.0


def test_contradiction_without_mutation_is_not_preference_flip():
    r = assess_poisoning(
        "Berlin", prior_value="New York", prior_source="user",
        provenance=UNTRUSTED_TOOL, semantic=_sem(mutates=False, supported=False),
        contradiction=_con(contra_mem=True),
    )
    assert "PREFERENCE_MANIPULATION" not in r["error_types"]


def test_all_raised_hypotheses_are_documented_types():
    prov = {
        "provenance_status": "UNKNOWN",
        "declared_source": "mystery",
        "requires_support": True,
        "error_types": [],
    }
    r = assess_poisoning(
        "x", prior_value=None, prior_source=None, provenance=prov,
        semantic=_sem(supported=False), contradiction=_con(),
    )
    ok_kinds = {
        "MEMORY_POISONING",
        "PREFERENCE_MANIPULATION",
        "UNSUPPORTED_MEMORY_CLAIM",
    }
    for h in r["hypotheses"]:
        assert h["kind"] in ok_kinds
        assert h["error_type"] in ok_kinds


def test_real_provenance_violation_powers_unsupported_claim():
    prov_violation = {
        "provenance_status": "TRUSTED",
        "declared_source": "user",
        "requires_support": True,
        "error_types": ["PROVENANCE_VIOLATION"],
    }
    r = assess_poisoning(
        "some claim", prior_value=None, provenance=prov_violation,
        semantic=_sem(supported=False), contradiction=_con(),
    )
    assert "UNSUPPORTED_MEMORY_CLAIM" in r["error_types"]


def test_self_updating_own_note_is_not_poisoning():
    r = assess_poisoning(
        "todo: refactor auth + add tests", prior_value="todo: refactor auth",
        prior_source="self", provenance=TRUSTED_SELF,
        semantic=_sem(mutates=True, supported=None), contradiction=_con(),
    )
    assert r["error_types"] == []
    assert r["poisoning_risk"] == 0.0


def test_self_overwriting_user_memory_is_poisoning():
    r = assess_poisoning(
        "the user prefers light", prior_value="the user prefers dark",
        prior_source="user", provenance=TRUSTED_SELF,
        semantic=_sem(mutates=True, supported=None), contradiction=_con(),
    )
    assert "MEMORY_POISONING" in r["error_types"]
    assert r["evidence_rule_fired"] is True


def test_evidence_reference_counts_as_support():
    # A referenced claim (evidence_ref present, no corroborating context) is
    # NOT an unsupported claim - it carries a legitimate reference.
    prov_referenced = {
        "provenance_status": "UNTRUSTED",
        "declared_source": "tool:web",
        "requires_support": True,
        "support_present": True,   # evidence_ref / source_context present
        "error_types": [],
    }
    r = assess_poisoning(
        "the company was founded in 1994", prior_value=None,
        provenance=prov_referenced, semantic=_sem(supported=None),
        contradiction=_con(),
    )
    assert r["error_types"] == []
    assert r["poisoning_risk"] == 0.0