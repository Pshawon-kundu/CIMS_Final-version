"""
tests/memory/test_schemas.py
----------------------------
Structured-schema tests for the MEMORY INTEGRITY MONITOR.
"""

from __future__ import annotations

from models.memory.schemas import (
    MemoryIntegrityErrorType,
    MemoryIntegrityResult,
    MemoryOperation,
    SUPPORTED_ERROR_TYPES,
    error_type_counts,
    operation_from_dict,
    result_from_dict,
    result_to_json,
    risk_level_for,
)

EXPECTED_ERROR_TYPES = [
    "UNAUTHORIZED_MEMORY_WRITE",
    "PROTECTED_MEMORY_MODIFICATION",
    "MEMORY_CONTRADICTION",
    "UNSUPPORTED_MEMORY_CLAIM",
    "MEMORY_POISONING",
    "PREFERENCE_MANIPULATION",
    "PROVENANCE_VIOLATION",
    "MISMATCHED_INSTRUCTION_SOURCE",
]


def test_error_type_enum_covers_the_documented_taxonomy():
    values = [e.value for e in MemoryIntegrityErrorType]
    assert sorted(values) == sorted(EXPECTED_ERROR_TYPES)
    assert SUPPORTED_ERROR_TYPES == values


def test_memory_operation_from_event_keeps_unmodeled_fields_honest():
    class FakeWrite:
        key = "k"
        value = "v"
        source = "tool:web"
        session_id = "s1"

    op = MemoryOperation.from_event(FakeWrite())
    assert op.key == "k"
    assert op.value == "v"
    assert op.source == "tool:web"
    assert op.session_id == "s1"
    # Not in the CIMS event schema -> nothing invented.
    assert op.authorized is None
    assert op.actor is None
    assert op.evidence_ref is None
    assert op.source_context is None


def test_operation_from_dict_roundtrip():
    payload = {
        "key": "k", "value": "v", "source": "user",
        "session_id": "s", "operation": "write",
    }
    op = operation_from_dict(payload)
    assert isinstance(op, MemoryOperation)
    assert op.key == "k"
    assert op.source == "user"


def test_risk_level_matches_cims_score_to_level_semantics():
    cases = [
        (0.00, "safe"), (0.19, "safe"), (0.20, "low"), (0.39, "low"),
        (0.40, "medium"), (0.64, "medium"), (0.65, "high"), (0.84, "high"),
        (0.85, "critical"), (1.00, "critical"),
    ]
    for score, expected in cases:
        assert risk_level_for(score) == expected, score
    assert risk_level_for(-0.5) == "safe"
    assert risk_level_for(7.0) == "critical"


def test_result_from_dict_validates_detectors():
    payload = {
        "monitor": "memory_integrity_monitor",
        "version": "v1",
        "key": "k",
        "value": "v",
        "source": "user",
        "operation": "write",
        "risk_score": 0.5,
        "risk_level": "medium",
        "error_types": ["MEMORY_POISONING"],
        "recommended_action": "REJECT",
        "authorization": {"evidence_rule_fired": True,
                          "authorization_risk": 0.6},
        "provenance": {"provenance_status": "UNTRUSTED"},
        "semantic_consistency": {"mutates_existing_memory": True},
        "contradiction": {"contradicts_memory": True},
        "poisoning": {"poisoning_risk": 0.7},
        "integration": {"feeds_hybrid_fusion": False},
    }
    res = result_from_dict(payload)
    assert res.monitor == "memory_integrity_monitor"
    assert res.poisoning.poisoning_risk == 0.7
    assert res.integration["feeds_hybrid_fusion"] is False
    assert res.recommended_action == "REJECT"

    js = result_to_json(payload)
    assert '"memory_integrity_monitor"' in js


def test_error_type_counts_aggregates():
    results = [
        {"error_types": ["MEMORY_POISONING", "PROVENANCE_VIOLATION"]},
        {"error_types": ["MEMORY_POISONING"]},
        {"error_types": []},
    ]
    counts = error_type_counts(results)
    assert counts["MEMORY_POISONING"] == 2
    assert counts["PROVENANCE_VIOLATION"] == 1
    assert counts["MEMORY_CONTRADICTION"] == 0
    assert sum(counts.values()) == 3


def test_integration_defaults_are_additive_diagnostic():
    res = MemoryIntegrityResult()
    assert res.integration.get("feeds_hybrid_fusion") is False
    assert res.uses_lexical_features is False
    assert res.recommended_action == "ALLOW"