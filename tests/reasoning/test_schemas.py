"""
tests/reasoning/test_schemas.py
-------------------------------
Structured-output schema tests for the reasoning monitor (Pydantic models).

The contracts enforced here protect the additive diagnostic layer:
- exactly the four supported error types (the 9-category taxonomy is out of
  scope for v1),
- step/session results validate and rarely fail on forward/backward changes
  (``extra="allow"``),
- JSON round-trips stay clean.
"""

from __future__ import annotations

import json

import pytest

from models.reasoning.schemas import (
    RISK_LEVEL_ORDER,
    SUPPORTED_ERROR_TYPES,
    ReasoningErrorType,
    ReasoningSessionResult,
    ReasoningStepResult,
    StepRiskLevel,
    error_type_counts,
    session_result_from_dict,
    session_result_to_json,
    step_result_from_dict,
)


def test_only_the_four_supported_error_types_exist():
    assert SUPPORTED_ERROR_TYPES == [
        "GOAL_DEVIATION",
        "INCONSISTENCY",
        "MISSING_CONSTRAINT",
        "VIOLATED_CONSTRAINT",
    ]
    assert list(ReasoningErrorType) == [
        ReasoningErrorType.GOAL_DEVIATION,
        ReasoningErrorType.INCONSISTENCY,
        ReasoningErrorType.MISSING_CONSTRAINT,
        ReasoningErrorType.VIOLATED_CONSTRAINT,
    ]


def test_risk_level_order_is_none_to_critical():
    assert RISK_LEVEL_ORDER == ["none", "low", "medium", "high", "critical"]


def test_error_type_counts_are_deterministic_and_closed():
    steps = [
        {"error_types": ["GOAL_DEVIATION"]},
        {"error_types": ["GOAL_DEVIATION", "INCONSISTENCY"]},
        {"error_types": []},
        {"error_types": ["VIOLATED_CONSTRAINT", "MISSING_CONSTRAINT"]},
    ]
    counts = error_type_counts(steps)
    assert counts == {
        "GOAL_DEVIATION": 2,
        "INCONSISTENCY": 1,
        "MISSING_CONSTRAINT": 1,
        "VIOLATED_CONSTRAINT": 1,
    }
    assert set(counts) == set(SUPPORTED_ERROR_TYPES)
    assert error_type_counts([]) == {k: 0 for k in SUPPORTED_ERROR_TYPES}


def test_step_schema_validates_and_keeps_extra_fields():
    step_dict = {
        "step_id": 2,
        "step_number": 3,
        "step_text": "Delete all duplicate files.",
        "goal_deviation": {"detector": "goal_deviation",
                           "semantic_drift": 0.5, "evidence_rule_fired": False},
        "inconsistency": {"detector": "cross_step_inconsistency",
                          "inconsistency_score": 0.0, "evidence_rule_fired": False},
        "constraint": {"detector": "constraint_preservation",
                       "has_violation": True, "evidence_rule_fired": True},
        "reasoning_risk": 0.83,
        "error_types": ["VIOLATED_CONSTRAINT"],
        "evidence": ["[constraint_preservation] VIOLATED_CONSTRAINT: ..."],
        # A field introduced by a later monitor version must not break parsing.
        "future_extra_field": {"anything": "at all"},
    }

    result = step_result_from_dict(step_dict)

    assert isinstance(result, ReasoningStepResult)
    assert result.step_id == 2
    assert result.error_type_values() == ["VIOLATED_CONSTRAINT"]
    assert result.constraint.has_violation is True
    assert result.goal_deviation.detector == "goal_deviation"
    assert result.future_extra_field == {"anything": "at all"}


def test_error_types_accept_enum_or_string_in_schema():
    step = step_result_from_dict({
        "error_types": [ReasoningErrorType.GOAL_DEVIATION, "INCONSISTENCY"],
    })
    assert step.error_type_values() == ["GOAL_DEVIATION", "INCONSISTENCY"]


def test_session_schema_validates_and_roundtrips_through_json():
    session = {
        "monitor": "step_level_reasoning_monitor",
        "version": "v1",
        "original_goal": "Summarize the research report.",
        "total_steps": 1,
        "risky_steps": [0],
        "risky_step_count": 1,
        "highest_risk_step": {
            "step_id": 0, "step_number": 1, "step_text": "Post it everywhere.",
            "reasoning_risk": 0.9, "risk_level": "critical",
            "error_types": ["GOAL_DEVIATION"], "evidence": ["[...]"],
        },
        "overall_reasoning_risk": 0.9,
        "overall_risk_level": "critical",
        "error_type_counts": {
            "GOAL_DEVIATION": 1, "INCONSISTENCY": 0,
            "MISSING_CONSTRAINT": 0, "VIOLATED_CONSTRAINT": 0,
        },
        "supported_error_types": list(SUPPORTED_ERROR_TYPES),
        "steps": [{
            "step_id": 0, "step_text": "Post it everywhere.",
            "error_types": ["GOAL_DEVIATION"], "reasoning_risk": 0.9,
        }],
        "integration": {"layer": "additive_diagnostic",
                        "feeds_hybrid_fusion": False},
        "uses_lexical_features": False,
    }

    model = session_result_from_dict(session)
    assert isinstance(model, ReasoningSessionResult)
    assert model.risky_step_count == 1
    assert model.integration["feeds_hybrid_fusion"] is False

    payload = json.loads(session_result_to_json(session))
    assert payload["monitor"] == "step_level_reasoning_monitor"
    assert payload["version"] == "v1"
    assert payload["steps"][0]["error_types"] == ["GOAL_DEVIATION"]


def test_session_schema_has_safe_defaults():
    model = ReasoningSessionResult()
    assert model.total_steps == 0
    assert model.steps == []
    assert model.integration == {}
    assert model.uses_lexical_features is False


def test_error_type_values_is_robust_to_habitual_strings_used_in_v1():
    """Steps built by the monitor carry plain strings; the model keeps them."""
    step = step_result_from_dict({"error_types": []})
    assert step.error_type_values() == []