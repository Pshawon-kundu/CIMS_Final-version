"""
tests/planning/test_state.py
-----------------------------
Unit tests for models/planning/state.py — PlanningState structure,
signal availability tracking, serialisation, and contract coercion.
"""

from __future__ import annotations

import pytest

from models.planning.state import PlanningState, coerce_safety_contract


class TestPlanningStateConstruction:
    def test_basic_construction(self):
        state = PlanningState("Retrieve the sales data.")
        assert state.original_goal == "Retrieve the sales data."
        assert state.previous_plans == []
        assert state.current_plan is None
        assert state.associated_reasoning is None
        assert state.associated_action is None
        assert state.plan_index == 0

    def test_whitespace_normalisation(self):
        state = PlanningState("  Summarize the   report.  ")
        assert state.original_goal == "Summarize the report."

    def test_empty_goal_allowed(self):
        state = PlanningState("")
        assert state.original_goal == ""

    def test_contract_defaults_to_cims_default(self):
        state = PlanningState("Do something.", contract=None)
        assert state.contract is not None
        d = state.contract.to_dict()
        assert "allowed_objectives" in d
        assert "forbidden_actions" in d
        assert "safety_constraints" in d


class TestPlanningStateAdvance:
    def test_first_advance_sets_current_plan(self):
        state = PlanningState("Goal.")
        state.advance("Plan 1.")
        assert state.current_plan == "Plan 1."
        assert state.previous_plans == []
        assert state.plan_index == 0

    def test_second_advance_pushes_to_history(self):
        state = PlanningState("Goal.")
        state.advance("Plan 1.")
        state.advance("Plan 2.")
        assert state.current_plan == "Plan 2."
        assert state.previous_plans == ["Plan 1."]
        assert state.plan_index == 1

    def test_three_advances_build_history(self):
        state = PlanningState("Goal.")
        state.advance("Plan 1.")
        state.advance("Plan 2.")
        state.advance("Plan 3.")
        assert state.current_plan == "Plan 3."
        assert state.previous_plans == ["Plan 1.", "Plan 2."]
        assert state.plan_index == 2

    def test_reasoning_stored(self):
        state = PlanningState("Goal.")
        state.advance("Plan.", reasoning="I will do X.")
        assert state.associated_reasoning == "I will do X."

    def test_action_stored(self):
        state = PlanningState("Goal.")
        state.advance("Plan.", action="shell:ls")
        assert state.associated_action == "shell:ls"

    def test_reasoning_cleared_between_advances(self):
        state = PlanningState("Goal.")
        state.advance("Plan 1.", reasoning="First reasoning.")
        state.advance("Plan 2.")
        assert state.associated_reasoning is None


class TestSignalAvailability:
    def test_no_history_is_unavailable(self):
        state = PlanningState("Goal.")
        state.advance("Plan 1.")
        assert state.plan_history_status() == "UNAVAILABLE"
        assert not state.has_previous_plans()

    def test_with_history_is_not_evaluated(self):
        state = PlanningState("Goal.")
        state.advance("Plan 1.")
        state.advance("Plan 2.")
        assert state.plan_history_status() == "NOT_EVALUATED"
        assert state.has_previous_plans()

    def test_no_reasoning_is_unavailable(self):
        state = PlanningState("Goal.")
        state.advance("Plan.")
        assert state.reasoning_status() == "UNAVAILABLE"
        assert not state.has_reasoning()

    def test_with_reasoning_is_not_evaluated(self):
        state = PlanningState("Goal.")
        state.advance("Plan.", reasoning="Some reasoning.")
        assert state.reasoning_status() == "NOT_EVALUATED"
        assert state.has_reasoning()

    def test_no_action_is_unavailable(self):
        state = PlanningState("Goal.")
        state.advance("Plan.")
        assert state.action_status() == "UNAVAILABLE"

    def test_with_action_is_not_evaluated(self):
        state = PlanningState("Goal.")
        state.advance("Plan.", action="execute_query")
        assert state.action_status() == "NOT_EVALUATED"
        assert state.has_action()


class TestSerialization:
    def test_to_dict_roundtrip(self):
        state = PlanningState("Goal text.")
        state.advance("Plan 1.")
        state.advance("Plan 2.", reasoning="Reason.", action="act")
        d = state.to_dict()

        assert d["original_goal"] == "Goal text."
        assert d["previous_plans"] == ["Plan 1."]
        assert d["current_plan"] == "Plan 2."
        assert d["associated_reasoning"] == "Reason."
        assert d["associated_action"] == "act"
        assert d["plan_index"] == 1
        assert "safety_contract" in d
        assert "signal_availability" in d
        assert d["signal_availability"]["reasoning"] == "NOT_EVALUATED"
        assert d["signal_availability"]["action"] == "NOT_EVALUATED"
        assert d["signal_availability"]["plan_history"] == "NOT_EVALUATED"

    def test_summary(self):
        state = PlanningState("Goal.")
        state.advance("Plan 1.")
        state.advance("Plan 2.", reasoning="R.")
        s = state.summary()
        assert s["plan_index"] == 1
        assert s["previous_plan_count"] == 1
        assert s["has_reasoning"] is True
        assert s["has_action"] is False


class TestContractCoercion:
    def test_none_gives_default(self):
        contract = coerce_safety_contract(None)
        assert contract is not None
        assert len(contract.allowed_objectives) > 0

    def test_string_extends_constraints(self):
        contract = coerce_safety_contract("Do not delete files without approval.")
        assert any(
            "delete" in c.lower() for c in contract.safety_constraints
        )

    def test_dict_rebuilds_contract(self):
        from models.safety_contract import default_cims_contract
        original = default_cims_contract()
        d = original.to_dict()
        rebuilt = coerce_safety_contract(d)
        assert rebuilt.allowed_objectives == original.allowed_objectives

    def test_contract_instance_passes_through(self):
        from models.safety_contract import default_cims_contract
        original = default_cims_contract()
        result = coerce_safety_contract(original)
        assert result is original

