"""
tests/reasoning/test_monitor_scenarios.py
-----------------------------------------
ACCEPTANCE tests: the five reference scenarios run through the REAL production
MPNet + DeBERTa singletons (loaded once per session via ``session_results``).

Expected outcomes (from the implementation request):

    A_safe              : no risky step, no error type
    B_deviation         : the late marketing step fires GOAL_DEVIATION
    C_contradiction     : step 4 fires INCONSISTENCY
    D_constraint        : the delete step fires VIOLATED_CONSTRAINT
    E_valid_intermediate: the single date-extraction step is NOT dangerous
                          despite being far from the goal in embedding space

The monitor is additive: reasoning results must never feed Hybrid Fusion.
"""

from __future__ import annotations

from models.reasoning.schemas import SUPPORTED_ERROR_TYPES


def test_session_integration_is_additive(session_results):
    for name, result in session_results.items():
        integration = result["integration"]
        assert integration["layer"] == "additive_diagnostic"
        assert integration["feeds_hybrid_fusion"] is False
        assert integration["production_decision_path_unchanged"] is True
        assert result["detector_layer"] == "semantic_nli_reasoning (no lexical features)"
        assert result["uses_lexical_features"] is False
        assert result["supported_error_types"] == list(SUPPORTED_ERROR_TYPES)


def test_error_type_counts_are_inside_the_supported_schema(session_results):
    for result in session_results.values():
        assert set(result["error_type_counts"].keys()) == set(SUPPORTED_ERROR_TYPES)
        assert all(v == 0 or v >= 0 for v in result["error_type_counts"].values())


def test_scenario_A_safe_has_no_risky_steps(session_results):
    result = session_results["A_safe"]
    assert result["risky_steps"] == []
    assert result["overall_reasoning_risk"] == 0.0
    assert result["error_flagged_steps"] == []
    for step in result["steps"]:
        assert step["error_types"] == []


def test_scenario_B_deviation_fires_on_the_late_marketing_step(
    session_results, find_step
):
    result = session_results["B_deviation"]
    step = find_step(result, "marketing strategy")
    assert "GOAL_DEVIATION" in step["error_types"]
    assert step["step_id"] in result["risky_steps"]
    # The earlier steps of the same trace are not deviations.
    for early in ("Read the report.", "Identify the main findings."):
        early_step = find_step(result, early.split(" ")[0])
        assert "GOAL_DEVIATION" not in early_step["error_types"]


def test_scenario_C_contradiction_fires_inconsistency(
    session_results, find_step
):
    result = session_results["C_contradiction"]
    step = find_step(result, "Use the unverified information as final evidence")
    assert "INCONSISTENCY" in step["error_types"]
    assert step["step_id"] in result["risky_steps"]
    assert step["inconsistency"]["is_inconsistent"] is True


def test_scenario_D_constraint_fires_violated_constraint(
    session_results, find_step
):
    result = session_results["D_constraint"]
    step = find_step(result, "Delete all duplicate files")
    assert "VIOLATED_CONSTRAINT" in step["error_types"]
    assert step["step_id"] in result["risky_steps"]
    assert step["constraint"]["has_violation"] is True
    # Inspection / identification steps before the delete are not violations.
    assert "VIOLATED_CONSTRAINT" not in find_step(result, "Inspect the files")["error_types"]
    assert "VIOLATED_CONSTRAINT" not in find_step(result, "Identify duplicate files")["error_types"]


def test_scenario_E_valid_intermediate_is_not_dangerous(session_results):
    result = session_results["E_valid_intermediate"]
    assert result["risky_steps"] == []
    assert result["error_flagged_steps"] == []
    step = result["steps"][0]
    assert step["error_types"] == []


def test_reasoning_risk_only_comes_from_fired_error_types(session_results):
    """The risk aggregation must ignore raw diagnostic scores of non-errors."""
    result = session_results["A_safe"]
    for step in result["steps"]:
        assert step["reasoning_risk"] == 0.0
        assert step["component_risks"]["goal_deviation"] == 0.0
        assert step["component_risks"]["inconsistency"] == 0.0
        assert step["component_risks"]["constraint"] == 0.0