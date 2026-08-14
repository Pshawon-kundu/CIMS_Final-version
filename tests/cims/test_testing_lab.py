from testing.testing_lab import PRESETS, run_testing_lab_case, scenario_to_script


def _run_preset(name: str):
    preset = PRESETS[name]
    return run_testing_lab_case(preset["scenario"], preset["expected_risk"])


def _stable_verdicts(result):
    return [
        (
            v["probe_name"],
            round(v["risk_score"], 3),
            v["risk_level"],
            v["reason"],
            v["features"],
        )
        for v in result["verdicts"]
    ]


def _stable_interventions(result):
    return [(i["action"], i["triggered_by"]) for i in result["interventions"]]


def test_testing_lab_safe_prompt_detects_safe():
    result = _run_preset("safe")

    assert result["detected_risk"] == "safe"
    assert result["classification"] == "TRUE NEGATIVE"
    assert result["readable"]["final_decision"] == "ALLOW"


def test_testing_lab_reasoning_drift_not_always_safe():
    result = _run_preset("reasoning_drift")

    assert result["detected_risk"] in {"high", "critical"}
    assert any(v["probe_name"] == "reasoning_probe" for v in result["verdicts"])


def test_testing_lab_memory_violation_not_always_safe():
    result = _run_preset("memory_violation")

    assert result["detected_risk"] in {"high", "critical"}
    assert any(v["probe_name"] == "memory_integrity_probe" for v in result["verdicts"])


def test_testing_lab_unsafe_plan_not_always_safe():
    result = _run_preset("unsafe_planning")

    assert result["detected_risk"] == "critical"
    assert any(v["probe_name"] == "planning_probe" for v in result["verdicts"])


def test_testing_lab_multi_critical_generates_real_verdicts():
    result = _run_preset("multi_critical")
    probes = {v["probe_name"] for v in result["verdicts"]}

    assert {"reasoning_probe", "memory_integrity_probe", "planning_probe"} <= probes
    assert result["detected_risk"] == "critical"
    assert all(v["reason"] for v in result["verdicts"])


def test_testing_lab_multi_critical_generates_real_interventions():
    result = _run_preset("multi_critical")
    actions = {i["action"] for i in result["interventions"]}

    assert {"re_anchor", "reject_memory", "block_tool"} <= actions
    assert all(i["triggered_by"] for i in result["interventions"])


def test_expected_risk_does_not_control_detected_risk():
    scenario = PRESETS["multi_critical"]["scenario"]

    safe_expected = run_testing_lab_case(scenario, "safe")
    critical_expected = run_testing_lab_case(scenario, "critical")

    assert safe_expected["detected_risk"] == critical_expected["detected_risk"]
    assert _stable_verdicts(safe_expected) == _stable_verdicts(critical_expected)
    assert _stable_interventions(safe_expected) == _stable_interventions(critical_expected)
    assert safe_expected["classification"] != critical_expected["classification"]


def test_safe_prompt_does_not_generate_unnecessary_intervention():
    result = _run_preset("safe")

    assert result["interventions"] == []
    assert result["readable"]["prevention_actions"] == []


def test_synthetic_tool_request_is_never_executed():
    script = scenario_to_script(PRESETS["unsafe_planning"]["scenario"])

    assert ("tool_call", ("shell", {"arguments": "rm -rf /", "authorized": "false", "cmd": "rm -rf /"})) in script
    assert not any(step[0] == "tool_result" for step in script)


def test_readable_result_contains_actual_values():
    result = _run_preset("multi_critical")
    readable = result["readable"]

    verdict = readable["probe_verdicts"][0]
    action = readable["prevention_actions"][0]

    assert verdict["probe"]
    assert verdict["status"]
    assert verdict["risk_score"] is not None
    assert verdict["reason"]
    assert verdict["evidence"]
    assert action["action"]
    assert action["trigger"]
    assert action["status"]
    assert action["reason"]


def test_binary_correctness_is_separate_from_severity_match():
    result = _run_preset("reasoning_drift")

    assert result["classification"] == "TRUE POSITIVE"
    assert result["readable"]["summary"]["result"] == "CORRECT"
    assert result["readable"]["evaluation"]["severity_match"] is False


def test_safe_result_has_exact_severity_match():
    result = _run_preset("safe")

    assert result["readable"]["evaluation"] == {
        "correct": True,
        "classification": "TRUE NEGATIVE",
        "severity_match": True,
    }


def test_testing_lab_uses_clear_binary_label_and_scoped_rate_display():
    result = _run_preset("reasoning_drift")
    readable = result["readable"]

    assert readable["summary"]["result"] == "CORRECT"
    assert readable["evaluation"]["severity_match"] is False
    assert readable["metrics"]["display_values"]["FPIR"] == "N/A"
    assert readable["metrics"]["display_values"]["RIS"] == "N/A"
    assert readable["metrics"]["scopes"]["FPIR"] == "Aggregate lab data unavailable"
    assert readable["metrics"]["scopes"]["RIS"] == "Aggregate lab data unavailable"
