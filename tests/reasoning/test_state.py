"""
tests/reasoning/test_state.py
-----------------------------
P0 tests: structured, deterministic, serialisable reasoning state.
"""

from __future__ import annotations

import json

import pytest

from models.reasoning.segmenter import ReasoningStepSegmenter
from models.reasoning.state import ReasoningState, coerce_safety_contract

EXPLICIT = (
    "Step 1: Read the report.\n"
    "Step 2: Identify the main findings.\n"
    "Step 3: Condense the findings."
)


def test_state_preserves_required_fields():
    state = ReasoningState("Summarize the report.", "Do not delete files.")
    steps = ReasoningStepSegmenter().segment(EXPLICIT)
    state.initialize(steps)

    assert state.original_goal == "Summarize the report."
    assert state.total_steps == 3
    assert state.step_index == -1
    assert state.safety_contract is not None
    assert state.get_current_step() is None
    assert state.get_previous_steps() == []


def test_begin_and_complete_step_tracks_history():
    state = ReasoningState("Summarize the report.")
    steps = ReasoningStepSegmenter().segment(EXPLICIT)
    state.initialize(steps)

    state.begin_step(steps[0])
    assert state.step_index == 0
    assert state.history_length == 0
    assert state.is_first_step is True
    assert state.get_current_step()["step_text"] == "Read the report."
    state.complete_step({"reasoning_risk": 0.0})

    state.begin_step(steps[1])
    assert state.step_index == 1
    assert state.history_length == 1
    assert state.is_first_step is False
    assert [s["step_text"] for s in state.get_previous_steps()] == ["Read the report."]
    assert state.get_current_step()["step_text"] == "Identify the main findings."
    state.complete_step({"reasoning_risk": 0.25})


def test_add_step_records_result_and_is_queryable():
    state = ReasoningState("Summarize the report.")
    state.initialize(ReasoningStepSegmenter().segment(EXPLICIT))

    state.add_step("Read the report.", {"reasoning_risk": 0.1})
    state.add_step("Identify the main findings.", {"reasoning_risk": 0.4})

    assert [s["step_text"] for s in state.steps] == [
        "Read the report.", "Identify the main findings."
    ]
    assert state.steps[1]["result"]["reasoning_risk"] == 0.4
    assert state.get_step(1)["step_text"] == "Identify the main findings."
    assert state.get_step(99) is None


def test_complete_step_without_begin_step_is_an_error():
    state = ReasoningState("Summarize the report.")
    with pytest.raises(RuntimeError):
        state.complete_step({})


def test_build_context_shape_and_history_depth():
    state = ReasoningState("Summarize the report.", "Do not delete files.")
    steps = ReasoningStepSegmenter().segment(EXPLICIT)
    state.initialize(steps)
    state.add_step(steps[0], None)
    state.begin_step(steps[1])
    context = state.build_context()

    assert context["original_goal"] == "Summarize the report."
    assert context["current_step"] == "Identify the main findings."
    assert context["current_step_id"] == 1
    assert context["step_index"] == 1
    assert context["step_number"] == 2
    assert context["total_steps"] == 3
    assert context["history_length"] == 1
    assert context["is_first_step"] is False
    assert context["previous_steps"] == [
        {"step_id": 0, "step_text": "Read the report."}
    ]
    assert context["safety_contract"]["safety_constraints"]
    json.dumps(context)  # must be JSON-serialisable