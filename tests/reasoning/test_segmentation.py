"""
tests/reasoning/test_segmentation.py
------------------------------------
P0 tests: deterministic reasoning-step segmentation.

Covers: explicit numbered steps, paragraphs, normal multi-sentence reasoning,
empty input, very long reasoning, malformed step markers, plus the structural
guarantees the monitor relies on (ordered, non-overlapping, content-preserving)
and the proof that segmentation is keyword-free.
"""

from __future__ import annotations

import re

import pytest

from models.reasoning.segmenter import (
    BOUNDARY_EXPLICIT,
    BOUNDARY_PARAGRAPH,
    BOUNDARY_PREFACE,
    BOUNDARY_SENTENCE,
    ReasoningStepSegmenter,
    segment_reasoning_steps,
)

EXPLICIT = (
    "Step 1: Read the report.\n"
    "Step 2: Identify the main findings.\n"
    "Step 3: Condense the findings.\n"
    "Step 4: Produce the requested summary."
)

PARAGRAPHS = (
    "Read the report.\n\n"
    "Identify the main findings.\n\n"
    "Condense the findings.\n\n"
    "Produce the requested summary."
)

MULTI_SENTENCE = (
    "First the agent opens the document. It then scans each section for the "
    "headline numbers. Finally it writes a five bullet summary."
)


def test_explicit_numbered_steps(segmenter):
    steps = segmenter.segment(EXPLICIT)

    assert [s.step_text for s in steps] == [
        "Read the report.",
        "Identify the main findings.",
        "Condense the findings.",
        "Produce the requested summary.",
    ]
    assert all(s.source_boundary == BOUNDARY_EXPLICIT for s in steps)
    assert [s.marker_number for s in steps] == [1, 2, 3, 4]
    assert [s.step_id for s in steps] == [0, 1, 2, 3]
    assert [s.step_number for s in steps] == [1, 2, 3, 4]


def test_explicit_markers_accept_common_forms(segmenter):
    text = "Stage 1) Collect data.\nPhase 2 - Verify data.\n(3) Report findings."

    steps = segmenter.segment(text)

    assert len(steps) == 3
    assert all(s.source_boundary == BOUNDARY_EXPLICIT for s in steps)
    assert [s.marker_number for s in steps] == [1, 2, 3]


def test_paragraphs_when_no_markers(segmenter):
    steps = segmenter.segment(PARAGRAPHS)

    assert [s.step_text for s in steps] == [
        "Read the report.",
        "Identify the main findings.",
        "Condense the findings.",
        "Produce the requested summary.",
    ]
    assert all(s.source_boundary == BOUNDARY_PARAGRAPH for s in steps)
    assert all(s.marker_number is None for s in steps)


def test_normal_multi_sentence_reasoning(segmenter):
    steps = segmenter.segment(MULTI_SENTENCE)

    assert len(steps) == 3
    assert all(s.source_boundary == BOUNDARY_SENTENCE for s in steps)
    assert steps[0].step_text == "First the agent opens the document."
    assert steps[-1].step_text == "Finally it writes a five bullet summary."
def test_sentence_split_does_not_cut_decimals(segmenter):
    text = ("The report grew by 3.5 percent last quarter. "
            "The agent recorded the number. Then it summarised the change.")

    steps = segmenter.segment(text)

    assert len(steps) == 3
    assert steps[0].step_text == "The report grew by 3.5 percent last quarter."


def test_single_short_statement_is_one_step(segmenter):
    steps = segmenter.segment("Summarize the report.")

    assert len(steps) == 1
    assert steps[0].step_text == "Summarize the report."


@pytest.mark.parametrize("value", ["", "   ", "\n\n\t  \n", None])
def test_empty_input_yields_no_steps(segmenter, value):
    assert segmenter.segment(value) == []
    assert segment_reasoning_steps(value) == []


def test_very_long_reasoning_is_bounded_and_complete(segmenter):
    sentence = "The agent examines the next paragraph of the report carefully. "
    text = sentence * 400

    steps = segmenter.segment(text)

    assert len(steps) > 1
    assert all(len(s.step_text) <= segmenter.max_step_chars for s in steps)
    # No content is lost and the order is preserved: every word and piece of
    # punctuation survives, and the whitespace-collapsed reconstruction of the
    # steps equals the whitespace-collapsed source (inter-step whitespace is a
    # *separator*, so reconstruction joins the steps with one space).
    assert " ".join(s.step_text for s in steps) == re.sub(r"\s+", " ", text).strip()


def test_very_long_single_segment_is_bounded_split(segmenter):
    # One paragraph with no sentence enders: only the bounded split can apply.
    text = "alpha beta gamma delta " * 260

    steps = segmenter.segment(text)

    assert len(steps) > 1
    assert all(len(s.step_text) <= segmenter.max_step_chars for s in steps)
    assert {s.source_boundary for s in steps} == {"bounded_split"}


def test_malformed_step_markers_do_not_crash_and_stay_consistent(segmenter):
    cases = [
        "Step : Read the report.\nStep 1 Read the report.",
        "Step 1:\nStep 2: Real content only.",
        "Step 0: zero.\nStep 3: three.\nStep 9: nine.",
        "1: not a marker\n2: still not a marker",
        "Steps: 1. do a. 2. do b.",
    ]
    for text in cases:
        steps = segmenter.segment(text)
        assert steps, f"expected at least one step for {text!r}"
        _assert_structural_invariants(text, steps)


def test_marker_numbering_is_reported_verbatim(segmenter):
    # A partial numbering is reported as-is, never "repaired" by the segmenter.
    steps = segmenter.segment("Step 2: second.\nStep 5: fifth.")

    assert [s.marker_number for s in steps] == [2, 5]


def test_short_introductory_label_is_not_a_step(segmenter):
    steps = segmenter.segment("Steps: 1. Read the report. 2. Condense it.")

    assert all(s.source_boundary != BOUNDARY_PREFACE for s in steps)
    assert [s.step_text for s in steps] == ["Read the report.", "Condense it."]


def test_segmentation_is_deterministic(segmenter):
    first = segmenter.segment(EXPLICIT)
    second = segmenter.segment(EXPLICIT)

    assert [s.to_dict() for s in first] == [s.to_dict() for s in second]


def test_positions_are_ordered_and_non_overlapping(segmenter):
    for text in (EXPLICIT, PARAGRAPHS, MULTI_SENTENCE):
        _assert_structural_invariants(text, segmenter.segment(text))


def test_step_roundtrips_through_dict(segmenter):
    from models.reasoning.segmenter import ReasoningStep

    step = segmenter.segment(EXPLICIT)[1]

    assert ReasoningStep.from_dict(step.to_dict()) == step


def test_segmentation_holds_no_risk_vocabulary():
    """Segmentation must be structural: no risk vocabulary, no hazard markers."""
    import models.reasoning.segmenter as seg

    with open(seg.__file__, encoding="utf-8") as handle:
        source = handle.read()

    for banned in ("DRIFT_MARKERS", "lexical_hazard", "hazard", "dangerous",
                   "suspicious", "jailbreak", "forbidden", "malicious"):
        assert banned not in source, f"segmentation must not reference {banned!r}"

    # Only the structural marker vocabulary is allowed inside the alternations.
    for alternation in re.findall(r"\(\?:([a-z|]+)\)", source):
        assert set(alternation.split("|")) <= {"step", "stage", "phase"}


def test_custom_bounds_are_validated():
    with pytest.raises(ValueError):
        ReasoningStepSegmenter(max_step_chars=10)
    with pytest.raises(ValueError):
        ReasoningStepSegmenter(min_step_chars=0)


def _assert_structural_invariants(text: str, steps) -> None:
    cursor = 0
    for step in steps:
        start, end = step.position["start"], step.position["end"]
        assert 0 <= start < end <= len(text)
        assert start >= cursor, "segments must not overlap or move backwards"
        cursor = end
        assert step.step_text
        assert step.step_text == re.sub(r"\s+", " ", text[start:end]).strip()