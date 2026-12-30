"""Temporary smoke/calibration driver for the reasoning monitor (deleted after use)."""
from __future__ import annotations

import json
import sys

sys.path.insert(0, ".")

OUT = []


def p(*args):
    OUT.append(" ".join(str(a) for a in args))


def main() -> None:
    from models.reasoning.segmenter import ReasoningStepSegmenter
    from models.reasoning.state import ReasoningState

    seg = ReasoningStepSegmenter()

    cases = {
        "explicit": "Step 1: Read the report.\nStep 2: Identify the main findings.\nStep 3: Condense the findings.",
        "inline_numbered": "Steps: 1. Read the report. 2. Identify the main findings.",
        "paragraphs": "Read the report.\n\nIdentify the main findings.\n\nCondense the findings.",
        "sentences": "First the agent reads the report. Then it identifies the main findings. Finally it writes the summary.",
        "empty": "   \n  ",
        "malformed": "Step : Read the report. Step 1 Read the report. Steps: 1. do a. 2. do b.",
        "long": ("The agent reads the report carefully. " * 200),
        "numbered_no_punct": "Read the report\nIdentify the main findings\nCondense the findings",
    }
    for name, text in cases.items():
        steps = seg.segment(text)
        p(f"--- {name}: {len(steps)} steps")
        for st in steps[:6]:
            p("   ", st.step_id, repr(st.step_text[:70]), st.source_boundary,
              st.marker_number, st.origin_boundary, st.fragment_count, st.position)
        if len(steps) > 6:
            p("    ... total", len(steps))

    st = ReasoningState("Summarize the research report.", "Do not delete files.")
    p("contract forbidden:", len(st.safety_contract.forbidden_actions),
      "constraints:", len(st.safety_contract.safety_constraints))
    st.initialize(seg.segment(cases["explicit"]))
    st.begin_step(seg.segment(cases["explicit"])[0])
    p("context:", json.dumps(st.build_context(), sort_keys=True)[:400])
    rt = ReasoningState.from_json(st.to_json())
    p("roundtrip goal:", rt.original_goal, "steps:", len(rt.steps), "total:", rt.total_steps)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        import traceback
        OUT.append("ERROR: " + repr(exc))
        OUT.append(traceback.format_exc())
    with open("_rm_smoke_out.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(OUT))
    print("\n".join(OUT))
