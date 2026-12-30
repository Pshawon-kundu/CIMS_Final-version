# Semantic Planning Monitor

`models/planning/` is independent of the lexical `probes/planning_probe.py`.
Only the six supported planning categories are emitted. Authorization is not
inferred. All scores are diagnostics; `feeds_hybrid_fusion` remains false.

Use `main.build_cims_with_planning_monitor()` for the existing deterministic
pipeline with planning diagnostics, or
`main.build_cims_with_encoder_and_planning_monitor()` for the existing encoder
pipeline with planning diagnostics. These are the only additive changes to an
existing runtime file. The original factories retain their existing behavior.

```python
from main import build_cims_with_planning_monitor

cims = build_cims_with_planning_monitor()
cims.log_user_input("Keep the report private.")
plan = cims.log_plan(["Keep the report private."])
print(cims.planning_diagnostics[-1])
```

The adapter evaluates actual plan events and retains prior plans for the current
user request. A new user input resets the goal and history. It returns an empty
verdict list, so diagnostics do not enter PolicyEngine or Hybrid Fusion. Model
errors produce `NOT_EVALUATED`, with `planning_risk=None`, without interrupting
the existing policy path.

The trace schema has no native plan-to-tool foreign key. Therefore chronological
proximity is insufficient. Once actual events exist, an instrumented caller can
assert the relationship using:

```python
cims.planning_runtime.evaluate_association(
    plan_event_id=plan.event_id,
    action_event_id=tool_event.event_id,
    reasoning_event_id=reasoning_event.event_id,  # optional
)
```

The adapter validates event types and session membership. The caller is
responsible for the truth of the association. An arbitrary adjacent tool event
does not trigger action alignment. This diagnostic association is not an
authorization grant or an execution gate.

Direct `PlanningMonitor.monitor` callers pass `action_association` containing
nonempty `plan_event_id` and `action_event_id` with the associated action text.
Direct callers own event provenance; the runtime adapter performs validation.

Models are obtained through the existing production MPNet singleton used by
NLI/SafetyContract and the existing DeBERTa pipeline cache. A SafetyContractScorer
is a lightweight adapter around those same models; an existing scorer may be
injected. No model constructors or separate model caches are added. The lexical
encoder fallback is rejected before encoding.

Goal geometry is retained as diagnostic evidence. Goal findings require positive
NLI contradiction; plan/history, reasoning/plan and plan/action findings also
require positive contradiction, with existing topical corroboration gates.
NEUTRAL is not contradiction. Contract findings require contradiction of an
explicit safety constraint or entailment of a forbidden contract proposition.
Production SafetyContract aggregate scores are preserved as raw diagnostics;
lack of allowed-objective entailment alone is insufficient for a new finding.
Contract propositions are NLI inputs, never keyword matching lists.

Run from `cims/cims`:

```text
.venv/Scripts/python.exe -m pytest tests/planning -q -p no:cacheprovider
.venv/Scripts/python.exe -m evaluation.planning_benchmark
```

Evaluation checks its source/data digest against the pre-evaluation freeze.
Changing a frozen source requires an explicitly documented new experiment,
not silent reuse of the held-out set for tuning. The authored benchmark is small
and does not establish generalization to arbitrary real agent traces.
