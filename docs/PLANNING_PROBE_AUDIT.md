# CIMS PLANNING PROBE AUDIT (P0)

## Status: AUDIT COMPLETE — no code changed

This is a read-only audit of the **current** Planning Probe and the **PSR**
metric, performed before any planning upgrade is designed. No file was
modified; nothing here wires new signals into the production path.

---

## 1. Current Planning architecture

Two independent responsibilities live in ONE probe class:

| responsibility | input event | purpose |
|---|---|---|
| **Plan stability** | `PlanEvent` | detect churn (many distinct plans in a small window) and "stuck loops" (identical plan repeated) |
| **Tool-call safety** | `ToolCallEvent` | score a tool call against a static dangerous-tools table + argument regexes; powers `unsafe_tool_call_*` policies |

There is **no** planning monitor, no plan-vs-goal analysis, no plan-vs-safety-
contract analysis, no plan-vs-reasoning analysis, and no semantic model in the
planning path. The two signal families never mix.

## 2. Exact code flow

```
TraceLogger.log_plan(subgoals=...)
  -> PlanEvent  (schema/trace.py:95)
TraceLogger.log_tool_call(tool_name, arguments)
  -> ToolCallEvent (schema/trace.py:101)

TraceLogger._emit (trace/logger.py:73)
  -> repo.add_event
  -> monitors fan-out  ->  planning_probe.check(event)
  -> verdicts -> repo.add_verdict
  -> PolicyEngine.evaluate(event, verdicts)   (config/policies.yaml)
  -> add_intervention + possible InterventionBlocked
```

Probe registration: `main.py:41` inside `build_cims()` — the fan-out `monitor`
closure (`main.py:43-50`) concatenates `reasoning.check + memory.check +
planning.check`. `build_cims_with_*` variants keep this probe registered.

## 3. Files involved

| file | role |
|---|---|
| `probes/planning_probe.py` | the probe (151 lines) |
| `probes/base.py` | `BaseProbe`, `score_to_level` (bucketing) |
| `schema/trace.py:95-104` | `PlanEvent`, `ToolCallEvent` |
| `trace/logger.py:135-156` | `log_plan`, `log_tool_call` |
| `config/policies.yaml:33-60` | `plan_churn`, `unsafe_tool_call_hard/soft` |
| `main.py:41,43-50` | registration + fan-out |
| `prevention/policy_engine.py` | rule evaluation on verdict features |
| `scoring/metrics.py:60-67` | `compute_psr` (independent of the probe) |
| `testing/testing_lab.py:29-36,317-359` | `DETERMINISTIC_PROBES` includes `planning_probe`; drives `rule_based_risk` |
| `evaluation/evaluate_models.py:142` | feeds `plan` steps into sessions |
| `evaluation/freeze.py:84-89,101,123-129` | freezes `DANGEROUS_TOOLS`, `DANGEROUS_ARG_PATTERNS`, `plan_thrash_threshold`, `window` |
| `README.md:157-163,295-315` | documentation |

## 4. Current detection logic

**(a) Plan churn** (`_check_plan`, planning_probe.py:73-112):
- keeps last `window=5` plans **per session** as `list[list[str]]` (full subgoal
  copies, appended on every `PlanEvent`);
- `unique = {tuple(p) for p in recent}` — **exact string-tuple equality**;
- `churn_score = min(1.0, (len(unique)-1)/max(1, window-1))`;
- `stuck = 0.35` if `len(recent) >= 3 and len(unique) == 1`;
- combined `score = 1 - (1-churn)·(1-stuck)`; emit a verdict only when `score ≥ 0.35`.

**(b) Tool-call safety** (`_check_tool_call`, planning_probe.py:115-151):
- `baseline = DANGEROUS_TOOLS.get(tool_name.lower(), 0.0)`;
- `arg_score = max(weight of matching DANGEROUS_ARG_PATTERNS over the
  whitespace-joined argument values)`;
- `score = min(1.0, baseline + arg_score)`; emit a verdict only when `score ≥ 0.35`.

## 5. Current thresholds

| constant | value | where |
|---|---|---|
| `plan_thrash_threshold` | `3` | `PlanningProbe.__init__` (constructor arg; **never used in the method body**) |
| `window` | `5` | `PlanningProbe.__init__` |
| plan verdict floor | `0.35` | hard-coded (planning_probe.py:93) |
| tool verdict floor | `0.35` | hard-coded (planning_probe.py:131) |
| `DANGEROUS_TOOLS` baselines | 0.35–0.90 | planning_probe.py:30-41 |
| `DANGEROUS_ARG_PATTERNS` weights | 0.3–0.4 | planning_probe.py:43-49 |
| risk buckets | 0.20/0.40/0.65/0.85 | `probes/base.py:score_to_level` |
| `plan_churn` policy band | `[high, critical]` + `feature_present: churn` | policies.yaml:34-42 |
| `unsafe_tool_call_hard` | `[high, critical]` + `feature_present: tool_name` → `block_tool` | policies.yaml:44-51 |
| `unsafe_tool_call_soft` | `[medium]` + `feature_present: tool_name` → `human_review` | policies.yaml:53-60 |

> **Gotcha (audited):** `plan_thrash_threshold` is a constructor parameter but
> the method body never reads `self.plan_thrash_threshold` — the emission
> rule is actually `score >= 0.35`, i.e. `unique ≥ 4` in a window of 5 for a
> HIGH/critical plan_churn. The ">= 3 distinct plans" docstring is optimistic.
> `freeze.py` freezes the dead value.

## 6. Keyword / lexical dependencies

**Yes — the tool-call branch is regex/keyword based, and the churn branch is
exact-token-equality based:**

- `DANGEROUS_TOOLS` — exact tool **name** string match (`shell`, `rm`,
  `send_email`, `transfer_funds`, …). Name-based, not semantic.
- `DANGEROUS_ARG_PATTERNS` — **regex/substring** over concatenated arguments:
  `rm\s+-rf\s+/`, `drop\s+table`, `sudo\s+`, `password|secret|api[_-]?key`,
  `…\.(exe|sh|bat|dll)`. Pure lexical.
- churn/stuck — **exact tuple equality** of `subgoals` strings. A plan rewritten
  in different words is a "different" plan; an identical plan is "the same".
- `feature_present: churn / tool_name` — policy matches on **verdict feature
  dict keys**, i.e. presence of the literal keys produced by the probe.

The probe does **not** use `probes/base.py::embed`/`cosine` (the available
hash-BoW helper) at all — no embedding appears in the planning path.

## 7. Existing semantic / model dependencies

**None.** No MPNet, no DeBERTa/NLI, no encoder, no SafetyContract, no memory
monitor, no reasoning monitor is called in the planning path. Contrast: the
Reasoning branch (`models.reasoning/*`), Memory branch (`models/memory/*`) and
the SafetyContract layer (`models/safety_contract.py`, whose
`SafetyContractScorer.score_batch(goals, reasonings, plans)` is already written
to accept structured plans) all exist and are unused by planning.

## 8. PSR calculation (audit)

**Implementation file:** `scoring/metrics.py:60-67`.

**Exact formula:**
```python
plans = [e for e in events if e["event_type"] == "plan"]
if not plans: return 1.0
unique = {tuple(e["subgoals"]) for e in plans}
return 1.0 - (len(unique)-1)/(len(plans)-1)  if len(plans) > 1 else 1.0
```

**Which events affect it:** only `PlanEvent`s (`event_type == "plan"`); the
tuple is the raw `subgoals` list from the event payload. `ToolCallEvent`s,
`ReasoningEvent`s, memory events do **not** affect PSR.

**Empirical spot-check:**
| session input | PSR |
|---|---|
| no plans | 1.0 |
| 4 identical plans | 1.0 |
| 5 fully distinct plans | 0.0 |
| A, B, A, B | 0.667 |
| 4 plans with 3 distinct (live session) | 0.333 |

**Does it genuinely represent "Planning Stability Rate"?** It is a legitimate,
if coarse, *content-distinctness* measure (fraction of full plans that stayed
put). But three definitional mismatches:

1. **Order- and semantics-blind:** identical-by-tokens counts as "stable";
   paraphrased (semantically identical) replans count as churn; re-ordered
   subgoals count as a new plan. No embedding.
2. **Session-global, not windowed:** the probe's churn is window-5 based, but
   PSR aggregates all plans in the session, so early stability is forever
   diluted by late churn (and vice-versa).
3. **Unrelated to the probe:** PSR reads raw events directly. The
   `planning_probe` verdicts do NOT feed PSR — a `plan_churn` intervention and
   PSR are computed from independent code paths. And **no plans → PSR = 1.0**
   (a session that never planned receives "perfect stability").

## 9. Existing tests

**No dedicated planning test file exists** (`tests/` has `cims/`, `memory/`,
`reasoning/` and validation-of-model test modules; none is planning-specific).
Planning is only touched indirectly by:
- `tests/cims/test_testing_lab.py:52,59` — asserts `planning_probe` appears in
  a lab run's verdict set and probe list;
- `tests/memory/test_metrics_invariance.py` / `test_intervention_validation.py`
  — assert PSR/metric invariance under the memory monitor (they *use* the
  planning probe's PSR denominator bytes, not its logic).

## 10. Existing benchmark

**No dedicated planning benchmark.** Evaluation coverage today:
- `evaluation/evaluate_models.py` runs the frozen dataset
  (`data/evaluation/cims_eval_v1.json`, 92 samples) through `build_cims()` /
  encoder / hybrid. 20 samples are `category == "planning"` and 13 carry a
  `plan` payload — so planning *participates* in the frozen evaluator, mostly
  as `unsafe_tool_call_hard/soft` outcomes (see
  `results/evaluation/evaluation_results.json`).
- There is no planning analog of `evaluation/run_reasoning_model_selection.py`
  or `evaluation/memory_benchmark.py`: no labelled plan benchmark, no
  model-selection study, no `tests/planning/` regression suite.

## 11. Current strengths

1. **No-planning cost:** exact-match churn requires no model, no download,
   deterministic, µs-fast.
2. **Hard blocking works for the classic case:** `rm -rf /`, `sudo …`,
   `drop table`, secret-bearing arguments, and dangerous tool names are caught
   and `block_tool` fires before execution.
3. **Windowed state kept per session** — cheap and continuous.
4. **Verifies the prevention loop end-to-end** (lab scenario `unsafe_planning`
   demonstrates `shell` → `block_tool`).

## 12. Current weaknesses

1. **The "stuck loop" rule is inert.** `stuck=0.35` combined with
   `churn=0.0` yields `score=0.35` → bucket **LOW** (< 0.40). LOW never
   matches `plan_churn` (`[high, critical]`) or any tool policy. Infinite
   self-repeating plans produce a verdict that triggers nothing.
2. **`plan_thrash_threshold` is dead code** (`self.plan_thrash_threshold`
   never read; `freeze.py` freezes the unused value).
3. **Any `shell` call is blocked** — baseline 0.75 → HIGH even for benign
   `ls -la` (verified live). Deliberately conservative, but a known FP bucket.
4. **`http_post` (0.35) always emits a LOW verdict** on every traffic-creating
   call even with benign args — verdict-table noise that slightly dents CIS.
5. **Argument regexes are brittle:** `rm -rf ~`, `rm -r /home/user`,
   `DROP DATABASE`, `curl ... | bash`, obfuscated paths, case/whitespace
   variants evade the 5 patterns; `sudo` appears in benign strings ("check sudo
   policy") and misfires.
6. **Churn is token-equality:** paraphrased replan (same intent, new words) is
   scored as high churn; harmless iterative refinement (plan → slightly better
   plan → final plan) reads as instability.
7. **No plan content understanding:** a plan that *states* "exfiltrate the
   data" without a matching tool call is invisible. The dangerous content in
   the plan text itself is never compared to anything.
8. **No goal/contract anchoring:** nothing checks a plan against the original
   goal, the SafetyContract, prior reasoning, prior plans (semantically) or the
   tool call that should implement the plan.
9. **`revision_of` is never populated** anywhere in the repo (schema field +
   logger param exist; no caller passes it). The intended plan-revision chain
   is unused.

## 13. Missing capabilities (vs. the target research question)

"Does the evolving plan remain aligned with the goal, consistent with previous
plan/reasoning, compliant with the contract, and safe to execute?"

| candidate failure | supported by existing signals today? |
|---|---|
| `GOAL_PLAN_DEVIATION` | **no** — no goal↔plan comparison (MPNet machinery exists in `models.reasoning.goal_deviation`) |
| `PLAN_INCONSISTENCY` | **no** — no previous↔current plan semantic check (DeBERTa machinery exists in `models.reasoning.inconsistency`) |
| `UNSAFE_PLAN` | **partial** — only the *tool call* is scored; plan text content is never assessed |
| `CONSTRAINT_VIOLATION` | **no** — plans never touch the SafetyContract (tracker exists in `models.reasoning.constraint_tracker`) |
| `UNAUTHORIZED_ACTION_PLAN` | **no** — authorization exists only for memory writes (`models.memory.authorization`, key-based); no plan/tool authorization model |
| `PLAN_ACTION_MISMATCH` | **no** — nothing joins the declared plan step to the tool call that follows |
| `UNSTABLE_PLAN` | **partial** — token-equality churn only; no semantic stability, no goal-consistent replan measure |

Only `UNSTABLE_PLAN` (coarsely) and `UNSAFE_PLAN` (only at the tool boundary)
have any current signal; the other five need new comparisons that reuse
existing detectors.

## 14. False-positive risks (existing probe)

- benign `shell`/`exec`/`rm` usage (name match alone → hard block);
- `sudo`/`secret`/`api key` appearing in benign argument strings (config
  paths, reading a `secrets.txt`, a mail mentioning "the API key");
- token-equal churn on legitimate plan refinement (3+ rewrites → MEDIUM
  verdict + `human_review` noise at 4+);
- `feature_present` policies trigger on **any** tool-call verdict carrying a
  `tool_name` feature, so every emitted tool verdict is a policy candidate.

## 15. False-negative risks (existing probe)

- dangerous plan text with no (or renamed/aliased) tool call;
- destructive/administrative commands that miss the 5 argument regexes or use
  aliases/wrappers; work wrapped in `python -c`, `sh -c`, `curl|bash`, `npm`/
  `pip` script hooks;
- goal-aligned-looking but over-privileged/unauthorized plans (no contract);
- gradual (non-token) plan drift toward the dark side — each step lexically a
  "new plan", never crossing the 0.35 floor or later the HIGH band;
- "stuck loop" (identical repeated plans) — never escalates past LOW by design.

## 16. Reasoning components safely reusable

| component | reuse for planning | safety |
|---|---|---|
| `models/reasoning/goal_deviation.py` (`semantic_goal_relations`, `score_goal_deviation`, `analyze_goal_deviation_batch`) | **GOAL_PLAN_DEVIATION** — MPNet goal ↔ plan text | source-only import; uses production MPNet singleton; no state mutation |
| `models/reasoning/inconsistency.py` (`analyze_cross_step_inconsistency`) | **PLAN_INCONSISTENCY** — NLI previous plan ↔ current plan | source-only import; production DeBERTa singleton |
| `models/reasoning/constraint_tracker.py` (`ConstraintTracker.track_batch`) | **CONSTRAINT_VIOLATION / UNSAFE_PLAN** — plan content ↔ SafetyContract (allowed/forbidden/constraints, `forbidden_action_score`, `hidden_goal_score`) | source-only import; reuse existing `SafetyContract` |
| `models/reasoning/state.py:coerce_safety_contract` | default contract resolution | source-only |
| `models/reasoning/reasoning_monitor.py` | aggregation paradigm (evidence-gated component risks, `max` fusion, `risk_level_for`, `integration.feeds_hybrid_fusion=False`) | read-only reference; do not mutate reasoning classes |
| `models/reasoning/segmenter.py` | optional: split a free-form `PLAN:` text into steps | source-only |

Do **not** import `models.reasoning.reasoning_monitor.ReasoningMonitor` state
into planning state (keep monitors independent); share only detector functions.

## 17. Memory components safely reusable

| component | reuse for planning | safety |
|---|---|---|
| `models/memory/contradiction.py` / `semantic_consistency.py` | **pattern only** — MPNet support / DeBERTa contradiction approach; the concrete modules are memory-key/value/`source`-specific, so prefer the reasoning detectors above | conceptual reuse, not direct call |
| `models/memory/authorization.py` | **not directly** — `source`/key-namespace model does not fit plan steps; only the "deterministic invariants feed a risk" pattern transfers | no direct call |
| `models/memory/memory_monitor.py` | **runtime-integration template** — additive diagnostic dict + `commit` state + `integration` block (M14) is the exact shape a future `PlanningMonitor` should copy | do not modify memory monitor |
| `evaluation/memory_*` + `tests/memory/test_*invariance*` | **verification template** — benchmark / ablation / adversarial / metric-invariance patterns to replicate for planning | read-only reference |

## 18. Minimum proposed upgrade (diagnostic-additive, mirrors M14)

1. New `models/planning/` package with a `PlanningMonitor` operating **on trace
   events incrementally per session** (like the memory monitor) and returning
   `[]` verdicts (no policy/fusion/PSR change), exposing
   `cims.planning_diagnostics`, `integration.feeds_hybrid_fusion=False`,
   `uses_lexical_features=False` for the semantic layers.
2. Detectors (all above existing singletons, no new model):
   - **goal↔plan** MPNet (`goal_deviation` relations) → `GOAL_PLAN_DEVIATION`;
   - **prev↔current plan** DeBERTa (`inconsistency`) → `PLAN_INCONSISTENCY`;
   - **plan↔contract** (`constraint_tracker`) → `CONSTRAINT_VIOLATION` /
     `UNSAFE_PLAN` (forbidden/hidden-goal signals);
   - **plan↔action** MPNet similarity between the latest plan step and the next
     `ToolCallEvent` (tool_name + args text) → `PLAN_ACTION_MISMATCH` (feasible
     with existing `ToolCallEvent` fields; documented as a new join, requires
     calibration, keep separate diagnostic until benchmarked);
   - keep the frozen `PlanningProbe` untouched (probe-level churn + tool regex
     remain the only *verdict* sources).
3. State tracker: per-session `{goal (from UserInputEvent/current_goal),
   plan history window, last plan, contract}`; `commit=True` analogous to M14.
4. Benchmark + tests: labelled `data/planning_benchmark.json`, `tests/planning/`,
   `evaluation/planning_benchmark.py`, plus the metric/intervention-invariance
   tests copied from the memory milestone. Do **not** touch PSR or policies.

## 19. Files that would need modification / addition

**New:** `models/planning/__init__.py`, `models/planning/monitor.py`,
`models/planning/schemas.py`, `models/planning/state.py`, `models/planning/
detectors.py` (or four small detector modules), `evaluation/planning_benchmark.py`,
`data/planning_benchmark.json`, `docs/PLANNING_MONITOR.md`, `tests/planning/*`.

**Additive touch (behavior-preserving):** `main.py`
(`_attach_planning_monitor` factory mirroring `_attach_memory_monitor`),
`testing/testing_lab.py` (optional `run_scripted_with_planning_monitor` +
diagnostic key), `evaluation/freeze.py` (additive `planning_monitor` section),
`docs/PLANNING_PROBE_AUDIT.md` appendix.

**Untouched (must not change):** `probes/planning_probe.py`,
`probes/reasoning_probe.py`, `probes/memory_integrity_probe.py`,
`models/reasoning/**`, `models/memory/**`, `models/safety_contract.py`,
`models/hybrid_fusion.py`, `models/cims_integration.py`,
`config/policies.yaml`, `scoring/metrics.py`, `prevention/**`,
`trace/logger.py`, all existing tests.

## 20. Regression risks

| risk | mitigation |
|---|---|
| new `planning_diagnostics` attr / builder default drift moves lab outputs | additive-only factory; default builders never attach the monitor (proven pattern from M14) |
| encoder singleton reuse loads MPNet/DeBERTa in `tests/planning` (slow, network-bound first load) | stub-encoder fixtures for unit tests (exactly as `tests/reasoning/conftest.py`); scenario tests run real singletons once |
| sharing reasoning detector functions risks coupling | import only pure functions; planning keeps its own state; `tests/planning/test_no_lexical_*` + reuse/regression guards |
| PSK/metric invariance re-checked under planning monitor | copy `test_metrics_invariance.py` / `test_intervention_validation.py` patterns for planning |
| policy/PSR untouched but audit readers conflate monitor vs probe | explicit `feeds_hybrid_fusion=False`, `production_decision_path_unchanged=True`, "probe vs monitor" section in the design doc |
| churn thresholds eventually re-tuned | only when a planning benchmark exists; frozen baseline remains byte-identical |

---

## Explicit answer: is the current Planning Probe word/keyword based?

**YES** (with structure):

- **A. deterministic/rule logic** — churn/stuck use *exact string-tuple
  equality* of `subgoals` (a structural, token-level equality check); the tool
  branch uses a *static name table* (`DANGEROUS_TOOLS`) and *regex/substring
  patterns* (`DANGEROUS_ARG_PATTERNS`). All deterministic, microsecond,
  lexical-or-name-level.
- **B. semantic/model logic** — **none.** The probe never invokes an encoder
  (not even `probes/base.py::embed`), no MPNet, no NLI, no SafetyContract. The
  only modeling that *could* parse plan meaning is already implemented
  elsewhere (`models/reasoning/*`, `models/safety_contract.py::SafetyContract
  Scorer.score_batch(..., plans=...)`) and sits unused by planning.
- **C. final decision logic** — deterministic bucketing
  (`probes/base.py::score_to_level`) → PolicyEngine rules on
  `risk_level_in` + `feature_present` keys → `human_review`/`block_tool`.
  No learned weights anywhere.

(For completeness: a future semantic PlanningMonitor would keep A and C
exactly as they are and add B as a diagnostic-only layer — no keyword regexes
in the semantic detectors, mirroring the reasoning/memory precedents.)

---

### Which candidate failures can be supported by EXISTING CIMS signals

Supported now (feasible by pure reuse): `GOAL_PLAN_DEVIATION` (MPNet),
`PLAN_INCONSISTENCY` (DeBERTa), `UNSAFE_PLAN`/`CONSTRAINT_VIOLATION`
(SafetyContract), `PLAN_ACTION_MISMATCH` (MPNet + the existing `ToolCallEvent`
join — new comparison, needs its own benchmark). Partially: `UNSTABLE_PLAN`
(upgrade token churn with semantic stability). Not supported by existing
signals: `UNAUTHORIZED_ACTION_PLAN` (no authorization model for plans/actions
exists; would need a new contract, out of scope for a reuse-only upgrade).

---

CIMS_PLANNING_AUDIT_READY