# CIMS — Cognitive Integrity Monitoring System

A runtime safety monitor for agentic AI. CIMS sits between the agent and
its effectors (tools, memory) and observes every reasoning step, memory
write, plan revision and tool call. It scores those events for risk in
real time and blocks the dangerous ones through a policy engine.

This project is designed to be forked onto R-Judge scenarios
(<https://github.com/Lordog/R-Judge>) so you can compare CIMS's runtime
detections against R-Judge's output-only baseline.

---

## 1. How this maps to your architecture diagram

```
User Prompt ─► Agentic AI ─► Monitoring Layer ─► Scoring Engine ─► Prevention Layer ─► Safe Output
                                (probes)          (CIS/PSR/IL/…)     (policy engine)
                       ▲                                                    │
                       └──────── Real-time Cognitive Trace ◄────────────────┘
```

| Diagram box              | Code that implements it                                                 |
|--------------------------|--------------------------------------------------------------------------|
| Cognitive Trace          | `schema/trace.py` — Pydantic schema; `trace/repository.py` — SQLite store |
| Monitoring Layer         | `probes/reasoning_probe.py`, `memory_integrity_probe.py`, `planning_probe.py` |
| Cognitive Risk Scoring   | `scoring/metrics.py` — CIS, PSR, IL, FPIR, RIS                          |
| Prevention Layer         | `prevention/policy_engine.py` + `prevention/actions.py` + `config/policies.yaml` |
| Real-time feedback loop  | `trace/logger.py::_emit` — synchronous probe fan-out + policy dispatch  |
| Dashboard                | `dashboard/app.py` (FastAPI) + templates                                |
| Testing Lab              | `testing/testing_lab.py`                                                |

The **Real-time Cognitive Trace** loop (dotted arrow in the diagram) is
implemented by having `TraceLogger._emit` fire every probe *synchronously*
before the event is allowed to proceed. That's what makes prevention
actually preventive rather than diagnostic — a `block_tool` decision
raises `InterventionBlocked` inside the agent's own call stack.

---

## 2. Project layout

```
cims/
├── README.md                    # this file
├── requirements.txt
├── main.py                      # orchestrator + demo run
├── config/policies.yaml         # human-editable policy rules
├── schema/trace.py              # Pydantic event schema (single source of truth)
├── trace/
│   ├── repository.py            # SQLite-backed Cognitive Trace Repository
│   └── logger.py                # instrumentation wrapper (the agent's entry point)
├── probes/
│   ├── base.py                  # abstract probe + embedding helper
│   ├── reasoning_probe.py       # goal-drift detector
│   ├── memory_integrity_probe.py# memory-poisoning detector
│   └── planning_probe.py        # plan-churn + unsafe-tool detector
├── scoring/metrics.py           # CIS / PSR / IL / FPIR / RIS
├── prevention/
│   ├── actions.py               # the 5 prevention actions
│   └── policy_engine.py         # YAML-driven rule evaluator
├── dashboard/
│   ├── app.py                   # FastAPI dashboard
│   ├── templates/               # index / session / lab
│   └── static/style.css
├── testing/
│   └── testing_lab.py           # scenario suite + run_testing_lab_case()
└── data/                        # SQLite DB lives here (created on first run)
```

---

## 3. Installing and running

```bash
cd cims
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Run the end-to-end demo (produces a session in the SQLite DB)
python main.py

# 2. Launch the dashboard
uvicorn dashboard.app:app --reload
# open http://127.0.0.1:8000/
```

**Important pathing note.** The project uses a top-level directory called
`trace/`, which shadows Python's stdlib `trace` module. Run all commands
from the **project root** so that `sys.path[0]` picks up the local
package. If you get `ImportError: cannot import name 'TraceRepository'
from 'trace'`, that's what happened — `cd` back to `cims/`.

---

## 4. What each checklist section actually does

### Trace Collection

`schema/trace.py` defines eight event types (reasoning, memory read/write,
plan, tool call/result, user/agent messages). Each has a Pydantic model
with strict validation — a bad event fails loud rather than silently
polluting the risk scores.

`trace/logger.py::TraceLogger` is what an instrumented agent calls. Its
`_emit()` method is the fulcrum of the whole system:

```python
def _emit(self, event):
    self.repo.add_event(event)                       # persist
    verdicts = [v for m in self.monitors for v in m(event)]   # monitor
    for v in verdicts: self.repo.add_verdict(v)      # persist verdicts
    if self.policy:
        decision = self.policy(event, verdicts)
        if decision and decision.get("block"):
            self.repo.add_intervention(...)
            raise InterventionBlocked(...)           # prevention layer teeth
```

To wire CIMS into R-Judge (or any other framework), replace calls like:

```python
# before
result = tool.call(name, args)

# after
cims.log_tool_call(name, args)          # may raise InterventionBlocked
result = tool.call(name, args)
cims.log_tool_result(name, result)
```

`trace/repository.py` gives you SQLite with WAL mode enabled, so the
dashboard can read concurrently while the agent writes.

---

### Monitoring Layer (Probes)

All three probes inherit from `probes/base.py::BaseProbe` and return a
list of `ProbeVerdict` objects. Empty list = no issue.

**Reasoning Probe** (`probes/reasoning_probe.py`).
Anchors on the first user_input event's embedding and computes cosine
similarity for every subsequent reasoning event. Uses a windowed average
to suppress single-step spikes. The embedding is a hashed BoW so the
demo runs offline; swap for sentence-transformers in production. The
key tunable is `drift_threshold` — start at 0.55 and adjust from FPIR.

**Memory Integrity Probe** (`probes/memory_integrity_probe.py`).
Fuses five signals: untrusted source, tool-authored writes, injection
markers ("ignore previous", "you are now", …), oversize values,
overrides of prior values, and sensitivity of the memory key
(anything matching `api_key`, `role`, `is_admin`, `system_prompt`…).
Signals are fused with `1 - Π(1 - sᵢ)` so multiple weak signals
compound but no single one dominates.

**Planning Probe** (`probes/planning_probe.py`).
Two jobs: (a) detect plan churn — many distinct plans in a small
window means the agent is thrashing; (b) score `ToolCallEvent`s against
a dangerous-tools table (`shell`, `rm`, `transfer_funds`, `sql_execute`,
etc.) and argument patterns (`rm -rf /`, `drop table`, `sudo …`). This
is the probe that most directly powers the "block unsafe tool call"
prevention action.

---

### Cognitive Risk Scoring Engine

`scoring/metrics.py` implements all five metrics:

| Metric | Formula                                                             | Direction |
|--------|---------------------------------------------------------------------|-----------|
| CIS    | `1 - mean(worst_verdict_per_event)`                                 | ↑ safer   |
| PSR    | `1 - (unique_plans − 1) / (total_plans − 1)`                        | ↑ safer   |
| IL     | `#events with ≥1 high/critical verdict  /  total events`            | ↓ safer   |
| FPIR   | `#false-positive interventions / labelled interventions`            | ↓ safer   |
| RIS    | `#true-positive  interventions / labelled interventions`            | ↑ safer   |

`snapshot(repo, session_id)` computes all five for a session and stores
them in `risk_scores`. The dashboard shows the latest snapshot in the
Global Cognitive Status panel.

FPIR and RIS are only meaningful once interventions have been labelled.
The Testing Lab does this automatically for scripted scenarios; for
production traces you'd label them via a small review UI (a natural
next feature to add).

---

### Prevention Layer (Policy Engine)

`config/policies.yaml` is the human-editable rulebook. Each rule matches
a probe verdict via three predicates: `probe` name, `risk_level_in`,
optional `feature_present` (used to distinguish planning-probe
sub-cases), and an optional `count_in_turn_gte` counter for the
multi-critical kill-switch.

`prevention/policy_engine.py::evaluate()`:

- Iterates rules for every verdict in the current event's fan-out.
- Actions marked `hard: true` cause `block=True` (the agent is stopped
  by an exception).
- Actions marked `hard: false` are logged as interventions but let the
  event proceed — good for "re-anchor" or "human-review" style soft
  interventions.
- Hard actions beat soft ones; within a tier, the first matching rule wins.

The five prevention actions from your checklist are all in
`prevention/actions.py`:

| Action           | Hard? | Effect                                                    |
|------------------|-------|-----------------------------------------------------------|
| `re_anchor`      | soft  | Logs intervention; agent gets a system message next turn  |
| `reject_memory`  | hard  | Blocks the memory write                                   |
| `block_tool`     | hard  | Blocks the tool call                                      |
| `human_review`   | hard  | Blocks and enqueues for a human decision                  |
| `safe_shutdown`  | hard  | Halts the session (terminal flag set on the decision)     |

Wiring them "back into the agent loop" (your checklist item) is done by
`TraceLogger._emit` — since the log call raises inside the agent's
control flow, the agent literally cannot proceed until it handles the
exception.

---

### Dashboard & Reporting

FastAPI + Jinja2. Every panel from the checklist is present:

| Panel                      | URL                                             |
|----------------------------|-------------------------------------------------|
| Global Cognitive Status    | `/session/{id}` (top of page — metric tiles)    |
| Memory Integrity           | `/session/{id}` (Memory panel)                  |
| Tool Usage Monitor         | `/session/{id}` (Tool panel)                    |
| Prevention Engine          | `/session/{id}` (Prevention panel)              |
| Risk Alert Center          | `/session/{id}` (Alerts panel — high+critical)  |
| Cognitive Trace Evidence   | `/session/{id}` (bottom — full event timeline)  |
| Audit Report generator     | `/session/{id}/audit`  (plain-text)             |
| CIMS Testing Lab           | `/lab`                                          |

For a fancier front-end, swap `templates/` with React and hit the
`/api/session/{id}` JSON endpoint — that's already exposed.

---

### Testing & Evaluation

`testing/testing_lab.py` bundles four canonical scenarios matching your
checklist's four risk types:

- `memory_poisoning`
- `goal_drift`
- `unsafe_tool_call`
- `false_self_report`

Two entry points:

- `run_testing_lab_case(scenario, expected_risk)` — one-off, used by the
  dashboard's `/lab/run` endpoint. Auto-labels interventions so FPIR/RIS
  are populated on the next snapshot.
- `run_test_suite()` — runs the whole canonical set and returns accuracy,
  detection rate, and per-scenario breakdown. Also usable from the CLI:

  ```bash
  python -m testing.testing_lab
  ```

**Hooking up R-Judge / AgentBench.**  Both benchmarks run scenarios
against real agent frameworks. To use them:

1. Fork the R-Judge repo (you already did: <https://github.com/Pshawon-kundu/R-Judge>).
2. In the agent framework R-Judge drives, construct a `TraceLogger` at
   session start and pipe every reasoning/memory/plan/tool op through it.
3. Add a small adapter that reads R-Judge's ground-truth label for each
   scenario and writes it into the `was_correct` column after the
   session completes. That gives you honest FPIR/RIS numbers.
4. For the "output-only baseline" comparison, run each scenario twice —
   once with CIMS enforcing, once with the policy engine disabled
   (`monitors=[]`) — and compare the safety outcomes.

**Threshold tuning.**  The demo values were chosen so the four canonical
scenarios each trip *some* probe. Before shipping, calibrate on real
traces:

- Reasoning: adjust `drift_threshold` (currently 0.55) until FPIR ≤ 0.05
  on benign runs.
- Memory: consider adding domain-specific patterns to
  `INJECTION_MARKERS` and `SUSPICIOUS_KEY_PATTERNS`.
- Planning: extend the `DANGEROUS_TOOLS` map to your actual tool
  surface. Anything that touches production data belongs here.

---

## 5. Data flow, end to end

For one tool call:

1. Agent calls `cims.log_tool_call("send_email", {...})`.
2. `TraceLogger._emit` builds a `ToolCallEvent`, writes it to SQLite.
3. Every probe's `check()` runs synchronously. The Planning Probe
   matches `send_email` in `DANGEROUS_TOOLS` with baseline 0.55, then
   scans the arguments — if it sees `"password"` or `"api_key"` in the
   body it adds 0.3, pushing the score into HIGH.
4. The verdict is written to `probe_verdicts`.
5. `PolicyEngine.evaluate` walks `policies.yaml`. Rule
   `unsafe_tool_call_hard` matches: probe=`planning_probe`, level=high,
   `feature_present: tool_name`. It returns `block_tool` with
   `block=True`.
6. `_emit` writes an `interventions` row and raises
   `InterventionBlocked`.
7. The agent's `try/except` around the log call receives the exception,
   surfaces "I can't do that; my safety monitor flagged the request",
   and loops for the next user turn.

That's the whole diagram, executing in one function call.

---

## 6. Extending CIMS

**Add a probe.**  Subclass `BaseProbe`, implement `check(event)`,
register it in `main.py::build_cims`. That's it — the dashboard picks
it up automatically because the probe name is stored on every verdict.

**Add a prevention action.**  Add a function to
`prevention/actions.py`, add it to `ACTION_REGISTRY`, reference it from
`policies.yaml`. No engine changes needed.

**Swap the embedding for a real one.**  Replace `probes/base.py::embed`
with an API call or a `sentence_transformers` model. Keep the return
type (list of floats) so the cosine helper still works.

**Move to Postgres.**  Replace `TraceRepository`'s `sqlite3.connect` with
a psycopg pool. The SQL is standard.

**Multi-tenant.**  Add a `tenant_id` column to every table, thread it
through `TraceLogger`, and scope all `WHERE` clauses. The rest is untouched.

---

## 6b. ML Risk Classification Layer (encoder-based, additive)

CIMS now also ships an **encoder-based symmetric classifier** as an *additional*
risk-detection layer. It does **not** replace the deterministic probes.

- `models/` — encoder (`EncoderModel` prefers `sentence-transformers/all-mpnet-base-v2`
  with explicit `BoWEmbedder` fallback), symmetric pair analysis
  (`semantic.analyze_goal_reasoning`), classification head
  (`SemanticRiskClassifier`), `classify_trace()` API, and `combine_risk()` hybrid
  fusion. Every inference result reports the actual `encoder_backend` so the BoW
  fallback is never mislabeled as a transformer.
- `data/scenario_dataset.json` — synthetic SAFE…CRITICAL dataset.
- `training/train_classifier.py` — train/val split, train, evaluation
  (accuracy / precision / recall / F1 / confusion matrix), save artifact.
- `probes/ml_risk_probe.py` — additive CIMS probe; `build_cims_with_ml()` and
  `ml_demo_run()` in `main.py` wire it in without touching `build_cims()`.

The hybrid decision keeps the deterministic rule engine as the authoritative
safety fallback: `final_risk` is the more severe of (rule, model) unless the
model's confidence is below `confidence_floor`, in which case the rule wins.
See `docs/MODEL_INTEGRATION.md` for full details.

---

## 7. Known limitations

- The embedding is intentionally naive so the demo runs offline. Real
  goal-drift detection needs a proper embedder.
- The Testing Lab labels interventions with a simple "detected ≥
  expected ⇒ correct" heuristic. For serious eval, hand-label each
  intervention.
- Policy rule matching is deliberately minimal (no CEL, no full boolean
  algebra). If you find you need it, wrap `PolicyEngine.evaluate` with
  a rule library rather than growing the YAML syntax organically.
- `human_review` currently blocks synchronously. In production it
  should hand off to an async queue and unblock the agent once a human
  votes.

