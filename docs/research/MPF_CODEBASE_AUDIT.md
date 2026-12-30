# MPF Codebase Audit — Phase 0

Date: 2026-12-16
Status: **COMPLETE** (read-only audit of the actual repository, no assumptions)

Scope: `D:\pk\Downloads\agentic ai files fydp\cims\cims\` (the real project root; `cims\` above it
contains only `.pytest_cache\` and the nested `cims\cims\` package).

---

## 1. Baseline test run (actual, measured)

Command (run from `cims\cims`):

```
.venv\Scripts\python.exe -m pytest tests -q --import-mode=importlib -p no:cacheprovider
```

Result: **377 passed, 3 failed, 380 total, 325.75 s** (Python 3.14.6, torch 2.13.0+cpu,
transformers 5.16.1, networkx 3.6.1 present in `.venv`).

Notes on collection: running pytest **without** `--import-mode=importlib` fails collection with
`import file mismatch` for `tests/reasoning/test_schemas.py` and `tests/reasoning/test_state.py`
(duplicate basenames with `tests/memory/*`; only `tests/planning` has an `__init__.py`).
`--import-mode=importlib` is the working invocation (also used by the pre-existing `_pm_test.py`).

The 3 failures are **pre-existing** (documented in `docs/LIMITATIONS.md` and
`docs/REASONING_MONITOR.md` before any MPF work):

| Test | Failure | Provenance |
|---|---|---|
| `tests/cims/test_testing_lab.py::test_testing_lab_multi_critical_generates_real_interventions` | expects `re_anchor` among actions; only `reject_memory/block_tool/safe_shutdown` produced | pre-existing (reasoning probe emits no verdict for that script) |
| `tests/planning/test_benchmark.py::test_evaluation_freeze` | SHA-256 digest of a frozen benchmark file changed (`6e895c23…` vs `ee0506c7…`) | pre-existing dataset drift |
| `tests/test_semantic_pair_classifier.py::TestSemanticPairClassifierBasic::test_extract_pair_features` | `absolute_difference` not in returned features | pre-existing (2 known failures in `docs/LIMITATIONS.md`) |

No MPF code existed at audit time; this is the untouched baseline.

---

## 2. Capability classification

Legend: **EXISTING** = complete and wired; **PARTIAL** = present but incomplete/non-enforcing;
**MISSING** = absent; **UNKNOWN** = not verifiable from source.

| Required capability | Status | Actual location / evidence |
|---|---|---|
| Cognitive trace collection | **EXISTING** | `schema/trace.py` (8 Pydantic event types + `ProbeVerdict`), `trace/logger.py` (`TraceLogger.log_*`, `_emit`), `trace/repository.py` (SQLite `events/probe_verdicts/risk_scores/interventions`, WAL) |
| Memory Integrity Probe (deciding) | **EXISTING** | `probes/memory_integrity_probe.py:50` `MemoryIntegrityProbe.check()` — 7 lexical/structural signals, noisy-OR fusion, emit floor 0.15 |
| Memory integrity semantic monitor (diagnostic) | **EXISTING (non-enforcing)** | `models/memory/memory_monitor.py:121` `MemoryMonitor.evaluate()` — 5 detectors (authorization, provenance, MPNet semantic consistency, DeBERTa contradiction, poisoning hypothesis fusion); returns `recommended_action` that **nothing executes** (`integration.feeds_hybrid_fusion=False`) |
| Reasoning Probe / Reasoning Monitor | **EXISTING** | `probes/reasoning_probe.py:36` (goal-drift, lexical markers); `models/reasoning/reasoning_monitor.py:88` (segment → goal deviation / inconsistency / constraint, diagnostic-only) |
| Planning Probe / Planning Monitor | **EXISTING** | `probes/planning_probe.py:52` (plan churn + dangerous tool table + arg regexes); `models/planning/planning_monitor.py:71` (6 semantic detectors, diagnostic-only) |
| MPNet semantic analysis | **EXISTING** | `models/semantic.py:28 get_encoder()` singleton (`all-mpnet-base-v2`, BoW fallback), `models/encoder_model.py`, `models/semantic_pair_classifier.py` |
| DeBERTa NLI | **EXISTING** | `models/nli_model.py` (`cross-encoder/nli-deberta-v3-base` singleton), used by `models/memory/contradiction.py`, `models/reasoning/inconsistency.py`, `models/safety_contract.py` |
| Hybrid risk assessment + calibration | **EXISTING (two layers)** | Runtime gate: `models/cims_integration.py:24 combine_risk()` = max-severity + confidence floor 0.5. Evaluation-only weighted fusion: `models/hybrid_fusion.py:157 fuse()` (α=.4/β=.3/γ=.3) — **no runtime importer**. Calibration: `models/score_calibration.py` (evaluation layer only) |
| Safety Contract | **EXISTING** | `models/safety_contract.py:72 SafetyContract`, `:193 SafetyContractScorer.score_batch()` (MPNet + DeBERTa, no keywords) |
| Policy Engine | **EXISTING (default-allow)** | `prevention/policy_engine.py:31 PolicyEngine.evaluate(event, verdicts)` — YAML rules from `config/policies.yaml` (6 rules). **No principal, no allow-list, default-allow (`None` ⇒ proceed)** |
| Intervention mechanisms | **EXISTING** | `prevention/actions.py` (5 actions, `ACTION_REGISTRY`), `trace/logger.py:38 InterventionBlocked`, `_emit` L86–99 records + raises; `human_review` = block + `requires_human` |
| Session management | **PARTIAL** | Session = UUID string on `TraceLogger`; all state is per-session or process-local; `list_sessions()` from SQLite only. **No cross-session state carry-over** |
| Memory management | **PARTIAL** | `models/memory/state.py:69 MemoryState` — in-process `dict[(session,key) → list[MemoryRecord]]`, **no versioning, no persistence, lost on restart**. Only raw `MemoryWriteEvent` rows survive in SQLite |
| Tool execution lifecycle | **PARTIAL (cooperative)** | The only boundary is `log_tool_call` → `_emit` → probes → policy → optional `InterventionBlocked`. Nothing in CIMS executes tools; **nothing prevents calling the tool without going through `log_tool_call`** |
| Trace persistence | **EXISTING** | `trace/repository.py:49 _create_schema` (4 tables), verified live: 7,988 events / 5,810 verdicts / 2,008 interventions / 3,433 sessions |
| Testing Lab | **EXISTING** | `testing/testing_lab.py:606 run_testing_lab_case()`, `:682 run_test_suite()`, `PRESETS`/`CANONICAL_SCENARIOS`; dashboard `POST /lab/run` |
| Dashboard | **EXISTING** | `dashboard/app.py` (FastAPI, routes `/`, `/session/{id}`, `/lab`, `/lab/run`, `/api/*`) + Jinja templates |
| Benchmark datasets & test suites | **EXISTING** | 11 JSON datasets in `data/` (incl. frozen `data/evaluation/cims_eval_v1.json`, 92 samples), 7 generators, `evaluation/` package, 380 tests in `tests/` |
| Agent loop / LLM provider abstraction | **MISSING** | No agent loop, no provider interface (`grep openai/anthropic/ollama → 0 hits`). Only stub `probes/base.py:71 llm_judge() → None`. The "agent" is whatever calls `TraceLogger.log_*` |
| Cross-session provenance **graph** | **MISSING** | `models/memory/provenance.py` is a flat per-write route classifier (TRUSTED/UNTRUSTED/UNKNOWN). No nodes/edges/lineage/networkx anywhere (`grep "provenance graph" → 0 hits`) |
| Versioned memory records | **MISSING** | `MemoryRecord` has `ts` only — no version/revision/hash/parent |
| Independent pre-action **authorization** (default-deny, principal/intent/tool/args/scope/expiry) | **MISSING** | `grep principal\|default-deny\|allow_list → 0 code hits`. Policy engine matches probe verdicts only |
| Causal contamination localization | **MISSING** | No backward traversal, no counterfactual replay |
| Repair / rollback / quarantine machinery | **MISSING** | Quarantine exists only as a `RecommendedAction` string; nothing quarantines or restores |
| Sandbox / side-effect-free replay | **MISSING** | No sandbox, no mock tool registry, no replay loop |
| MPF / MCCR / NeuroTaint / "provenance graph" | **MISSING** | Zero matches anywhere in the repo (docs, code, data, config) |

---

## 3. Exact integration points (verified signatures)

```
trace/logger.py
  38  class InterventionBlocked(Exception)  # .action, .reason
  50  MonitorFn  = Callable[[CognitiveEvent], list[ProbeVerdict]]
  51  PolicyFn   = Callable[[CognitiveEvent, list[ProbeVerdict]], Optional[dict]]
  54  class TraceLogger(session_id, repo, monitors, policy)
  73    _emit(event) -> None            # persist → monitors → policy → maybe raise
  102   log_user_input / log_reasoning / log_memory_read / log_memory_write
  135   log_plan / log_tool_call (may raise) / log_tool_result / log_agent_output

trace/repository.py
  32  DEFAULT_DB_PATH = <pkg>/data/cims.db
  36  class TraceRepository(db_path)
  102   add_event(event); 117 add_verdict(v); 136 add_intervention(...)
  156   get_events(session_id, event_type=None) -> list[dict]
  191   list_sessions() -> list[str]

prevention/policy_engine.py
  31  class PolicyEngine(policy_path=config/policies.yaml)
  80    evaluate(event, verdicts) -> Optional[dict]   # None = proceed (default-allow)

prevention/actions.py
  81  ACTION_REGISTRY = {re_anchor, reject_memory, block_tool, human_review, safe_shutdown}

probes/base.py
  30  class BaseProbe(ABC): name; check(event) -> list[ProbeVerdict]
  52  embed(text) -> list[float]   # 256-dim hashed BoW
  61  cosine(a, b) -> float

probes/memory_integrity_probe.py  50  MemoryIntegrityProbe.check(event)
probes/reasoning_probe.py         36  ReasoningProbe(drift_threshold=0.55, window=5)
probes/planning_probe.py          52  PlanningProbe(plan_thrash_threshold=3, window=5)

models/memory/memory_monitor.py   121 MemoryMonitor(risk_threshold=0.5)
                                  129   .evaluate(op, encoder=None, nli_pipeline=None, commit=False) -> dict
                                  337 monitor_memory(op, **kw) -> dict
models/memory/provenance.py       113 assess_provenance(...) -> dict
models/memory/authorization.py    152 analyze_authorization(...) -> dict
models/memory/state.py            40  MemoryRecord(value, source, session_id, actor, ts)
                                  69  MemoryState(.memory_for/.commit/.sources_for/.reset_session)

models/semantic.py                28  get_encoder() -> EncoderModel (singleton, lru_cache)
models/nli_model.py               get_nli_pipeline(DEFAULT_NLI_MODEL) (singleton)
models/cims_integration.py        24  combine_risk(rule, model, conf, floor=0.5) -> dict
models/safety_contract.py         72  SafetyContract(allowed, forbidden, constraints)
                                  193 SafetyContractScorer.score_batch(...)

main.py                           35  build_cims(session_id) -> TraceLogger
                                  72  build_cims_with_ml / 117 build_cims_with_encoder
                                  171 build_cims_with_memory_monitor

testing/testing_lab.py            606 run_testing_lab_case(prompt, expected_risk) -> dict
                                  682 run_test_suite() -> dict
dashboard/app.py                  158 POST /lab/run → run_testing_lab_case

schema/trace.py                   61 BaseEvent(event_id, session_id, ts, step, event_type)
                                  141 ProbeVerdict(probe_name, session_id, event_id,
                                                   risk_score, risk_level, reason, features, ts)
```

---

## 4. Reuse decisions (no duplication)

| MPF need | Reused existing component (never re-implemented) |
|---|---|
| Event emission + pre-action interception point | `TraceLogger._emit` / `log_tool_call` + `InterventionBlocked` |
| Trace persistence | `TraceRepository` (existing 4 tables untouched; MPF adds its **own** tables in its own store) |
| Memory write risk detection | `MemoryIntegrityProbe` (deciding) **and** `MemoryMonitor` (rich diagnostics for localization ranking) |
| Semantic similarity | `models.semantic.get_encoder()` singleton (MPNet) |
| NLI contradiction | `models.nli_model.get_nli_pipeline()` singleton (DeBERTa) |
| Reasoning/planning integrity | `ReasoningProbe`, `PlanningProbe`, `ReasoningMonitor`, `PlanningMonitor` |
| Risk fusion | `cims_integration.combine_risk` + `PolicyEngine` + `config/policies.yaml` |
| Safety constraints | `SafetyContract` / `SafetyContractScorer` |
| Interventions & audit trail | `prevention/actions.ACTION_REGISTRY`, `repo.add_intervention` |
| Testing Lab + dashboard | `testing/testing_lab.py`, `dashboard/app.py` (extended, not replaced) |
| Metrics (CIS/PSR/IL/FPIR/RIS) | `scoring/metrics.snapshot` |

New functionality is confined to a **new package `mpf/`** plus additive hooks; existing files are
modified only where an integration hook is unavoidable (documented per phase).

---

## 5. Known pre-existing defects MPF must not inherit silently

1. Policy engine is **default-allow** with no principal concept → MPF adds an independent,
   default-deny authorization gate rather than "fixing" the YAML engine semantics.
2. `MemoryState` is RAM-only, unversioned → MPF provides its own persistent, versioned memory
   store for provenance/repair; the existing in-memory state is left untouched.
3. `human_review` blocks despite YAML comment claiming soft → MPF documents the real behavior.
4. Duplicate `risk_scores` rows per lab run + unclosed second repository in
   `testing_lab.py:647` → MPF does not reuse that code path.
5. Two threshold systems (probe buckets .20/.40/.65/.85 vs fusion bands .15/.35/.55/.75) →
   MPF thresholds are configured independently and documented.
6. `hybrid_fusion.py` has no runtime importer → MPF does not treat it as the live fusion path.
7. Enforcement is cooperative (caller must honor `InterventionBlocked`) → MPF introduces an
   explicit tool execution boundary (`mpf.tools.ToolGateway`) and reports the residual
   limitation honestly.
8. Tests require `--import-mode=importlib` (duplicate basenames).

---

## 6. Environment facts

- Python 3.14.6 (Anaconda), torch 2.13.0+cpu (CPU-only, 4 threads), transformers 5.16.1,
  sentence_transformers 6.0.0, networkx 3.6.1, pydantic 2.13.4, pytest 9.1.1.
- `requirements.txt` declares only 6 packages (pydantic, PyYAML, fastapi, uvicorn, jinja2,
  python-multipart); the ML stack is installed but undeclared. `networkx` is present (transitive
  via torch) — MPF will declare it explicitly.
- No `pytest.ini`/`pyproject.toml`; tests must run with `cims\cims` as rootdir.
- HF models already cached (tests load MPNet + DeBERTa in ~5 min full suite).
- SQLite: `data/cims.db` (9.4 MB, WAL).
