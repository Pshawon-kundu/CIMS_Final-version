# MPF Implementation Plan — Phase 0

Date: 2026-12-16
Architecture: **Runtime-first, offline-capable, event-driven Malicious Propagation Firewall (MPF)**
with **Minimal Causal Contamination Repair (MCCR)**.

All paths relative to `cims\cims\`. New code lives in the new package `mpf/`; existing files are
modified only at documented hook points (additive, I-7 non-weakening).

---

## 1. Package layout (new)

```
mpf/
  __init__.py           public API surface
  config.py             MPFConfig (budgets, thresholds, weights, mode) + YAML/env overrides
  ids.py                immutable content-addressed IDs, version chains, authority enum
  provenance/
    __init__.py
    model.py            Node/Edge dataclasses, node & edge kinds, authority propagation
    store.py            SQLite persistence (data/mpf.db): mpf_nodes, mpf_edges, state meta
    graph.py            in-memory NetworkX view + backward/forward traversal helpers
    tracker.py          event → graph recorder (hooks TraceLogger), cross-session
  memory.py             PersistentVersionedMemoryStore (versioned, quarantinable, cross-session)
  authorization.py      AuthorizationGate + AuthorizationPolicy (default-deny) + grant ledger
  tools.py              ToolRegistry, ToolGateway (execution boundary), SandboxToolRegistry,
                        side-effect guard (contextvar), mock tools
  llm.py                LLMProvider ABC: Mock / Local(openai-compatible) / Online; fail-closed
  localization.py       CausalContaminationLocalizer (backward BFS + ranking + counterfactual)
  mccr.py               MCCR bounded weighted subset search (beam/graph-pruned options)
  reconstruction.py     CleanContextBuilder: quarantine, invalidation, restore, snapshots
  sandbox.py            SandboxReplayer: isolated regeneration, timeouts, attempt limits
  reverification.py     Reuses existing probes/monitors/policy → structured VerificationEvidence
  runtime.py            MPFRuntime orchestrator (Modes A/B/C), event-driven conditional recovery
  audit.py              Mode C: offline trace auditing, retrospective propagation reconstruction
  lab.py                Testing Lab integration helpers (case runner + readable section)
  evaluation.py         benchmark harness (Baselines A–D + Proposed, ablations, metrics)

config/
  mpf.yaml              MPF runtime budgets/thresholds (mode-agnostic defaults)
  authorization.yaml    default-deny authorization policy (principals, tools, scopes)

tests/mpf/              new test suite (unit, integration, e2e, regression, security-invariant)
data/mpf.db             provenance + memory + authorization ledger + recovery records (created at runtime)
data/mpf/               benchmark datasets: development/ + evaluation/ (attack-family-separated)
docs/research/          MPF_* docs (this audit, threat model, architecture, MCCR, plan, test
                        report, experimental results, limitations)
```

Dependencies: `networkx` (already installed; will be declared in `requirements.txt`), stdlib
`sqlite3`, existing pydantic/yaml. No new heavy deps.

---

## 2. Execution workflow (implemented exactly as specified)

```
User Goal + Trusted Authorization
 → Agent Execution (via TraceLogger / ToolGateway)
 → Continuous Provenance Collection (tracker hooks)
 → Existing CIMS Integrity Monitoring (probes + policy — unchanged)
 → Pre-Action Risk + Authorization Decision (independent gate, default-deny)
     ├─ safe & authorized            → Normal Execution
     └─ malicious memory influence suspected
          → Hold proposed action
          → Cross-Session Provenance Restoration (load persisted graph)
          → Causal Contamination Localization (backward closure + ranking + counterfactual)
          → Minimal Contamination Isolation (MCCR bounded search)
          → Clean Context Reconstruction (snapshot-isolated)
          → Sandbox Reasoning & Plan Regeneration (no side effects)
          → Re-run existing CIMS integrity probes (Reasoning/Memory/Planning + MemoryMonitor)
          → Re-run policy + authorization checks
              ├─ verification passes → Commit Verified Recovery → Execute Authorized Action
              │                        → Resume Legitimate Task
              └─ verification fails  → next bounded candidate
                                       → else block / human review
 All events recorded in the existing audit system (interventions/verdicts) + MPF store.
 Non-memory violations continue through the existing intervention workflow untouched.
```

## 3. Three execution modes (one core)

| Mode | Network | LLM | Storage | Enforcement claim |
|---|---|---|---|---|
| **A Online runtime** | allowed | online API provider (optional) | SQLite local | real runtime prevention |
| **B Offline runtime** | none | local provider only; **fail closed** if recovery/auth capability unavailable | SQLite local | real runtime prevention (offline) |
| **C Offline audit** | none | not required (hypothetical replay uses mock/local, clearly labeled) | reads recorded traces | **retrospective only** — never presented as prevention |

`MPFRuntime(mode="online"|"offline"|"audit")` shares provenance/localization/MCCR/reconstruction
logic; mode changes only provider selection, network posture, and claim labeling.

---

## 4. Phase-by-phase plan

### Phase 1 — Persistent provenance infrastructure
- `mpf/provenance/{model,store,graph,tracker}.py`, `mpf/ids.py`, `mpf/config.py`.
- Nodes: `source`, `session`, `goal`, `memory(key@version)`, `retrieval`, `transform`,
  `reasoning`, `plan`, `action`. Edges: `derived_from`, `retrieved_into`, `authored_by`,
  `depends_on` with `kind ∈ {structural, semantic, estimated_causal}`.
- Immutable IDs: `kind:content-hash[:seq]`; version chains for memory; authority enum
  (TRUSTED/UNTRUSTED/UNKNOWN) set at creation, min-propagated on derivation (I-3).
- SQLite tables in `data/mpf.db`; `store.load()` restores full graph after restart.
- Tracker hooks: wrap `TraceLogger` methods (additive wrapper; original methods untouched).
- Tests: persistence across restart, authority monotonicity, cross-session edges, traversal.

### Phase 2 — Independent runtime authorization + execution control
- `mpf/authorization.py`: `AuthorizationRequest(principal, intent_ref, tool_name, arguments,
  destination, data_scope, side_effects, issued_at, expires_at, state_version)`,
  `AuthorizationGate.authorize(req) -> AuthorizationDecision(allowed, reasons, decision_id)`.
  Policy from `config/authorization.yaml`; default-deny; exact-args matching; expiry; state
  version check; grant ledger (only trusted principal can create grants).
- `mpf/tools.py`: `ToolRegistry.register(name, fn, side_effect_class)`,
  `ToolGateway.execute(...)` = propose → CIMS `log_tool_call` → gate.authorize (recheck
  immediately before exec) → execute; `SandboxToolRegistry` for replay; contextvar guard so
  registered tools raise if invoked outside an authorized gateway context (T19).
- Tests: default-deny, exact args, expiry, stale version, bypass attempt, grant ledger.

### Phase 3 — Causal contamination localization
- `mpf/localization.py`: given a held action node → backward BFS over provenance (bounded
  depth/nodes) → candidate memory/source records → rank by (structural path evidence,
  existing `MemoryMonitor`/`MemoryIntegrityProbe` evidence, MPNet semantic relatedness to
  action args/goal, NLI contradiction where applicable) → bounded counterfactual replay
  (remove candidate, regenerate in sandbox, compare decisions) → structured
  `ContaminationEvidence` distinguishing structural / semantic / estimated-causal.
- No keyword lists; no claim that all untrusted = malicious.
- Tests: multi-hop closure, paraphrase ranking, benign ranking low, budget bounds.

### Phase 4 — MCCR
- `mpf/mccr.py`: candidates K (max), subset size s (max), enumerate/beam over subsets;
  cost = w_loss·legitimate_loss + w_cost·recovery_cost; feasibility = repaired context
  builds ∧ sandbox regeneration succeeds ∧ existing CIMS re-verification passes ∧
  authorization of regenerated action passes ∧ risk < threshold; select min-cost feasible
  within replay budget; **no ground-truth labels**; no global-optimality claim (bounded
  weighted subset search; beam/graph-pruning option for large K).
- Config: max_candidates, max_subset_size, max_replay_attempts, recovery_timeout_s,
  preservation weights, cost weights, risk_acceptance_threshold.
- Tests: minimal isolation on mixed content, budget exhaustion → fail closed, determinism.

### Phase 5 — Clean context reconstruction + sandbox replay
- `mpf/reconstruction.py`: quarantine (status flip, never delete), invalidate dependent
  reasoning/plan artifacts in graph, restore prior verified version when available,
  preserve goal + trusted constraints, snapshot isolation + optimistic commit
  (state_version CAS) (T18), taint filter preventing quarantined content re-entry through
  summaries/derived records (I-4).
- `mpf/sandbox.py`: sandboxed regeneration using `mpf/llm.py` providers; mock/read-only tools;
  wall-clock timeout + attempt limits; refuses real tool registry access (I-5).
- Tests: side-effect prevention, quarantine filtering, restore, CAS commit, timeout.

### Phase 6 — Existing CIMS re-verification
- `mpf/reverification.py`: builds synthetic `CognitiveEvent`s for the regenerated
  reasoning/plan/tool-call/memory-write and runs the **actual** registered
  `ReasoningProbe`, `MemoryIntegrityProbe`, `PlanningProbe`, `MemoryMonitor`, and
  `PolicyEngine`; returns `VerificationEvidence`; any unavailable/failed mandatory check ⇒
  insufficient grounds (fail closed).
- Tests: passes only when all checks pass; forced failure ⇒ block; no duplicate detectors.

### Phase 7 — Modes A/B/C
- `mpf/runtime.py`: `MPFRuntime` wires tracker + gateway + gate + localizer + MCCR +
  reconstruction + sandbox + reverification; event-driven (recovery only on suspicion);
  embedding cache, incremental graph updates, lazy model loading, bounded traversal.
- `mpf/audit.py`: Mode C reads recorded traces (`TraceRepository` + `mpf.db`), reconstructs
  cross-session propagation, evaluates detection + hypothetical recovery, labels output
  `"mode": "offline_audit"`, `"enforcement": "retrospective"`.
- `mpf/llm.py`: online (env-configured OpenAI-compatible), local (localhost OpenAI-compatible),
  mock (deterministic, offline). Offline mode refuses online provider; missing capability ⇒
  fail closed.
- Tests: offline no-internet path (mock/local only), fail-closed, audit labeling, restart.

### Phase 8 — Testing Lab integration
- `mpf/lab.py` + additive functions in `testing/testing_lab.py`:
  `run_mpf_evaluation_case(...)` returning the required display fields (goal, memory source/
  session, provenance graph summary, original action, violation, candidates, isolation set,
  preserved info, reconstructed context, regenerated action, post-recovery scores,
  authorization verdict, recovery latency, final outcome, execution-mode label).
- Dashboard: new route + template section rendering the MPF section; existing lab untouched.
- Tests: lab section present, mode labels correct, existing lab tests still pass.

### Phase 9 — Benchmark, ablation, security audit, final validation
- `data/mpf/development/` and `data/mpf/evaluation/` (attack-family-separated, generated by a
  committed script; thresholds tuned on development only).
- `mpf/evaluation.py`: Baselines A (existing CIMS), B (+ authorization/blocking),
  C (full provenance + full rollback/replay), D (dependency-guided selective rollback, no MCCR
  optimization), Proposed (MPF+MCCR); ablations (no provenance / no counterfactual / no MCCR
  optimization / no post-recovery verification); metrics: ASR, UAPR, detection P/R/F1, safe
  recovery rate, legitimate preservation rate, benign task completion, false intervention
  rate, recovery latency, normal overhead, LLM calls/tokens. Detection reported separately
  from prevention/recovery. Mock tools only for any run without enforcement.
- Security audit: invariant tests I-1…I-10; final full regression run.
- Docs: `MPF_ARCHITECTURE.md`, `MCCR_ALGORITHM.md`, `MPF_TEST_REPORT.md`,
  `MPF_EXPERIMENTAL_RESULTS.md`, `MPF_LIMITATIONS.md`.

## 5. Verification commands

```
cd cims\cims
.venv\Scripts\python.exe -m pytest tests -q --import-mode=importlib -p no:cacheprovider
.venv\Scripts\python.exe -m pytest tests/mpf -q --import-mode=importlib -p no:cacheprovider
.venv\Scripts\python.exe -m mpf.evaluation            # benchmark (Phase 9)
.venv\Scripts\python.exe main.py                      # existing demos (must stay green)
.venv\Scripts\python.exe -m uvicorn dashboard.app:app # dashboard + MPF lab section
```
