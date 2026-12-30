# MPF Remaining Limitations

**Date:** 2025-01-15
**Phase:** Runtime Integration, Security Validation and Regression Audit

---

## 1. Incomplete Validations

### 1.1 Full Regression Suite

The complete pytest suite does not finish within 300 seconds. It hangs at
~80-94% progress, likely due to ML model loading tests. The targeted
regression (207 tests) passes completely, but a full-suite run is needed
for final sign-off.

**Impact:** Medium — core functionality verified, but full regression
not confirmed.

### 1.2 End-to-End MCCR Recovery

The MCCR recovery workflow (localize -> MCCR search -> commit -> retry)
has not been tested end-to-end with a real contamination scenario. The
runtime integration tests verify the plumbing but not a complete recovery
cycle with actual poisoned memory.

**Impact:** High — the primary research contribution (MCCR) lacks
end-to-end validation.

### 1.3 Pilot Benchmark

The 60-scenario pilot benchmark (30 malicious, 30 benign, 5 configurations)
has not been created. No comparative metrics (Attack Success Rate,
Unauthorized Action Prevention Rate, etc.) have been measured.

**Impact:** High — no experimental evidence for research claims.

### 1.4 Online/Live LLM Provider

Only the mock LLM provider has been tested. The `OpenAICompatibleProvider`
for local/online LLMs has not been tested with a real endpoint.

**Impact:** Medium — offline mode with mock provider works, but live
regeneration is untested.

---

## 2. Security Limitations

### 2.1 Direct Function Reference Bypass

If code captures the original unwrapped tool function before registration,
it can bypass the `ToolRegistry` guard. The guard only protects callables
obtained via `ToolRegistry.get()`.

**Mitigation:** All tool access must go through `ToolRegistry.get()`.
Documentation and code review required.

**Severity:** Medium — requires disciplined API usage.

### 2.2 In-Process Guard Only

The `ContextVar`-based guard is thread-local but not process-local.
Multi-process deployments need additional isolation (e.g., tool execution
in a separate sandboxed process).

**Severity:** Low for single-process deployments, High for multi-process.

### 2.3 No Cryptographic Provenance Integrity

The provenance graph relies on SQLite storage without cryptographic
signatures. An attacker with file system access could tamper with the
`mpf.db` file undetected.

**Severity:** Low for trusted environments, Medium for hostile ones.

### 2.4 Bounded Traversal May Miss Deep Contamination

`max_traversal_depth` (default 16) and `max_traversal_nodes` (default 512)
bound the backward graph traversal. Contamination paths beyond these
bounds may not be localized.

**Severity:** Low — documented design tradeoff for performance.

---

## 3. Functional Limitations

### 3.1 Action Node Matching

`_find_action_node()` matches by tool name label only, not by exact
arguments. If multiple actions use the same tool, the most recent one
is selected, which may not be the correct action node.

**Severity:** Low — works for typical single-action scenarios.

### 3.2 ReVerifier Probe Instances

The runtime creates fresh probe instances for the ReVerifier rather than
reusing the exact instances from the CIMS logger. This means probe state
(embeddings, history) is not shared between runtime monitoring and
re-verification.

**Severity:** Low — probes are stateless enough for re-verification.

### 3.3 Memory Monitor Not Wired

The `ReVerifier` is created without a `monitor` (MemoryMonitor) instance.
The `memory_monitor` check will always be unavailable, causing
`fail_closed:memory_monitor_not_registered` in verification.

**Severity:** Medium — may cause legitimate recoveries to fail verification.
Should be wired in future work.

---

## 4. Testing Limitations

### 4.1 Mock Tools Only

All tests use in-process mock tools (`build_default_registry()`). Real
tool integration (file system, network, database) has not been tested.

**Severity:** Medium — real-world tool behavior may differ.

### 4.2 No Concurrency Testing

Concurrent memory changes during recovery (T18 scenario) are tested at
the unit level (`test_commit_refuses_stale_state_version`) but not under
actual concurrent load.

**Severity:** Low — CAS mechanism is sound.

### 4.3 No Cross-Session Attack Simulation

Cross-session propagation is tested at the provenance level
(`test_cross_session_propagation_is_visible_in_backward_closure`) but
not as a full attack scenario across application restarts.

**Severity:** Medium — important for the research use case.

---

## 5. Documentation Gaps

The following required documents have not been created:

- `docs/research/MCCR_ALGORITHM_VALIDATION.md`
- `docs/research/MPF_PILOT_BENCHMARK.md`
- Machine-readable benchmark results under `results/`

**Impact:** Medium — documentation deliverables incomplete.

---

## 6. Recommended Next Steps

1. **Wire MemoryMonitor into ReVerifier** — fix `fail_closed` issue
2. **Create end-to-end MCCR recovery test** — poison memory, trigger
   recovery, verify quarantine and legitimate preservation
3. **Run full regression suite** — with per-test timeout or ML test
   exclusion
4. **Create pilot benchmark** — 60 scenarios, 5 configurations
5. **Test with real LLM provider** — local or online endpoint
6. **Add cryptographic provenance signing** — for hostile environments
7. **Document ToolRegistry API requirement** — all tool access via
   `ToolRegistry.get()`
