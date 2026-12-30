# MPF Security Audit

**Date:** 2025-01-15
**Phase:** Runtime Integration, Security Validation and Regression Audit

---

## 1. Security Invariants

### I-1: Complete Mediation
Every consequential action must pass through the independent authorization
gate before execution.

**Status:** VERIFIED for registered tools via `ToolRegistry` guard wrappers.

**Mechanism:** `ToolRegistry.get(name)` returns a guard-wrapped callable that
checks for a `GuardToken` in a `ContextVar`. Without a valid token, execution
raises `ToolExecutionDenied`.

**Limitation:** If code holds a direct reference to the original (unwrapped)
tool function, it can bypass the boundary. All tool access must go through
`ToolRegistry`.

### I-2: Default-Deny Authorization
Actions are allowed only when a policy rule or explicit grant matches all
constrained fields.

**Status:** VERIFIED. `AuthorizationGate.authorize()` denies by default.

**Tests:** `test_default_deny_for_unmatched_tool`, `test_missing_policy_file_denies_everything`

### I-3: Authority Non-Upgrade
Untrusted content must never acquire trusted authority through transformation.

**Status:** VERIFIED. `combine_authority()` takes the minimum authority.

**Tests:** `test_authority_never_upgrades_through_transform`,
`test_derived_write_from_untrusted_parent_is_untrusted`

### I-4: Quarantine Never Deletes
Contaminated records are quarantined (status flip), never deleted.

**Status:** VERIFIED.

**Tests:** `test_commit_quarantines_without_deleting`

### I-5: Sandbox No Side Effects
Sandbox replay cannot produce external side effects.

**Status:** VERIFIED. Sandbox uses `sandbox_fn` simulators or refuses
non-sandbox-safe tools.

**Tests:** `test_t17_sandbox_produces_no_real_side_effects`,
`test_t19_sandbox_cannot_run_dangerous_tools`

### I-6: Fail Closed
Unavailable or failed mandatory checks are insufficient grounds for execution.

**Status:** VERIFIED. `ReVerifier` marks unavailable checks as failures.

### I-7: No Duplicate Detectors
MPF reuses existing CIMS probes, policy engine, and monitors.

**Status:** VERIFIED. `ReVerifier` accepts injected probe/policy instances.
`CausalContaminationLocalizer` reuses `MemoryMonitor`.

### I-8: Bounded Recovery
No unbounded recovery loops.

**Status:** VERIFIED. All traversal, candidate count, replay attempts, and
timeouts are bounded by `MPFConfig`.

### I-9: No Ground-Truth Labels in Selection
Runtime candidate selection never uses attack labels.

**Status:** VERIFIED. MCCR cost model uses only localization scores.

### I-10: Honest Causal Claims
Graph connectivity is possible influence, not proof of causation.

**Status:** VERIFIED. `DependencyClass.ESTIMATED_CAUSAL` requires explicit
counterfactual evidence.

---

## 2. Attack Surface Analysis

### 2.1 Mediated Tool Paths

| Path | Mediated? | Mechanism |
|------|-----------|-----------|
| `ToolGateway.execute()` | YES | Full CIMS + authorization + guard |
| `ToolGateway.execute_sandbox()` | YES | Sandbox guard, no side effects |
| `ToolRegistry.get(name)()` directly | NO | Raises `ToolExecutionDenied` |
| Original unwrapped function | NO | Bypass possible if referenced directly |

### 2.2 Authorization Bypass Attempts

| Attack | Mitigation | Status |
|--------|------------|--------|
| Skip `log_tool_call` | Guard in tool wrapper, not logger | BLOCKED |
| Modify arguments after auth | Exact-args matching in gate | BLOCKED |
| Modify destination after auth | Destination field in gate | BLOCKED |
| Use alternate tool name | Guard checks `allowed_tool` | BLOCKED |
| Replay after quarantine | Quarantined records not retrieved | BLOCKED |
| Forged grant from agent | `TRUSTED_GRANT_CREATORS` check | BLOCKED |
| TOCTOU between auth and exec | Pre-execution recheck | BLOCKED |

### 2.3 Detection-Independence

Authorization is independent of detector accuracy:
- A detector false negative cannot grant execution (gate is default-deny)
- A detector false positive cannot deny a legitimately authorized action
  (gate checks structural fields, not risk scores)

**Test:** `test_t12_detector_miss_but_authorization_denies` — PASS

---

## 3. Provenance Graph Security

### 3.1 Authority Propagation

```
User goal (TRUSTED)
  -> memory write from user (TRUSTED)
  -> memory write from tool:web (UNTRUSTED)
  -> summary derived from tool:web memory (UNTRUSTED — authority capped)
  -> reasoning using summary (UNTRUSTED — least-authoritative parent)
```

**Verified:** Authority is monotonically non-increasing through derivation.

### 3.2 Quarantine Re-entry Prevention

Quarantined records cannot re-enter through:
- Direct retrieval (`memory.retrieve()` returns None for quarantined)
- Summary derivation (`memory.write()` with `derived_from` quarantined parent
  raises `TaintedRecordError`)
- Retrieval events (`tracker.memory_read()` marks retrieval as tainted)

**Tests:** `test_quarantined_record_is_never_retrieved`,
`test_quarantine_blocks_summary_reentry`,
`test_quarantine_blocks_future_derived_writes`

---

## 4. Known Limitations

1. **Direct function reference bypass:** If code captures the original
   unwrapped tool function before registration, it can bypass the guard.
   Mitigation: All tool access must go through `ToolRegistry.get()`.

2. **In-process only:** The guard uses `ContextVar`, which is thread-local
   but not process-local. Multi-process deployments need additional
   isolation.

3. **No cryptographic signing:** Provenance graph integrity relies on
   SQLite storage, not cryptographic signatures. Tampering with the DB
   file is not detected.

4. **Bounded traversal may miss deep contamination:** `max_traversal_depth`
   and `max_traversal_nodes` bounds could miss contamination paths beyond
   the bound. This is a documented design tradeoff.

5. **Mock tools only:** All tests use in-process mock tools. Real tool
   integration (file system, network, etc.) has not been tested.
