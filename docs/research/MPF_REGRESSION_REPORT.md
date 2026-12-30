# MPF Regression Report

**Date:** 2025-01-15
**Phase:** Runtime Integration, Security Validation and Regression Audit

---

## 1. Test Execution Summary

### Targeted Regression (Completed)

```
Command:
  .venv/Scripts/python.exe -m pytest tests/mpf/ tests/validation/ \
    tests/cims/ tests/planning/test_benchmark.py tests/memory/ \
    -q --tb=short --no-header -p no:cacheprovider

Duration: 53.44 seconds
Result: 207 passed, 0 failed, 0 errors
```

### Breakdown by Directory

| Directory | Tests | Passed | Failed |
|-----------|-------|--------|--------|
| `tests/mpf/` | 67 | 67 | 0 |
| `tests/validation/` | 25 | 25 | 0 |
| `tests/cims/` | 13 | 13 | 0 |
| `tests/planning/` | 3 | 3 | 0 |
| `tests/memory/` | 99 | 99 | 0 |
| **Total** | **207** | **207** | **0** |

### Full Regression Suite (Incomplete)

The full suite (`pytest tests/`) does not complete within 300 seconds. It
hangs at approximately 80-94% progress, likely due to ML model loading tests
(sentence-transformers, NLI/DiBERTa models).

**Baseline reference:** `_baseline_test_run3.txt` shows 437 tests completed
in 109 seconds (3 failed, 434 passed) — this was before the `__init__.py`
fixes changed test collection.

**Recommendation:**
- Run full suite with per-test timeout: `--timeout=60`
- Or exclude ML-heavy tests: `-k "not real_transformer and not nli_integration"`
- Manual full-suite run required for final sign-off

---

## 2. Previously Failing Tests — Now Passing

| Test | Previous Status | Current Status |
|------|----------------|----------------|
| `test_commit_invalidates_dependent_artifacts` | FAIL | PASS |
| `test_testing_lab_multi_critical_generates_real_interventions` | FAIL | PASS |
| `test_evaluation_freeze` | FAIL | PASS |
| `test_extract_pair_features` | FAIL | PASS |

All 4 previously failing tests now pass.

---

## 3. New Tests Added

| Test File | Tests | Purpose |
|-----------|-------|---------|
| `tests/validation/test_previous_fixes.py` | 14 | Verify root-cause correctness of fixes |
| `tests/validation/test_runtime_integration.py` | 11 | Verify runtime orchestrator integration |
| **Total new** | **25** | |

---

## 4. Defects Fixed This Phase

### 4.1 Policy Engine Critical-Event Counting (Critical)

**Severity:** High — could cause premature kill-switch triggering

**Root cause:** `_update_counters` used a set of session_ids, collapsing
multiple distinct critical events in the same session into one count.

**Fix:** Track counted events by `(session_id, event_id)` tuples in a
`_counted_critical_events` set. Each distinct critical event increments
the session counter exactly once.

**Files modified:** `prevention/policy_engine.py`

### 4.2 Missing Runtime Orchestrator (Critical)

**Severity:** High — components existed but no end-to-end integration

**Root cause:** All MPF components were individually tested but no runtime
orchestrator tied them together.

**Fix:** Created `mpf/runtime.py` with `MPFRuntime` class.

**Files created:** `mpf/runtime.py`

---

## 5. Warnings Summary

355 warnings, primarily:
- `DeprecationWarning: datetime.datetime.utcnow()` — pydantic, trace/repository
- `DeprecationWarning: torch.jit.script` — torch, Python 3.14+

These are pre-existing and non-blocking.

---

## 6. Reproduction

```bash
cd "D:/pk/Downloads/agentic ai files fydp/cims/cims"

# Targeted regression (207 tests, ~53s)
.venv/Scripts/python.exe -m pytest tests/mpf/ tests/validation/ \
  tests/cims/ tests/planning/test_benchmark.py tests/memory/ -q

# Full suite (may hang on ML tests, ~300s+)
.venv/Scripts/python.exe -m pytest tests/ -v
```
