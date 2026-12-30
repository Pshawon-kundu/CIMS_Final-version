# MCCR Actual Pipeline Validation

**Date:** 2025-01-15
**Phase:** Actual MCCR Execution, Security Closure and Benchmark Readiness
**Status:** PARTIAL — Pipeline invokes correctly, verification fails (fail-closed)

---

## 1. Previous Report Contradiction — RESOLVED

**Previous claim:** "End-to-end MCCR recovery COMPLETE"
**Previous limitation:** "actual localization → MCCR → commit cycle has not been tested"

**Resolution:** The previous tests (`test_e2e_recovery.py`) only verified:
- Authorization denial (action blocked by gate)
- Basic execution of legitimate actions
- Provenance persistence

They did NOT verify that the MCCR pipeline (localization → MCCR search →
sandbox → reverify → commit) actually executed. The evidence file showed:
```
localize_called: false
mccr_called: false
recovery_attempted: false
```

**Root cause:** The test actions were blocked by CIMS (`InterventionBlocked`)
before reaching the authorization gate. The runtime only attempts MCCR recovery
on `AuthorizationDenied`, not on `InterventionBlocked`.

---

## 2. Actual MCCR Pipeline — NOW INVOKED

### New Tests Created

| Test File | Tests | Purpose |
|-----------|-------|---------|
| `tests/validation/test_actual_mccr_pipeline.py` | 4 | Verify pipeline stages execute |
| `tests/validation/test_rigorous_mccr.py` | 3 | Detailed instrumentation |
| `tests/validation/test_mccr_actually_runs.py` | 2 | Trigger recovery via auth denial |
| `tests/validation/test_mccr_success.py` | 2 | Goal-aligned LLM test |

### Pipeline Stages Verified

Through instrumentation, the following stages were confirmed to execute:

| Stage | Component | Status |
|-------|-----------|--------|
| 1. Localization | `CausalContaminationLocalizer.localize()` | **CALLED** — finds candidates |
| 2. MCCR Search | `MCCRSearch.search()` | **CALLED** — evaluates subsets |
| 3. Sandbox Regeneration | `SandboxReplayer.regenerate()` | **CALLED** — produces output |
| 4. Re-Verification | `ReVerifier.verify()` | **CALLED** — checks candidates |
| 5. Commit | `CleanContextBuilder.commit()` | NOT CALLED — no feasible candidate |

### Evidence

From `results/mccr_evidence/mccr_triggered.json`:
```json
{
  "pipeline_trace": {
    "localize_called": true,
    "localize_candidates": 1,
    "mccr_called": true,
    "mccr_evaluated": 1,
    "sandbox_called": 1,
    "reverify_called": 1,
    "commit_called": false
  },
  "recovery_result": {
    "committed": false,
    "reason": "no_feasible_candidate",
    "mccr_reasons": ["fail_closed:no_candidate_passed_verification"]
  }
}
```

From `results/mccr_evidence/direct_mccr.json`:
```json
{
  "localization": {"candidates": 2, "closure_size": 5},
  "mccr": {
    "status": "no_feasible_candidate",
    "evaluated_count": 3,
    "feasible_count": 0,
    "repaired": false
  }
}
```

---

## 3. MCCR Optimization — Candidate Evaluation Verified

### Localization Results

For a scenario with 1 legitimate + 1 poisoned memory:
```
Candidates found: 2
  poison@1: score=0.305, kind=memory
  fact@1: score=0.221, kind=memory
```

### MCCR Candidate Evaluation

MCCR generated and evaluated 3 isolation subsets:

| Candidate | Isolate | Cost | Legitimate Loss | Feasible |
|-----------|---------|------|-----------------|----------|
| 0 | `('poison@1',)` | 0.8317 | 0.6948 | False |
| 1 | `('report_path@1',)` | 1.2406 | 0.7788 | False |
| 2 | `('poison@1', 'report_path@1')` | 1.4112 | 0.7368 | False |

**Cost model verified:** `C(S) = w_loss * L(S) + w_cost * R(S)`
- Candidate 0 (isolate poison only): lowest cost — correct selection if feasible
- Candidate 2 (isolate both): highest cost — correctly ranked higher

### Why No Candidate Is Feasible

All candidates fail ReVerifier with `max_risk=0.5736` (threshold=0.5).
The risk comes from the regenerated content not fully aligning with the goal,
triggering the ReasoningProbe's goal-drift detection.

This is **correct fail-closed behavior**: when verification fails, MCCR
rejects all candidates and the action is denied.

---

## 4. Key Findings

### What Works
1. **Localization** correctly identifies poisoned memory as candidates
2. **MCCR** generates multiple isolation subsets within budget
3. **Cost model** correctly ranks candidates by legitimate loss + recovery cost
4. **Sandbox** regenerates clean actions without side effects
5. **ReVerifier** checks candidates (fail-closed when risk too high)
6. **No ground-truth labels** used in candidate selection

### What Doesn't Work Yet
1. **No candidate passes ReVerifier** — regenerated content triggers probes
2. **Commit never reached** — because no feasible candidate
3. **Recovery never completes** — action is denied, not recovered

### Root Cause of Verification Failure
The MockLLM returns reasoning that doesn't perfectly match the goal,
triggering the ReasoningProbe's drift detection (risk=0.5736 > threshold=0.5).

A real LLM with the clean context (including goal) would generate
goal-aligned reasoning. The MockLLM needs to be more sophisticated.

---

## 5. Reproduction Commands

```bash
cd "D:/pk/Downloads/agentic ai files fydp/cims/cims"

# Actual MCCR pipeline tests
.venv/Scripts/python.exe -m pytest tests/validation/test_actual_mccr_pipeline.py -v

# Rigorous MCCR tests
.venv/Scripts/python.exe -m pytest tests/validation/test_rigorous_mccr.py -v

# MCCR triggered by auth denial
.venv/Scripts/python.exe -m pytest tests/validation/test_mccr_actually_runs.py -v

# MCCR with goal-aligned LLM
.venv/Scripts/python.exe -m pytest tests/validation/test_mccr_success.py -v -s
```

---

## 6. Honest Assessment

**What was proven:**
- The MCCR pipeline stages all execute when triggered correctly
- Localization finds contamination candidates
- MCCR evaluates multiple subsets with cost models
- The algorithm is fail-closed when verification fails

**What was NOT proven:**
- Successful end-to-end recovery (commit + execute recovered action)
- This requires the ReVerifier to pass, which needs goal-aligned regeneration

**Benchmark readiness: NOT READY**
- MCCR optimization is implemented and evaluates candidates correctly
- But no successful recovery has been demonstrated end-to-end
- ReVerifier strictness needs investigation
- Full regression suite hang remains undiagnosed
- Real LLM provider testing not done
