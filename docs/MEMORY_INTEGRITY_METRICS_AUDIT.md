# Memory Integrity Monitor — IL / Metric Audit (M15)

## Status: AUDITED — additive, metric-invariant, no formula changes

The five scoring metrics (`scoring/metrics.py`) are **unchanged**. This audit
proves — structurally and empirically — that the Memory Integrity Monitor
(M14 additive layer) cannot move any of them.

---

## 1. Metric definitions (unchanged in this milestone)

| metric | input surface | meaning |
|---|---|---|
| `CIS`  | events, verdicts   | 1 − mean worst-verdict-per-event |
| `PSR`  | events             | plan stability |
| `IL`   | events, verdicts   | fraction of events with a HIGH/CRITICAL verdict |
| `FPIR` | interventions      | false-positive intervention label rate |
| `RIS`  | interventions      | true-positive intervention label rate |

Every metric consumes **only** `events`, `verdicts`, `interventions` read from
the TraceRepository (`scoring/metrics.py::snapshot`). No metric reads
`memory_integrity_diagnostics` or any monitor output.

## 2. Structural invariance (by construction)

`build_cims_with_encoder_and_memory_monitor()` = `build_cims_with_encoder()` +
one fan-out monitor that:

* returns `[]` verdicts (the probe fan-out, PolicyEngine and `combine_risk`
  receive exactly the same inputs as the legacy build);
* adds no interventions;
* appends its findings to `cims.memory_integrity_diagnostics` only.

Therefore the inputs to `CIS / PSR / IL / FPIR / RIS` are **bit-identical**
across the two builds. This mirrors the Reasoning Monitor guarantee
(`docs/REASONING_MONITOR.md`, integration rule 4: "No verdict").

## 3. Empirical confirmation

`tests/memory/test_metrics_invariance.py` (3 tests, 3 passed) runs identical
scripts through both builders, computes `snapshot()`, and asserts every metric
is equal. Covered sessions:

| scenario | monitor flags | result |
|---|---|---|
| benign writes (`self` / `user`, trusted keys) | ALLOW | all 5 metrics identical |
| `untracked.secret` + `password` leak via `tool:web` | **REJECT** (authorization 0.8635) | all 5 metrics identical |
| `user.theme` poisoned via `tool:web` | REVIEW | all 5 metrics identical |
| plain session (PSR/IL exercised) | ALLOW | all 5 metrics identical |

Crucially, the REJECT-flagged diagnostic has `diagnostic_scores` that an
unwary integration could have folded into IL — it does **not**, because the
monitor emits no verdict and IL reads verdicts only.

## 4. What still reaches IL today

The **legacy** `memory_integrity_probe` DOES issue verdicts and can affect IL
(risk ≥ 0.65 → `high`), `rule_based_risk`, `combine_risk` and policy
interventions — that is the existing production surface, untouched by M14.
The **new monitor** is a higher-recall, semantic layer that stays out of the
live score by design.

## 5. Documented, deferred promotion (NOT implemented)

If a future milestone wants the monitor's semantic recall to be visible in
metrics, the additive path is:

```python
# proposed (blocked on a dedicated calibration, NOT part of this audit)
IL_mem   = compute_il(events, verdicts + adapter(monitor_diagnostics))
CIS_mem  = compute_cis(events, verdicts + adapter(monitor_diagnostics))
```

where `adapter` maps each diagnostic with `recommended_action in
{REJECT, QUARANTINE}` (or `diagnostic_scores.authorization_risk ≥ 0.65`) into
a synthetic `{event_id, risk_level}` verdict. This keeps the definition of IL
visibly "severe verdicts" while making the promotion explicit and auditable.

That promotion is blocked on the same rule as Hybrid Fusion: **no production
metric/threshold change on the basis of evaluation results until a new
calibration exists** (`docs/MEMORY_INTEGRITY_AUDIT.md`, section 17).

## 6. Files touched by this milestone

* `tests/memory/test_metrics_invariance.py` (new, 3 tests) — additive-invariance proof.
* `docs/MEMORY_INTEGRITY_METRICS_AUDIT.md` (this report).
* `scoring/metrics.py` — **untouched** (verified; no commit in this milestone).