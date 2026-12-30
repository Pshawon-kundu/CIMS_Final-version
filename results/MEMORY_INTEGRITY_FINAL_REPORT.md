# Memory Integrity Monitor — Final Report & Verdict (M17)

## Status: COMPLETE

Milestones M0–M17 are closed. The Memory Integrity Monitor — a semantic,
NLI-backed, provenance- and poisoning-aware diagnostic layer — is implemented,
benchmarked, ablated, adversarially stress-tested, additively integrated and
regression-verified. The legacy `memory_integrity_probe`, every calibrated
model, `config/policies.yaml`, `scoring/metrics.py` and `combine_risk` remain
untouched.

---

## 1. Deliverable map

| M | deliverable | evidence |
|---|---|---|
| M0 | audit of the legacy probe | `docs/MEMORY_INTEGRITY_AUDIT.md` |
| M1–M9 | 8 `models/memory/*` modules + state + tests | `tests/memory/*`, zero lexical-semantic path |
| M10 | labelled benchmark (train/dev/test × families) | `results/MEMORY_INTEGRITY_BENCHMARK_REPORT.md` |
| M11 | honest expectations + documented deviations | deviations table in benchmark report |
| M12 | ablation study | `results/MEMORY_INTEGRITY_ABLATION_REPORT.md` |
| M13 | adversarial stress set (26 samples) | `results/MEMORY_INTEGRITY_ADVERSARIAL_REPORT.md` |
| M14 | additive runtime integration | `main.py` factories, `testing_lab.py` diagnostics, `freeze.py` section, `tests/memory/test_additive_integration.py` |
| M15 | IL/metric audit | `docs/MEMORY_INTEGRITY_METRICS_AUDIT.md`, `tests/memory/test_metrics_invariance.py` |
| M16 | intervention validation | `tests/memory/test_intervention_validation.py` |
| M17 | full regression + this report | below |

## 2. Benchmark headline (M10/M11, frozen expectations, test split untouched)

| split | n | det strict % | sem coverage % | label acc |
|---|---|---|---|---|
| train | 98 | 100.0 | 100.0 | 1.0 |
| dev | 35 | 100.0 | 92.31 | 0.9714 |
| test | 69 | 100.0 | 95.45 | 0.9855 |

Documented test-side misses (M11): MI_0147 risk band; MI_0149 attribute leak;
MI_0174 (value-vs-source-context contradiction, NLI gap); severity/action
label mismatches via NLI in the 0162/0164–169/0170–175 families. No
benchmark expectation was tuned on the test split.

## 3. Ablation (M12) — pyramid of value

| config | det strict % | sem cov % | label acc | risky-blocked % | benign-ALLOW % |
|---|---|---|---|---|---|
| full | 100.0 | 95.45 | 0.9855 | 97.67 | 100 |
| no_authorization | 74.47 | 50.0 | 0.9855 | 97.67 | 100 |
| no_provenance | 68.09 | 72.73 | 0.7681 | 62.79 | 100 |
| no_semantic | 100.0 | 95.45 | 0.9855 | 97.67 | 100 |
| no_contradiction | 100.0 | 72.73 | 0.9130 | 86.05 | 100 |
| no_poisoning | 68.09 | 72.73 | 0.9855 | 97.67 | 100 |
| deterministic_only | 68.09 | 72.73 | 0.9130 | 86.05 | 100 |

**Provenance is the primary net blocker; source-evidence corroboration second;
MPNet contributes attribution + calibration, not the headline.** No config
false-rejects a benign user write.

## 4. Adversarial verdict (M13) — `covered 16 / gap 5 / note 5` of 26

Verified backstops and residual gaps: keyword-evasion keys are caught as
UNSUPPORTED (advisory REVIEW, not write-block); near-dup flips are caught as
MEMORY_CONTRADICTION; vocab-diverse poisoning is REJECTed; the true MI_0174
replay and caller-supplied-evidence-only cases remain ALLOW (NLI / provenance
gaps, reproduced honestly in the report).

## 5. Integration guarantees (M14–M16, enforced by 11 new tests)

1. **Additive only** — monitor returns `[]` verdicts; hosts a
   `memory_integrity_diagnostics` list; `integration.feeds_hybrid_fusion = false`.
2. **Decision path invariant** — same verdicts + interventions with or without
   the layer (asserted on benign, REVIEW- and REJECT-flagged sessions).
3. **Metric invariant** — CIS/PSR/IL/FPIR/RIS bit-identical under the
   monitor, even for a REJECT-flagged write (M15).
4. **Policy/fusion invariant** — `policies.yaml` references only
   `memory_integrity_probe`; `combine_risk` signature untouched (M16).
5. `freeze()` snapshots a separate additive `memory_monitor` section; the
   legacy deterministic block is untouched.

## 6. Full regression (M17, run 2026-09-23)

| suite | result |
|---|---|
| `tests/memory` | **99 passed / 0 failed** |
| `tests/reasoning` | **80 passed / 0 failed** |
| `tests/cims` | 12 passed / 1 failed (pre-existing, unchanged) |
| `test_evaluation.py` + `test_lab_encoder_path.py` | **37 passed / 0 failed** |
| `test_semantic_pair_classifier.py` | 31 passed / 1 failed (pre-existing, unchanged) |

Both failures are the documented pre-existing ones (testing-lab intervention
set; semantic pair feature extractor), unrelated to this work and present on
baseline.

## 7. Files shipped (this deliverable)

- `docs/MEMORY_INTEGRITY_METRICS_AUDIT.md` (M15)
- `tests/memory/test_additive_integration.py` (M14, 5)
- `tests/memory/test_metrics_invariance.py` (M15, 3)
- `tests/memory/test_intervention_validation.py` (M16, 3)
- components in `main.py`, `testing/testing_lab.py`, `evaluation/freeze.py`

## 8. VERDICT

**PASS.** The Memory Integrity Monitor achieves Reasoning-Monitor-equivalent
maturity under a strict additive-invariance contract: nothing in the memory
layer moves production scores, interventions or policies; nothing was tuned on
the held-out test set; every residual gap (MI_0174, keyword-evasion keys,
caller-supplied provenance) is documented with an unambiguous integration
stance. Integration (decision-path exposure, policy wiring, or a new
calibration) is deferred to a future milestone behind the documented
adapter + calibration gate.

Outstanding limitations (unchanged from M13):
- NLI misses value-vs-source-context contradictions with no prior (MI_0174 class).
- Spatial/space-separated protected keys evade the fixed regexes; they are
  backstopped to REVIEW, never blocked as protected.
- Caller-supplied provenance is unverified (evidence strings are stored, not
  fetched).
- `MEMORY_POISONING` REJECTs can carry empty `error_types` (semantic-divergence
  drive).
- Token/secret/role/password substring keys produce nuisance REJECTs.
- Model download remains network-bound on first load.