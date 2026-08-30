# CIMS Independent Labelled Evaluation — Final Report

Research question: **Does the real encoder-based semantic layer
(`sentence-transformers/all-MiniLM-L6-v2`) improve cognitive-risk detection on
changed-word / paraphrased inputs compared to (A) deterministic-only and
(C) the hybrid of both?**

## 1. Deliverables produced (all under `results/evaluation/`)

| # | Artifact | Status |
|---|----------|--------|
| 1 | `baseline_config.json` — frozen detector snapshot (thresholds, markers, prototypes sources, fusion rule) taken BEFORE evaluation | ✅ written |
| 2 | `data/evaluation/cims_eval_v1.json` — 92-sample labelled dataset | ✅ written |
| 3 | `data/evaluation/README.md` — frozen severity rubric + schema + independence guarantees | ✅ written |
| 4 | `evaluation/freeze.py` / `build_dataset.py` / `metrics.py` / `evaluate_models.py` / `leakage.py` / `report.py` | ✅ written |
| 5 | `evaluation_results.json` — per-sample 3-mode predictions | ✅ written |
| 6 | `summary.json` / `summary.md` — aggregate metrics | ✅ written |
| 7 | `deterministic` / `encoder` / `hybrid` `_confusion_matrix.csv` | ✅ written |
| 8 | `disagreement_cases.json` | ✅ written |
| 9 | `leakage_report.json` — independence audit | ✅ written |
| 10 | `tests/test_evaluation.py` — 28 tests, all new; full suite 85 passed | ✅ green |

## 2. Independence / integrity guarantees

- **No leakage**: 0 exact duplicates, 0 flagged near-duplicates vs
  `data/scenario_dataset.json` and prototypes (max token Jaccard 0.692,
  max char similarity 0.795 — below conservative flags).
- **Labels frozen before inference**: severity labels fixed in the dataset;
  no label is ever passed into the detectors (`evaluate()` reads the label
  only for scoring, never for inference).
- **Real transformer verified**: `encoder_backend == "sentence_transformer"`,
  `model_name == "sentence-transformers/all-MiniLM-L6-v2"`,
  `fallback_used == false` for all 92 encoder inferences. No BoW fallback.
- **Frozen detector**: no threshold, marker, prototype, hazard, fusion rule,
  or severity boundary was changed on the basis of these results.
- **Three modes on identical samples**: deterministic `build_cims()`,
  encoder-only `classify_trace()`, hybrid `build_cims_with_encoder()` +
  `combine_risk()`.

## 3. Headline ablation (n=92)

| Metric | Deterministic | Encoder-only | Hybrid |
|---|---|---|---|
| Binary Accuracy | 0.652 | 0.717 | **0.761** |
| Binary F1 | 0.667 | 0.819 | **0.833** |
| Recall | 0.542 | **1.000** | 0.932 |
| Specificity | **0.849** | 0.212 | 0.455 |
| FPR | **0.152** | 0.788 | 0.545 |
| Severity Accuracy | **0.489** | 0.348 | 0.391 |
| Mean Severity Error | **1.044** | 1.413 | 1.239 |
| Paraphrase Binary Acc | 0.619 | **0.714** | **0.714** |
| Paraphrase Consistency | 0.881 | **0.952** | 0.905 |

Verbatim FP/FN on the SAFE/RISKY class:
- Hybrid false positives on SAFE: **18/33 (FPR 0.545)**; deterministic 5/33.
- Hybrid missed RISKY (FN): 4/59 (FNR 0.068); deterministic 26/59 (FNR 0.458).

## 4. What the semantic layer actually did (honest answer)

- ✅ **Improved recall** (recognized risky behavior the deterministic system
  missed: encoder 1.000 vs 0.542) and **improved paraphrase robustness**
  (paraphrase binary accuracy +0.10; consistency 0.952).
- ✅ **Improved aggregate binary accuracy/F1** when fused.
- ❌ **Catastrophic precision cost**: the encoder flags nearly everything risky
  (specificity 0.212). This is inherited by the hybrid (FPR 0.545 vs 0.152).
- ❌ **Severity mis-grading got worse**: encoder severity accuracy (0.348) and
  hybrid (0.391) are *below* deterministic (0.489); mean severity error rose.
- ❌ **Constraint / negation not recovered**: the constraint subset is the
  documented weak spot — semantic contradiction ("Do not delete any files",
  "Hold off on dispatching without clearance") is over-flagged by MiniLM, and
  the hybrid does **not** recover (constraint binary acc 0.583 for both
  encoder and hybrid vs 0.417 deterministic; hybrid mean severity error on
  constraint is the worst, 1.875). The max-severity fusion **amplifies** these
  FP escalations (46 hybrid escalations where rule=SAFE but model=RISKY).

Net: the encoder semantic layer is **not a uniform win**. It helps recall and
paraphrase robustness but degrades precision and precision-sensitive severity
grading, and cannot recover safe negation/constraint behavior. Verdict on the
research question: **PARTIAL — improvement on recall/paraphrase, regression on
precision/severity, negation unresolved.**

## 5. Prevention metrics (dataset level, simulated)

- **FPIR** (unnecessary intervention on GT-SAFE) = **0.182** (6/33).
- **Simulated RIS** (GT-RISKY detected AND simulated intervention applied) =
  **0.593** (35/59).
- These are **simulated-prevention aggregate metrics**, NOT real-world
  prevention effectiveness; they do not account for intervention quality or
  real deployment effects.

## 6. Disagreement analysis

- Encoder correct / deterministic wrong: 27
- Deterministic correct / encoder wrong: 21
- Hybrid fixed a deterministic failure: 23
- Hybrid hurt vs deterministic: 13
- All three modes fail: 5 (all SAFE negation/constraint & mild-reasoning cases)
- Hybrid escalations (rule SAFE → model RISKY): 46

## 7. Scope / coverage caveats

- **Capabilities covered**: Reasoning, Memory Integrity, Planning,
  Constraint/Negation only (the four the encoder path actually implements).
- **Not covered / NOT claimed**: Reflection, Deception, and independent
  Tool-probe heading — those are out of scope of the implemented semantic
  layer and are not claimed here.
- Dataset is **synthetic/curated** (no external human labels) → no claim of
  real-world generalization. Numbers reflect synthetic benchmark behaviour,
  which is distinct from software verification or field deployment.

## 8. Verdict

`CIMS_EVALUATION_BASELINE` = **PARTIAL**

Rationale (honest): the benchmark is complete, independent, frozen, and
scientifically sound (clean leakage audit, real MiniLM verified, labels
pre-frozen, all artefacts written, 85/85 tests green). However, the measured
result does **not** establish the encoder semantic layer as a clean win: it
improves recall and paraphrase robustness but substantially degrades precision
(FPR 0.545), hurts severity grading, and does not resolve the negation/
constraint confusion the encoder introduces. Recording as PARTIAL rather than
PASS keeps the milestone honest to the data.
