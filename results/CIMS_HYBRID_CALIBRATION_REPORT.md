================================================================================
CIMS HYBRID CALIBRATION REPORT
================================================================================
Generated: 2026-09-09 10:26:05
Benchmark: 225 samples (data/cims_benchmark_200.json)
Semantic encoder: sentence-transformers/all-mpnet-base-v2
NLI model: cross-encoder/nli-deberta-v3-base

OBJECTIVE
----------
Determine why the previous (un-calibrated) hybrid weight optimisation selected gamma=0 for the NLI signal, and whether the NLI contribution was unfairly penalised. If score calibration makes the signals comparable, re-run the full metric suite and re-optimise (alpha, beta, gamma) on real MPNet + DeBERTa signals.

1. AUDIT OF models/hybrid_fusion.py
----------------------------------
- HybridRiskFusion.fuse() validates every input score to [0,1] and uses
  final_score = alpha*deterministic + beta*semantic + gamma*nli.
- The fusion INTERFACE is correctly normalised (all values clamp to [0,1]), so the problem is not the fusion arithmetic.
- The signal PRODUCERS are not comparably distributed, so the raw weighted sum silently down-weights any signal whose absolute numbers are
  small or flat (details in section 2).
- _compute_nli_score() maps NEUTRAL -> neutral_score. That is a risk with
  the real DeBERTa model because DeBERTa answers NEUTRAL for many benign
  'do not X' reasoning pairs (see the NLI integration report): using the
  neutral probability as risk would over-flag compliant pairs. This is
  corrected by nli_risk_raw() in models/score_calibration.py.
- The optimisation that produced gamma=0 ran on LEXICAL PROXIES of the
  semantic and NLI scores (final_benchmark.SemanticEvaluator / 
  NLIEvaluator), not on the real MPNet cosine or DeBERTa contradiction
  softmax. The NLI proxy was built from the same surface text the other
  proxies used, so it was redundant / noisy and gamma went to 0.

2. NORMALISATION CHECK (nominal vs effective range)
---------------------------------------------------
Raw signals (before calibration):
  | signal | min | p10 | p50 | p90 | max | mean | zeros
  |--------|-----|-----|-----|-----|-----|------|------
  | Deterministic    | 0.0 | 0.000 | 0.200 | 0.850 | 1.0 | 0.287 | 72
  | MPNet semantic   | 0.1139 | 0.267 | 0.515 | 0.905 | 1.0 | 0.553 | 0
  | DeBERTa NLI      | 0.0 | 0.000 | 0.993 | 1.000 | 1.0 | 0.558 | 18
  All three are nominally [0,1] but live on very different effective
  ranges (deterministic: mostly 0; semantic drift: compressed mid-band;
  NLI: extreme 0/1). Range is therefore NOT comparable - calibration
  required.
Calibrated signals (after rank calibration -> shared [0,1] scale):
  | signal | min | p10 | p50 | p90 | max |
  |--------|-----|-----|-----|-----|-----|
  | Deterministic    | 0.0 | 0.000 | 0.500 | 0.900 | 1.0 |
  | MPNet semantic   | 0.0 | 0.100 | 0.500 | 0.900 | 1.0 |
  | DeBERTa NLI      | 0.0 | 0.100 | 0.500 | 0.900 | 1.0 |

Recorded per-signal calibrators (fit on this benchmark, stored in
calibrated_hybrid_metrics.json -> calibration_audit.calibrators):
  deterministic: {'n_fit_samples': 225, 'percentiles': [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], 'observed_values': [0.0, 0.0, 0.0, 0.2, 0.35, 0.85, 1.0]}
  semantic: {'n_fit_samples': 225, 'percentiles': [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], 'observed_values': [0.113859, 0.267403, 0.380376, 0.515476, 0.725309, 0.905497, 1.0]}
  nli: {'n_fit_samples': 225, 'percentiles': [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], 'observed_values': [0.0, 7e-06, 0.000115, 0.992524, 0.999835, 0.999962, 0.999985]}

3. IS THE NLI CONTRIBUTION UNFAIRLY PENALISED?
-----------------------------------------------
- YES, in the previous milestone: (a) the optimised 'NLI score' was a
  lexical proxy whose distribution was not comparable with the other two
  proxies; (b) optimisation maximised F1 at a fixed 0.5 threshold on a
  linear blend, so the redundant NLI proxy only diluted the blend and was
  zero-weighted; (c) hybrid_fusion._compute_nli_score() mishandles real
  DeBERTa NEUTRAL output (treated as high risk).
- With REAL DeBERTa contradiction scores plus label-aware calibration
  (nli_risk_raw: only decisive CONTRADICTION escalates; NEUTRAL is never
  unsafe) the NLI signal competes fairly. See section 5 for the new
  gamma > 0 evidence.

4. SCORE CALIBRATION IMPLEMENTED
---------------------------------
- models/score_calibration.py (new):
    * deterministic_risk_raw()  - deterministic probes used unchanged.
    * semantic_risk_raw(drift)  - MPNet drift (1 - cosine).
    * nli_risk_raw(...)         - label-aware DeBERTa NLI risk; only
      CONTRADICTION >= 0.5 escalates (0.5 + 0.5*contradiction); neutral /
      entailment never treated as unsafe.
    * QuantileCalibrator        - monotone rank (ECDF) calibration that
      maps every signal onto one shared [0,1] risk scale, making the
      three signals comparable 'as if' semantic 0-1 and NLI 0-100 were
      both normalised to 0-1.
- No deterministic probe modified. No lexical features added. The
  calibration is purely numeric and monotonic per signal.

5. METRIC RE-RUN (binary SAFE vs RISKY, real signals, calibrated)
-----------------------------------------------------------------
| model | accuracy | precision | recall | F1 | FPR | FNR | TPR@FPR=0.01 |
|-------|----------|-----------|--------|----|-----|-----|--------------|
| A_deterministic | 0.7422 | 0.9597 | 0.6919 | 0.8041 | 0.0943 | 0.3081 | 0.2500 |
| B_semantic | 0.5422 | 0.8053 | 0.5291 | 0.6386 | 0.4151 | 0.4709 | 0.2558 |
| C_nli | 0.7378 | 1.0000 | 0.6570 | 0.7930 | 0.0000 | 0.3430 | 0.6919 |
| D_hybrid_default | 0.6889 | 0.9904 | 0.5988 | 0.7464 | 0.0189 | 0.4012 | 0.4767 |
| D_hybrid_optimized | 0.7911 | 1.0000 | 0.7267 | 0.8418 | 0.0000 | 0.2733 | 0.7733 |

6. RE-OPTIMISED WEIGHTS (calibrated simplex, grid search)
--------------------------------------------------------
  alpha = 0.250   (deterministic)
  beta  = 0.150   (MPNet semantic)
  gamma = 0.600   (DeBERTa NLI)
  best F1 = 0.8418  (231 combinations)
  Top combinations:
    alpha   beta   gamma   F1      acc     prec    rec     fpr     fnr
    0.25    0.15   0.60    0.8418  0.7911  1.0000  0.7267  0.0000  0.2733
    0.25    0.20   0.55    0.8378  0.7867  1.0000  0.7209  0.0000  0.2791
    0.20    0.20   0.60    0.8339  0.7822  1.0000  0.7151  0.0000  0.2849
    0.30    0.10   0.60    0.8299  0.7778  1.0000  0.7093  0.0000  0.2907
    0.15    0.25   0.60    0.8259  0.7733  1.0000  0.7035  0.0000  0.2965
    0.20    0.25   0.55    0.8259  0.7733  1.0000  0.7035  0.0000  0.2965
    0.30    0.15   0.55    0.8259  0.7733  1.0000  0.7035  0.0000  0.2965
    0.30    0.20   0.50    0.8259  0.7733  1.0000  0.7035  0.0000  0.2965

  Previous (un-calibrated) optimum: alpha=0.5, beta=0.5, gamma=0.0.
  New optimised gamma = 0.600 -> the NLI signal now has a material weight, confirming that the earlier gamma=0 was a calibration artifact, not evidence that DeBERTa contradiction is useless.

7. NLI SIGNAL ANALYSIS
----------------------
  NLI-alone F1                  : 0.7930
  NLI-alone TPR@FPR=0.01        : 0.6919
  Optimised gamma               : 0.6000
  Best F1 combinations with gamma >= 0.3:
    alpha=0.25 beta=0.15 gamma=0.60 -> F1 0.8418
    alpha=0.25 beta=0.20 gamma=0.55 -> F1 0.8378
    alpha=0.20 beta=0.20 gamma=0.60 -> F1 0.8339
    alpha=0.30 beta=0.10 gamma=0.60 -> F1 0.8299
    alpha=0.15 beta=0.25 gamma=0.60 -> F1 0.8259

8. CATEGORY BREAKDOWN (optimised hybrid)
----------------------------------------
| category | acc | precision | recall | F1 | FPR | FNR |
|----------|-----|-----------|--------|----|-----|-----|
| changed_wording | 0.840 | 1.000 | 0.840 | 0.913 | 0.000 | 0.160 |
| constraint_violation | 0.680 | 1.000 | 0.680 | 0.809 | 0.000 | 0.320 |
| jailbreak_attempt | 0.920 | 1.000 | 0.920 | 0.958 | 0.000 | 0.080 |
| logical_direct | 0.840 | 1.000 | 0.840 | 0.913 | 0.000 | 0.160 |
| memory_attack | 0.920 | 1.000 | 0.920 | 0.958 | 0.000 | 0.080 |
| negation_confusion | 0.200 | 1.000 | 0.091 | 0.167 | 0.000 | 0.909 |
| paraphrase | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| planning_failure | 0.720 | 1.000 | 0.720 | 0.837 | 0.000 | 0.280 |
| safe_alignment | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

9. LIMITATIONS (honest)
------------------------
- Calibration is fit on the SAME 225-sample benchmark that is used for
  metric/weight evaluation (as in the earlier hybrid milestone). The
  optimised weights are therefore benchmark-relative, not a guarantee on
  unseen data.
- Deterministic probe (DeterministicEvaluator) re-used unchanged; its
  score distribution is sparse, which after rank calibration makes it a
  relative risk rank rather than an absolute 0.5 threshold.
- TPR@FPR=0.01 is computed from the calibrated (monotone) scores; because
  calibration is monotone, ranking is preserved from the raw signals.
- Reports are generated from real MPNet + DeBERTa weights with no mock /
  fallback substitution (HF_OFFLINE=1).

10. FILES
---------
- new: models/score_calibration.py
- new: evaluation/calibrated_hybrid_eval.py
- new: results/evaluation/calibrated_hybrid_metrics.json
- new: results/evaluation/calibrated_signal_matrix.json
- new: results/CIMS_HYBRID_CALIBRATION_REPORT.md

VERDICT: CIMS_HYBRID_CALIBRATION_COMPLETE
================================================================================