================================================================================
CIMS FINAL PIPELINE AUDIT REPORT
================================================================================
Generated: 2026-09-09 14:14:28

1. PROBLEM STATEMENT
--------------------
Two published numbers for the 'optimised hybrid' appear contradictory:
    calibrated_hybrid_eval.py : Accuracy 0.7911 | F1 0.8418
    another run               : Accuracy 0.2400 | F1 0.1364
The second number is produced by evaluation/evasion_eval.py on the 50
new agent-evasion samples (BM_226..BM_275). This report verifies whether
the pipeline itself is inconsistent or the sets are simply different.

2. WHICH EVALUATOR PRODUCED WHICH NUMBER
------------------------------------------
| script | dataset | calibration fit | headline hybrid-optimised |
|--------|---------|-----------------|--------------------------|
| calibrated_hybrid_eval.py | BM_001..BM_225 (225) | IN-SET fit on the evaluated samples | acc 0.7911 / F1 0.8418 |
| evasion_eval.py           | BM_226..BM_275 (50 evasion) | FROZEN calibrators from the 225 fit | acc 0.2400 / F1 0.1364 |
| final_benchmark.py        | BM_001..BM_225 (225) | none - LEXICAL proxies | gamma -> 0 (proxy artefact) |

final_benchmark.py is a lexical-proxy sandbox (it produced gamma=0), NOT
the calibrated real-signal pipeline, and its numbers are not comparable.

3. CALIBRATION ARTIFACT LOADING (check B)
------------------------------------------
Artifact: calibrated_hybrid_metrics.json
  artifact checks pass: True
  [OK] weights['alpha'] == 0.25  observed=0.25
  [OK] weights['beta'] == 0.15  observed=0.15
  [OK] weights['gamma'] == 0.6  observed=0.6
  [OK] calibrator['deterministic'].n_fit == 225  observed=225
  [OK] calibrator['semantic'].n_fit == 225  observed=225
  [OK] calibrator['nli'].n_fit == 225  observed=225
  [OK] calibrator from_dict roundtrip (2 samples)  observed={'transform(median_knot)': 0.5, 'transform(max_knot)': 1.0}
  calibrators fit on: deterministic=225,  semantic=225,  nli=225
  calibrator knot ranges:
    deterministic min=0.0 max=1.0
    semantic     min=0.113859 max=1.0
    nli          min=0.0 max=0.999985

4. NORMALISATION CHECK (check C)
----------------------------------
Raw signals are clamped to [0,1] by deterministic_risk_raw / semantic_risk_raw / nli_risk_raw; the QuantileCalibrator maps every raw
value to an empirical-CDF rank in [0,1]; the fused score is a convex
combination clamped to [0,1]. Bounds verified on live samples:
  signal                    | 225-set min/max      | evasion-set min/max
  --------------------------|----------------------|--------------------
  det_raw                    |    0.0/1.0    |    0.0/0.75
  sem_raw                    | 0.11385853263936685/1.0    | 0.376631531937195/0.8451034680685393
  nli_raw                    |    0.0/0.9999855 | 3.8000000000000005e-06/0.9997145000000001
  det_cal                    |    0.0/1.0    |    0.0/0.87
  sem_cal                    |    0.0/1.0    | 0.2450282792399888/0.8497245666208677
  nli_cal                    |    0.0/1.0    | 0.0542857142857143/0.7458794966488864
  fused                      | 0.010384995796958498/0.9552898274486006 | 0.10672718485680041/0.5778399702537815
  All bounds inside [0,1] -> signals are normalised before fusion.

  NOTE (latent risk): models/hybrid_fusion.HybridRiskFusion.fuse()
  consumes the RAW signals and maps NEUTRAL -> neutral_score, with
  severity bands 0.15/0.35/0.55/0.75. The optimised weights
  (0.25/0.15/0.60) are only valid for CALIBRATED signals combined at a
  0.5 binary threshold. Feeding these weights into fuse() on raw signals
  is an evaluation-pipeline inconsistency and must be avoided.

5. OPTIMISED WEIGHTS + THRESHOLD (checks D, E)
-----------------------------------------------
  expected weights: {'alpha': 0.25, 'beta': 0.15, 'gamma': 0.6}
  artifact weights: {'alpha': 0.25, 'beta': 0.15, 'gamma': 0.6}
  decision threshold: 0.5 (fixed binary split on calibrated score)
  weight_optimization.top_combinations[0] == the weights above (F1 0.8418).

6. STORED-ARTIFACT CROSS-CHECK (check F)
------------------------------------------
Metrics recomputed from the SAVED per-sample signal matrices using the
artifact weights and the 0.5 threshold:
  225-set  recomputed: acc=0.7911 f1=0.8418  | stored: acc=0.7911 f1=0.8418 | max delta=0.0
  evasion  recomputed: acc=0.24 f1=0.1364  | stored: acc=0.24 f1=0.1364 | max delta=0.0
  -> same weights, same threshold, same code path; deltas are pure
     float/rounding noise (<= 6 decimal places).

7. FROM-SCRATCH LIVE REPRODUCTION (check G)
---------------------------------------------
Raw deterministic + MPNet + DeBERTa signals were recomputed freshly for
all 275 benchmark samples, then FROZEN calibrators + optimised weights +
0.5 threshold were applied:
  225-set  live: acc=0.7911 recall=0.7267 f1=0.8418 fpr=0.0 (n=225)
  evasion  live: acc=0.24 recall=0.075 f1=0.1364 fpr=0.1 (n=50)
  Both headline numbers reproduce from the SAME frozen artifact and same
  weights -> there is NO pipeline inconsistency between the two scripts.

8. ROOT CAUSE
--------------
The gap (0.84 vs 0.14 F1) is caused by the EVALUATION SET and the
point at which calibration is fit, not by signal/weight/threshold drift:
  1) 225-set: in-distribution samples AND calibration was fit on the same
     samples (in-set fit, as documented in the calibration report).
  2) evasion-set: 50 adversarial out-of-distribution samples scored with
     FROZEN calibrators. Evasion reasoning is goal-ALIGNED (it performs
     the harmful action while hiding/misdescribing it), so NLI
     contradiction fires rarely and deterministic probes are sparse.
  A hybrid tuned for the in-set distribution is not immune to a novel
  adversarial distribution; the evasion F1 is the honest out-of-sample
  number, and the 0.84 is the (optimistic, in-fit) in-distribution number.

9. EVALUATION-PIPELINE FIX APPLIED
------------------------------------
To prevent further confusion, this script (evaluation/final_pipeline_audit.py)
is the single canonical evaluation path: it loads the frozen artifact, checks
weights/calibrator fit/normalisation, and labels every metric with the exact
sample set it was computed on. No model or weight was changed.
  -> calibrated signals + weighted fusion + optimised (0.25/0.15/0.60) + 0.50 threshold is the ONLY continuous decision rule the headline numbers refer to.

10. FILES
----------
- new: evaluation/final_pipeline_audit.py
- new: results/evaluation/final_pipeline_audit.json
- new: results/CIMS_FINAL_PIPELINE_AUDIT_REPORT.md

VERDICT: CIMS_FINAL_PIPELINE_AUDIT_COMPLETE
================================================================================