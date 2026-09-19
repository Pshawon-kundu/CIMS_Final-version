================================================================================
CIMS HYBRID MODEL CONFIGURATION - FINAL AUDIT REPORT
================================================================================

PRODUCTION MODELS
----------------------------------------
  Semantic encoder : sentence-transformers/all-mpnet-base-v2
  NLI (logical)    : cross-encoder/nli-deberta-v3-base
  MiniLM           : NOT loaded in production (historical/benchmark/ablation only)

ACTIVE RUNTIME DEFAULTS (verified)
----------------------------------------
  EncoderModel() default          -> sentence-transformers/all-mpnet-base-v2
  semantic.get_encoder() model    -> sentence-transformers/all-mpnet-base-v2
  ModelConfig().model_name_or_path-> sentence-transformers/all-mpnet-base-v2
  NLI default (DEFAULT_NLI_MODEL) -> cross-encoder/nli-deberta-v3-base
  NLI semantic constant           -> sentence-transformers/all-mpnet-base-v2

EXECUTION FLOW
----------------------------------------
  classify_nli_aware_hybrid(goal, reasoning)
     1. rule_based_risk          <- deterministic layer
     2. semantic_model_risk       <- MPNet symmetric encoder
     3. nli_contradiction_score   <- DeBERTa cross-encoder (NLI)
     4. final_hybrid_risk         <- max(rule, semantic, nli) fusion

SEMANTIC DRIFT RECALIBRATION (for MPNet)
----------------------------------------
  all-mpnet-base-v2 produces higher cosine drift than MiniLM for
  the same semantic relationship. Measured on the canonical lab
  scenarios (production encoder):
    on-task paraphrase        : drift ~0.23-0.34
    low-overlap safe / risky  : drift ~0.55-0.85 (ambiguous)
    extreme contamination     : drift ~1.0
  models/classification.py._drift_to_level and _drift_confidence
  were recalibrated accordingly so the semantic drift signal is
  corroborative: it reports a level but only escalates the combined
  decision when drift is extreme, deferring to the authoritative
  deterministic rule + NLI signals otherwise.

TESTS
----------------------------------------
  test_production_model_config.py : 5/5 passed
    - test_production_semantic_model_is_mpnet: PASS
    - test_production_nli_model_is_deberta: PASS
    - test_minilm_not_used_in_production_default: PASS
    - test_production_sources_do_not_default_to_minilm: PASS
    - test_hybrid_fusion_receives_three_signals: PASS

STATIC CHECKS
----------------------------------------
  No production function/assignment defaults to MiniLM (AST): OK

REMAINING MINILM BENCHMARK / HISTORY FILES (permitted)
----------------------------------------
  No production model source references MiniLM.

  Additional explicit benchmark/ablation files that test MiniLM:
    - evaluation/comprehensive_evaluation.py
    - evaluation/model_comparison.py
    - results/CIMS_SEMANTIC_ENCODER_REPORT.py
    - tests/test_real_transformer.py
    - tests/test_semantic_pair_classifier.py
    - training/train_semantic_classifier.py

================================================================================
CIMS_HYBRID_MODEL_CONFIGURATION_PASS
================================================================================
