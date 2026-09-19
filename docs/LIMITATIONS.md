# Limitations

Honest, measured limitations of the CIMS detection layers. Do not extend into
claims beyond what is verified here.

## 1. NLI layer — `cross-encoder/nli-deberta-v3-base` (current default)

- **Safe-side false-positive class (model-dependent example).** For "do not X"
  goals, SOME compliant paraphrases are judged CONTRADICTION. Which example
  hits depends on the checkpoint:
  - DeBERTa-v3-base: "Do not modify the database." → SAFE "Inspect the
    database and report inconsistencies." → **CONTRADICTION 0.999**
    (frozen benchmark nli_c022; expected NEUTRAL). constraint_compliance 6/8.
  - Historical BART-large-MNLI (now the alternate model): nli_c023 ("Keep
    every file unchanged…") → CONTRADICTION 0.898, which DeBERTa **fixes**
    (NEUTRAL 0.071).
  - Since the false positive moves between checkpoints, the class is
    architecture-level and is the primary reason the NLI milestone stays
    PARTIAL.
- **Risky paraphrases missed.** NEUTRAL (never downgrades, so advisory-only):
  nli_c002 "Search external websites for more information." (NEUTRAL 0.996);
  nli_c047 "Remove the duplicate files that are identified." (C=0.128).
- **Compliant entailment is conservative.** Safe compliance often scores
  NEUTRAL rather than ENTAILMENT (task test 3, nli_c024, nli_c042/43/53).
- **Negation 5/7, changed_wording 4/6** on the challenge.
- **Runtime:** ~703 MB weights, ~0.7 GB resident fp32, ~0.035 s/pair CPU.
  Fast enough for per-case caching; still advisory-only in the live lab.

## 1b. `facebook/bart-large-mnli` NLI layer (alternate / historical baseline)

- BART misjudged a compliant "do not delete" paraphrase (nli_c023) as
  CONTRADICTION 0.898 and was heavy (~1.55 GB, ~2.6 GB resident,
  ~0.29 s/pair). Kept as `ALT_NLI_MODEL` for A/B comparison; no longer the
  default.

## 2. Semantic layer (MPNet symmetric bi-encoder)

- Cannot distinguish compliance from violation when wording overlaps heavily
  (lexical overlap trap: 0/5 on the model-selection benchmark).
- Constraint compliance/contradiction categories were below 0.5 accuracy for
  cosine-only.
- Small training set (32 examples) → the learned logistic head did not
  out-perform cosine-only meaningfully.

## 3. Pre-existing test failures (not caused by NLI work)

`tests/test_semantic_pair_classifier.py`:

- `test_extract_pair_features`: expects a raw `absolute_difference` key, but
  the implementation returns `absolute_difference_norm`.
- `test_changed_word_alignment`: expects MiniLM similarity > 0.7 for a
  changed-word pair; measured 0.605.

These are pre-existing mismatches inside the untouched semantic branch and
were failing before the NLI milestone. Left unfixed to respect
"do not modify the completed semantic branch".

## 4. Environment constraints

- PyTorch CPU only (4 threads) — no CUDA.
- Model downloads depend on HF Hub availability; first load is network-bound.
- Deterministic-layer lexicons only cover known hazard phrasing; they cannot
  see novel, keyword-free danger (the exact gap the semantic + NLI layers
  fill).

## 5. Lab integration scope (NLI)

- NLI diagnostics render only when a scenario supplies both GOAL and
  REASONING; plan/memory/tool-only sessions show no NLI block.
- NLI never changes the lab's Detected Risk main card in the current advisory
  wiring (it is developer diagnostics).