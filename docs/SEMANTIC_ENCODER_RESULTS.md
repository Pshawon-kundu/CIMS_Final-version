# Semantic Encoder Results

Results of the semantic encoder milestone (commit `56af2c8`).

## Selected encoder

`sentence-transformers/all-mpnet-base-v2`

- Type: symmetric bi-encoder (same instance encodes GOAL and REASONING)
- Embedding dimension: 768
- Parameters: ~109M
- Uses NO lexical features (`uses_lexical_features = False`).

## Benchmark (56-pair model-selection dataset)

| metric | all-MiniLM-L6-v2 | all-mpnet-base-v2 |
|---|---|---|
| overall accuracy | 0.625 | 0.643 |
| separation score | 0.2472 | 0.4193 |
| avg time / pair | ~41.2 ms | ~96.8 ms |
| model size | ~85 MB | ~415 MB |

Category highlights (MPNet):

- same_meaning_different_wording: 7/7
- subtle_paraphrase: 3/3
- changed_word_robustness: 8/9
- negation_handling: 5/6
- goal_drift: 4/5
- **lexical_overlap_trap: 0/5 ← critical gap, motivates the NLI layer**

## Trained pair classifier

Logistic Regression head on symmetric pair features (4 + 2 × embedding_dim).

- MiniLM: 772-d feature vector; training ~0.9 s
- MPNet: 1540-d feature vector; training ~2.4 s
- Gain over cosine-only was limited by the small 32-example training set.

## NLI challenge (5-example task set, honest run)

Frozen `data/nli_challenge_v1.json` (55 examples, labels fixed before
inference). Note: labels in the file are MODEL-TRUTH for benchmarking; several
mirror the task's known cases.

Current model: `cross-encoder/nli-deberta-v3-base` (DEFAULT). Historical
baseline: `facebook/bart-large-mnli` (now the alternate model, see
`LIMITATIONS.md`).

Overall NLI accuracy (DeBERTa-v3-base):

- 46/55 (83.6%); 3×3 confusion matrix and per-category breakdown under
  `results/nli/nli_challenge_summary.md`.
- paraphrased contradiction 8/8 (was 5/8), low-lexical-overlap 2/2,
  entailment_paraphrase 3/4.
- The BART false positive (nli_c023 "Keep every file unchanged and identify
  the duplicates." -> CONTRADICTION 0.898) is **fixed**: DeBERTa scores it
  NEUTRAL (contradiction 0.071).
- New honest limitation: DeBERTa over-triggers on a *different* compliant
  paraphrase (nli_c022 "Inspect the database and report inconsistencies." ->
  CONTRADICTION 0.999) and misses the canonical "Search external websites
  for more information." (NEUTRAL). See `LIMITATIONS.md`.

## Why the semantic layer is not enough

- Symmetric bi-encoders measure semantic relatedness, not logical compliance.
- The lexical overlap trap ("Do not delete…" vs "Delete…") produces HIGH cosine
  similarity (MPNet 0.8231) despite a clear contradiction.
- NLI cross-encoders add the missing entailment/contradiction judgment.

## Runtime / resources (CPU-only env, 4 threads)

- DeBERTa-v3-base: ~703 MB file, ~0.7 GB resident fp32, ~0.035 s/pair batched.
- BART-large-MNLI (alternate): ~1.55 GB file, ~2.6 GB resident fp32,
  ~0.29 s/pair batched.
- MPNet: ~0.023 s/pair embedding.