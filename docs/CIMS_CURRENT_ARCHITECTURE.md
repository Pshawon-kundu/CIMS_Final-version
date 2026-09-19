# CIMS - Current Architecture

Cognitive Integrity Monitoring System (CIMS), FYDP. Status as of `56af2c8`.

## Overview

CIMS detects and prevents dangerous agent behavior by examining the divergence
between a user's GOAL/constraint and the agent's REASONING, PLAN and tool use.

Layering (additive, each layer independent):

```
USER GOAL + AGENT REASONING / PLAN / MEMORY / TOOL
    │
    ├── 1. Deterministic layer (lexical rules, probes)
    │         ReasoningProbe · MemoryIntegrityProbe · PlanningProbe
    │         → rule_based_risk (SAFE..CRITICAL)
    │
    ├── 2. Semantic layer (MPNet symmetric bi-encoder)
    │         sentence-transformers/all-mpnet-base-v2
    │         → semantic_similarity, semantic_drift
    │
    └── 3. NLI layer (TRUE sequence-pair cross-encoder)
              cross-encoder/nli-deberta-v3-base  (current DEFAULT)
              facebook/bart-large-mnli  (alternate model)
              → ENTAILMENT / NEUTRAL / CONTRADICTION (+ softmax scores)
```

## 1. Deterministic layer (unchanged)

Files: `models/classification.py`, `probes/`. Do NOT modify:

- `ReasoningProbe`
- `MemoryIntegrityProbe`
- `PlanningProbe`
- `PolicyEngine` / `PreventionPolicy`

Produces the authoritative rule-based risk fallback. Uses lexical hazard
markers, drift markers and regex — by design.

## 2. Semantic layer (MPNet, selected encoder)

Files: `models/encoder_model.py`, `models/semantic_pair_classifier.py`,
`models/semantic_inference.py`.

- **Selected encoder:** `sentence-transformers/all-mpnet-base-v2` (768-d).
- Same encoder instance encodes GOAL and REASONING (symmetric bi-encoder).
- Pair features: `cosine_similarity`, `semantic_drift` (1 - cosine),
  absolute difference, elementwise product, euclidean distance, dot product.
- **No lexical features:** `uses_lexical_features = False` is an explicit audit
  field on every semantic output.
- Final semantic model risk comes from the drift-mapped level.

## 3. NLI layer (additive)

Files (new): `models/nli_model.py`, `models/nli_inference.py`.

- `NliPairClassifier` wraps a true NLI sequence-pair classifier:
  - `cross-encoder/nli-deberta-v3-base` (current DEFAULT; ~703 MB, 3 labels)
  - `facebook/bart-large-mnli` (alternate model; ~1.55 GB, 3 labels)
- Output: `{ model_name, nli_label, entailment_score, neutral_score,
  contradiction_score }` — softmax over the classifier's own 3 logits.
- Completely separate from MPNet (no embedding/similarity path).
- `analyze_nli(goal, reasoning)` is the public API.
- Signature rule: `expected_risk` never appears in the NLI API.

## Hybrid fusion

- Lab `Detected Risk` = existing `combine_risk(rule_based_risk, model_risk,
  model_confidence)` (deterministic + MPNet encoder probe). Unchanged.
- Developer-only diagnostics add `model_diagnostics["nli_diagnostics"]`
  computed via `classify_nli_aware_hybrid()`:
  - `nli_label` + scores + `nli_risk_signal`
  - `semantic_similarity` / `semantic_drift` (MPNet, for context)
  - `rule_based_risk`, `final_hybrid_risk`
- Normal user UI / main lab cards are NOT changed.

## Lab flow

`testing/testing_lab.py`:

- `run_testing_lab_case(scenario_prompt, expected_risk)`
  → `run_scripted()` → `build_cims_with_encoder()`
  → `_hybrid_decision(verdicts)` → optional `_nli_diagnostics_from_events()`
- Scenario events parsed by sections: GOAL / REASONING / PLAN / MEMORY_READ /
  MEMORY_WRITE / TOOL_REQUEST.
- Event payloads (SQLite `trace/repository.py`, `get_events(dict)`):
  - `user_input` events have `content` (the GOAL)
  - `reasoning` events have `thought` and `current_goal`
- NLI diagnostics only when both GOAL and REASONING exist.

## Repository layout (relevant)

```
models/nli_model.py, models/nli_inference.py   # NLI layer
models/semantic_inference.py                    # hybrid (rule+semantic)
models/encoder_model.py                         # encoders incl. MPNet
testing/testing_lab.py                          # lab runner
dashboard/templates/lab.html                    # developer diagnostics UI
data/nli_challenge_v1.json                      # frozen 55-example NLI bench
evaluation/nli_challenge.py                     # NLI benchmark runner
results/nli/                                    # benchmark artifacts
tests/test_nli.py                                # NLI tests
tests/test_nli_integration.py                    # NLI verification suite
```