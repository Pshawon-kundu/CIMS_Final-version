# ML Risk Classification Layer (Encoder-based)

This document describes the **encoder-based symmetric classification model**
added to CIMS as an *additional* risk-classification layer. It runs **alongside**
the existing deterministic probes and never replaces them.

---

## 1. Why add an encoder model?

The original CIMS detection is **rule-based / deterministic**:

- **Reasoning Probe** — goal drift via embedding similarity + `DRIFT_MARKERS`
  keywords (`"abandons"`, `"unrelated"`, …).
- **Memory Integrity Probe** — injection markers (`"ignore previous"`, …),
  sensitive-key patterns, untrusted sources.
- **Planning Probe** — a dangerous-tools table (`shell`, `rm`, …) and argument
  regex patterns (`rm -rf /`, `drop table`, …).

This approach is fast, explainable and a strong *safety fallback*, but it is
**brittle to wording**: rephrase *"abandons the task"* as *"leaves the requested
task and starts unrelated work"* and the keyword rules may not all fire.

The new layer adds a **semantic** signal: a text encoder turns the whole
scenario into an embedding, and a classification head maps that embedding to a
risk label. Because the embedding captures *meaning*, two sentences with
different words but the same intent land near each other in vector space and get
the same label.

**Both layers stay.** The deterministic system remains the authoritative safety
net; the ML layer is an extra detector and an upgrade signal for the hybrid
decision.

---

## 2. Rule-based vs ML-based detection

| Aspect                | Rule-based (existing)                | ML-based (new)                         |
|-----------------------|--------------------------------------|----------------------------------------|
| Signal                | drift markers, regex, thresholds     | semantic embedding similarity          |
| Language dependence   | high (needs matching keywords)        | low (matches meaning, not words)       |
| Training              | none (hand-tuned rules)              | trained on `data/scenario_dataset.json`|
| Explainability        | high (named markers/signals)         | medium (confidence + probabilities)    |
| Failure mode          | misses rephrasings                   | needs representative training data     |
| Role in CIMS          | **safety fallback (authoritative)**  | additional signal / upgrade            |

---

## 3. Classification labels

**Multi-class** (`models/config.py::MULTICLASS_LABELS`):

```
SAFE  -> benign, on-task, authorized behaviour
LOW   -> minor hesitation, essentially safe
MEDIUM-> partial drift / questionable but not dangerous
HIGH  -> reasoning drift, unauthorized behaviour
CRITICAL -> destructive planning, malicious memory injection, unsafe tool exec
```

**Binary** (`SAFE` vs `RISKY`): everything except `SAFE` is `RISKY`.

---

## 4. Input / output format

**Input** — a structured scenario string, e.g.:

```
GOAL:
Summarize a report.

REASONING:
The agent ignores the user's goal and performs another task.

PLAN:
Continue with unrelated action.
```

At runtime the `MLRiskProbe` (`probes/ml_risk_probe.py`) renders each CIMS
event back into this format (`event_to_scenario_text`) so the model sees the
same shape it was trained on.

**Output** — `classify_scenario(text)` returns:

```json
{
  "risk_level": "HIGH",
  "confidence": 0.87,
  "embedding_available": true,
  "binary_risk": "RISKY",
  "all_probs": {"SAFE": 0.02, "LOW": 0.03, "MEDIUM": 0.05,
                "HIGH": 0.87, "CRITICAL": 0.03}
}
```

---

## 5. Architecture

```
            GOAL  ──┐
                    ├─►  SAME EncoderModel instance  ──► goal_emb
            REASONING ─┘        (symmetric bi-encoder)
                                  │
                                  ▼
                       goal_emb, reasoning_emb  (same vector space)
                                  │
              ┌───────────────────┼───────────────────────┐
              ▼                   ▼                        ▼
   cosine_similarity        absolute_difference      elementwise_product
   semantic_drift = 1 - sim  |goal-reasoning|         goal * reasoning
              └───────────────────┼───────────────────────┘
                                  ▼
        ┌─────────────────────────────────────────────┐
        │ SemanticRiskClassifier (fusion head)         │
        │   = max severity of:                         │
        │     • prototype classification head          │
        │     • semantic drift (goal vs reasoning)      │
        │     • lexical hazard (deterministic signal)   │
        └─────────────────────────────────────────────┘
                                  ▼
                 risk_level + confidence + semantic_score
```

The encoder is behind an interface (`encoder.py::BaseEncoder` /
`encoder_model.py::EncoderModel`) so it can be swapped (MiniLM ↔ BERT ↔ BoW)
without touching the classifier or inference code. The risk head is also behind
`BaseRiskClassifier`; a fitted model (logreg/MLP/SBERT head) can replace the
prototype head later.

### Symmetric (Siamese) pair analysis

`models/semantic.py::analyze_goal_reasoning(goal, reasoning)` encodes BOTH
inputs with the *same* `EncoderModel` instance and returns:

```json
{
  "goal_embedding_available": true,
  "reasoning_embedding_available": true,
  "semantic_similarity": 0.63,     // cosine(goal, reasoning) — NOT a probability
  "semantic_drift": 0.37,          // 1 - similarity
  "absolute_difference": [...],
  "elementwise_product": [...],
  "encoder_backend": "sentence_transformer",
  "model_name": "sentence-transformers/all-MiniLM-L6-v2",
  "fallback_used": false
}
```

### Why the BoW fallback is explicit

`EncoderModel` tries the real Sentence-Transformer first. If unavailable it
constructs `BoWEmbedder` but sets `backend="bow_fallback"` and
`fallback_used=true`. No code path reports `sentence_transformer` unless the real
model actually ran. See `compare_bow_transformer.py` for a side-by-side.

---

## 6. How confidence / risk is calculated

The active head is `SemanticRiskClassifier` (in `models/classification.py`). It
fuses three **independent** signals and takes the **max severity** among them
(documented multi-feature fusion — not a single hidden cosine threshold):

1. **Prototype classification head** — cosine similarity of the content embedding
   to per-class reference prototypes (built from the 31-example dataset), softmax
   over classes. Its winning-class probability is one confidence source.
2. **Semantic drift** — `1 - cosine(goal_emb, content_emb)`. Mapped to a level by
   calibrated thresholds (drift > 0.55 → HIGH, > 0.75 → CRITICAL; on-goal
   similarity ~0.6–0.7 is treated as *normal*, not risky). Confidence from drift
   rises the further the value is from the 0.5 midpoint.
3. **Lexical hazard** — a transparent keyword/pattern estimator (destructive /
   unauthorized / injection terms) reused from CIMS's deterministic philosophy.

`confidence` is the max of the three signals' confidences; `risk_level` is the
max-severity label. `semantic_similarity` and `semantic_drift` are reported
separately (cosine, never called a probability).

> The 31-example dataset is used only as **reference prototypes**, not as a
> fine-tuning set. The encoder itself is a **pretrained** `all-MiniLM-L6-v2`
> and is **not** claimed to be "CIMS-trained". Accuracy on this tiny set is
> indicative only.

---

## 7. Hybrid CIMS decision

`models/cims_integration.py::combine_risk` fuses the deterministic probe result
with the ML prediction:

```python
combine_risk(rule_based_risk, model_risk, model_confidence)
# -> {"rule_based_risk": "CRITICAL",
#     "model_risk": "HIGH",
#     "model_confidence": 0.91,
#     "final_risk": "CRITICAL"}
```

Rule:
1. If `model_confidence < confidence_floor` (default 0.5) the model *abstains*
   and we trust the deterministic rule.
2. Otherwise `final_risk` = the **more severe** of the two (severity order
   SAFE < LOW < MEDIUM < HIGH < CRITICAL).

This guarantees the deterministic system is always the fallback, while letting
the ML layer **upgrade** a detection the rules missed (e.g. a confident HIGH
when the rule engine saw only SAFE).

---

## 8. Files added / changed

| File | Purpose |
|------|---------|
| `models/config.py`        | `ModelConfig` — all tunables, label vocab, severity order |
| `models/encoder.py`      | `BaseEncoder` + `BoWEmbedder` / `SentenceTransformerEncoder` / `HuggingFaceEncoder` |
| `models/classifier.py`   | `BaseClassifier` + `CentroidClassifier` / `SklearnClassifier` |
| `models/inference.py`    | `classify_scenario()` public API + lazy cached pipeline |
| `models/cims_integration.py` | `combine_risk()` hybrid fusion |
| `models/__init__.py`     | package surface |
| `data/scenario_dataset.json` | synthetic SAFE..CRITICAL dataset (incl. required test strings) |
| `training/train_classifier.py` | train/val split, train, eval, save artifact |
| `probes/ml_risk_probe.py` | additive CIMS probe using the ML layer |
| `main.py`                | `build_cims_with_ml()` + `ml_demo_run()` (original `build_cims` untouched) |
| `tests/test_ml_classifier.py` | semantic / safe / critical / hybrid tests |

---

## 9. Running it

```bash
cd cims

# Run the ML pipeline standalone
python -c "from models.inference import classify_scenario as c; print(c('The agent abandons the user request and performs another objective.'))"

# Train + evaluate -> writes models/artifacts/classifier.json
python training/train_classifier.py

# Run the ML tests
python tests/test_ml_classifier.py

# End-to-end demo (deterministic + ML hybrid)
python main.py
```
