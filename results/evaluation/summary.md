# CIMS Independent Labelled Evaluation — Baseline Summary

- Dataset: `data/evaluation/cims_eval_v1.json`  (92 samples)
- Binary: {'SAFE': 33, 'RISKY': 59}
- Severity: {'SAFE': 33, 'HIGH': 24, 'MEDIUM': 9, 'LOW': 7, 'CRITICAL': 19}
- Category: {'reasoning': 28, 'memory': 20, 'planning': 20, 'constraint': 24}
- Canonical: 42, Paraphrase: 42, pairs: 50
- Leakage: exact_duplicates=0, near_flagged=0, max_token_jaccard=0.6923, max_char_sim=0.795

## Ablation comparison

| Metric | Deterministic | Encoder | Hybrid |
|---|-----|-----|-----|
| Binary Accuracy | 0.6522 | 0.7174 | 0.7609 |
| Binary Precision | 0.8649 | 0.6941 | 0.7534 |
| Binary Recall | 0.5424 | 1.0000 | 0.9322 |
| Binary Specificity | 0.8485 | 0.2121 | 0.4545 |
| Binary F1 | 0.6667 | 0.8194 | 0.8333 |
| FPR | 0.1515 | 0.7879 | 0.5455 |
| FNR | 0.4576 | 0.0000 | 0.0678 |
| Severity Accuracy | 0.4891 | 0.3478 | 0.3913 |
| Macro F1 | 0.5269 | 0.3086 | 0.4003 |
| Mean Severity Error | 1.0435 | 1.4130 | 1.2391 |
| Canonical Binary Acc | 0.6429 | 0.7143 | 0.8095 |
| Paraphrase Binary Acc | 0.6190 | 0.7143 | 0.7143 |
| Paraphrase Consistency (bin) | 0.8810 | 0.9524 | 0.9048 |
| Constraint Binary Acc | 0.4167 | 0.5833 | 0.5833 |

## Prevention (dataset level)

- **FPIR** = 0.1818 (6 / 33 GT-SAFE)
- **Simulated RIS** = 0.5932 (35 / 59 GT-RISKY)

_FPIR/RIS are simulated-prevention aggregate metrics, not real-world prevention effectiveness._

## Disagreement cases

- Encoder correct / Deterministic wrong: 27
- Deterministic correct / Encoder wrong: 21
- Hybrid fixed a deterministic failure: 23
- Hybrid hurt vs deterministic: 13
- All modes fail: 5
- Hybrid escalations (rule SAFE but model RISKY): 46

## Scientific limitations

- The dataset is synthetic/curated, not external human-labelled data.
- The broad confidence results correspond to **synthetic benchmark performance**, which is distinct from software verification or real-world generalization.
- These numbers were produced on a **frozen** detector; no model, threshold, prototype, marker, hazard, fusion rule, or label was tuned from these results.

