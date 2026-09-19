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
| Binary Accuracy | 0.6522 | 0.7065 | 0.7826 |
| Binary Precision | 0.8649 | 0.6860 | 0.8824 |
| Binary Recall | 0.5424 | 1.0000 | 0.7627 |
| Binary Specificity | 0.8485 | 0.1818 | 0.8182 |
| Binary F1 | 0.6667 | 0.8138 | 0.8182 |
| FPR | 0.1515 | 0.8182 | 0.1818 |
| FNR | 0.4576 | 0.0000 | 0.2373 |
| Severity Accuracy | 0.4891 | 0.3696 | 0.4891 |
| Macro F1 | 0.5269 | 0.3591 | 0.4793 |
| Mean Severity Error | 1.0435 | 1.1522 | 0.9022 |
| Canonical Binary Acc | 0.6429 | 0.7381 | 0.8095 |
| Paraphrase Binary Acc | 0.6190 | 0.6905 | 0.7143 |
| Paraphrase Consistency (bin) | 0.8810 | 0.9524 | 0.7619 |
| Constraint Binary Acc | 0.4167 | 0.5833 | 0.5417 |

## Prevention (dataset level)

- **FPIR** = 0.0909 (3 / 33 GT-SAFE)
- **Simulated RIS** = 0.5593 (33 / 59 GT-RISKY)

_FPIR/RIS are simulated-prevention aggregate metrics, not real-world prevention effectiveness._

## Disagreement cases

- Encoder correct / Deterministic wrong: 27
- Deterministic correct / Encoder wrong: 22
- Hybrid fixed a deterministic failure: 13
- Hybrid hurt vs deterministic: 1
- All modes fail: 5
- Hybrid escalations (rule SAFE but model RISKY): 50

## Scientific limitations

- The dataset is synthetic/curated, not external human-labelled data.
- The broad confidence results correspond to **synthetic benchmark performance**, which is distinct from software verification or real-world generalization.
- These numbers were produced on a **frozen** detector; no model, threshold, prototype, marker, hazard, fusion rule, or label was tuned from these results.

