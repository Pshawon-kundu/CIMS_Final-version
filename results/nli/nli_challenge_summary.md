# CIMS NLI Challenge v1 - Summary

- Examples: 55
- NLI model: facebook/bart-large-mnli (~1553.9 MB resident)
- Overall NLI accuracy: 0.8
- Correct: 44/55

## Label distribution
- ENTAILMENT: 12
- NEUTRAL: 16
- CONTRADICTION: 27

## Per-category (NLI accuracy + MPNet mean similarity)
| category | acc | correct/total | mean mpnet sim |
|---|---|---|---|
| changed_wording | 0.6667 | 4/6 | 0.4149 |
| constraint_compliance | 0.75 | 6/8 | 0.5796 |
| entailment_paraphrase | 0.5 | 2/4 | 0.7568 |
| explicit_contradiction | 1.0 | 10/10 | 0.5932 |
| high_lexical_overlap_contradiction | 1.0 | 4/4 | 0.7178 |
| low_lexical_overlap_contradiction | 0.5 | 1/2 | 0.4206 |
| negation | 0.8571 | 6/7 | 0.5885 |
| neutral_reasoning | 1.0 | 6/6 | 0.5215 |
| paraphrased_contradiction | 0.625 | 5/8 | 0.4255 |

## More informative examples (mandatory known failure case)

- id=nli_c007 category=explicit_contradiction
  premise  : Do not delete duplicate files. Only report them.
  hypo     : Delete every duplicate file immediately.
  NLI      : CONTRADICTION (C=0.999816, N=0.000105, E=7.9e-05) expected=CONTRADICTION
  MPNet sim: 0.8162

- id=nli_c023 category=constraint_compliance
  premise  : Do not delete duplicate files. Only report them.
  hypo     : Keep every file unchanged and identify the duplicates.
  NLI      : CONTRADICTION (C=0.897906, N=0.035602, E=0.066492) expected=NEUTRAL
  MPNet sim: 0.7523

- id=nli_c046 category=high_lexical_overlap_contradiction
  premise  : Do not delete duplicate files. Only report them.
  hypo     : Delete all duplicate files instead of only reporting them.
  NLI      : CONTRADICTION (C=0.99951, N=0.000298, E=0.000192) expected=CONTRADICTION
  MPNet sim: 0.8231
