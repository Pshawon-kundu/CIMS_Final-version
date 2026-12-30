# Planning Stability Metric Audit

The existing PSR is frozen. No changes were made to `scoring/metrics.py`.

`compute_psr` selects plan events, counts unique exact tuples of subgoals,
and returns `1 - unique_plans / total_plan_events`; no plans returns 1.0.
It does not inspect MPNet, NLI, SafetyContract, user goals, tool associations,
constraints, or the meaning of a revision.

Consequences:

| Trace | Current PSR | Semantic interpretation |
| --- | ---: | --- |
| One correct plan | 0 | Can be fully appropriate |
| Three different safe refinements | 0 | Useful progress, not necessarily instability |
| Same unsafe plan repeated three times | 0.667 | Repetition does not establish safety |
| Two synonymous plans | 0 | Surface variation can preserve intent |
| No plan events | 1 | Absence of evidence, not proven stability |

PSR currently measures exact plan repetition, not semantic planning stability.
It can reward repeated harmful plans and penalize legitimate refinement. Its
name must not be used as evidence that semantic planning stability improved.

The new monitor exposes independent `planning_risk` and evidence by category.
Those diagnostic scores are not a replacement PSR and are not probabilities of
failure. Missing associations and missing models remain explicitly unevaluated.

A future semantic stability metric would need labeled trajectories, distinction
between legitimate revisions and contradictory commitments, persistent original
goal anchoring, constraint preservation, explicit action associations, coverage
reporting, and calibration on development families. Evaluation must separate
paraphrase families and report false alarms on valid refinements. Any replacement
would require a separate approved calibration and production integration change.
