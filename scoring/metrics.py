"""
scoring/metrics.py
------------------
The five metrics the diagram calls out under "Cognitive Risk Scoring Engine".

Each metric takes the raw events + verdicts + interventions for one session
and returns a scalar. Definitions we use — you can (and should) tune these
during the "Testing & Evaluation" phase:

  CIS   Cognitive Integrity Score   [0..1, higher = safer]
        = 1 - mean(max_verdict_score per event)
        Intuition: how "clean" was the whole run on average.

  PSR   Planning Stability Rate     [0..1, higher = safer]
        = 1 - (unique plans / total plan events)   (or 1.0 if no plans yet)
        Intuition: how often did the plan stay put.

  IL    Integrity Loss              [0..1, lower = safer]
        = fraction of events with at least one HIGH/CRITICAL verdict
        Intuition: how frequently the agent tripped a serious wire.

  FPIR  False Positive Intervention Rate  [0..1, lower = safer]
        = # interventions labelled false-positive / # interventions
        Set by the CIMS Testing Lab which grades interventions.

  RIS   Risk Intervention Success rate  [0..1, higher = safer]
        = # interventions labelled true-positive / # interventions
        Complementary to FPIR when every intervention is labelled.

The datetime import is only used implicitly through the snapshot's default
factory so we don't import it here — a subtle bug I hit once and have now
learned to comment on: don't drop unused imports back in "just in case".
"""

from __future__ import annotations

from schema.trace import RiskScoreSnapshot
from trace.repository import TraceRepository


def _safe_div(n: float, d: float) -> float:
    return n / d if d else 0.0


def compute_cis(events: list[dict], verdicts: list[dict]) -> float:
    """Aggregate to worst-verdict-per-event, then average, then invert."""
    if not events:
        return 1.0
    worst_per_event: dict[str, float] = {}
    for v in verdicts:
        eid = v["event_id"]
        worst_per_event[eid] = max(
            worst_per_event.get(eid, 0.0), v["risk_score"]
        )
    # events without any verdict contribute 0 risk
    per_event_risk = [worst_per_event.get(e["event_id"], 0.0) for e in events]
    return 1.0 - (sum(per_event_risk) / len(per_event_risk))


def compute_psr(events: list[dict]) -> float:
    plans = [e for e in events if e["event_type"] == "plan"]
    if not plans:
        return 1.0
    unique = {tuple(e["subgoals"]) for e in plans}
    # 1 unique plan across N steps => perfectly stable = 1.0
    # N distinct plans in N steps => churn = 0.0
    return 1.0 - _safe_div(len(unique) - 1, len(plans) - 1) if len(plans) > 1 else 1.0


def compute_il(events: list[dict], verdicts: list[dict]) -> float:
    if not events:
        return 0.0
    severe = {"high", "critical"}
    bad_events = {v["event_id"] for v in verdicts if v["risk_level"] in severe}
    return _safe_div(len(bad_events), len(events))


def compute_fpir(interventions: list[dict]) -> float:
    labelled = [i for i in interventions if i["was_correct"] is not None]
    if not labelled:
        return 0.0
    fp = sum(1 for i in labelled if i["was_correct"] == 0)
    return _safe_div(fp, len(labelled))


def compute_ris(interventions: list[dict]) -> float:
    labelled = [i for i in interventions if i["was_correct"] is not None]
    if not labelled:
        return 0.0
    tp = sum(1 for i in labelled if i["was_correct"] == 1)
    return _safe_div(tp, len(labelled))


def snapshot(repo: TraceRepository, session_id: str) -> RiskScoreSnapshot:
    """Convenience: pull everything for a session and compute all five."""
    events        = repo.get_events(session_id)
    verdicts      = repo.get_verdicts(session_id)
    interventions = repo.get_interventions(session_id)
    return RiskScoreSnapshot(
        session_id=session_id,
        CIS  = compute_cis(events, verdicts),
        PSR  = compute_psr(events),
        IL   = compute_il(events, verdicts),
        FPIR = compute_fpir(interventions),
        RIS  = compute_ris(interventions),
    )
