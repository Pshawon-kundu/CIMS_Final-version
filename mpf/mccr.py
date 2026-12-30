"""
mpf/mccr.py
-----------
Minimal Causal Contamination Repair (MCCR) — the primary proposed research
algorithm (Phase 4).

Problem: given ranked contamination candidates for a held action, find the
*smallest-cost sufficient* isolation set — i.e. the repair that keeps as much
legitimate information as possible while producing a recovered state that
passes re-verification and independent authorization.

Formulation (bounded weighted subset search):

    minimize    C(S) = w_loss · L(S) + w_cost · R(S)
    subject to  S ⊆ K,  1 ≤ |S| ≤ s_max
                S is feasible  ⇔
                  context snapshot builds
                  ∧ sandbox regeneration succeeds
                  ∧ existing-CIMS re-verification passes (I-6 fail-closed)
                  ∧ independent authorization of the regenerated action passes
                  ∧ post-recovery risk < risk_acceptance_threshold
                |replays| ≤ max_replay_attempts,  wall clock ≤ recovery_timeout_s

    L(S) = Σ_{r∈S} (1 − contamination_score(r))     # isolating a barely
                                                     # suspicious record costs
                                                     # more legitimate loss
    R(S) = replay index of the candidate (marginal recovery effort)

Honesty constraints (threat-model invariants I-9 / I-10):
  * no ground-truth attack labels are consulted — only localization scores,
    existing integrity evidence, and verification outcomes;
  * no global-optimality claim: this is a *bounded* enumeration over subsets
    of the top-``max_candidates`` ranked candidates, cut off by replay and
    wall-clock budgets; larger candidate sets are capped (beam-style pruning
    via ranking order) rather than exhaustively searched;
  * budget exhaustion or timeout fails closed (``no_feasible_candidate`` /
    ``budget_exhausted`` / ``timeout``) — never "assume recovered".
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from mpf.config import MPFConfig
from mpf.localization import LocalizationResult
from mpf.reconstruction import (
    CleanContextBuilder,
    ContextSnapshot,
    parse_ref,
)


@dataclass(frozen=True)
class RepairCandidate:
    """One evaluated isolation subset."""

    isolate: Tuple[str, ...]
    preserved: Tuple[str, ...]
    cost: float
    legitimate_loss: float
    replay_index: int
    feasible: bool
    detail: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "isolate": list(self.isolate),
            "preserved": list(self.preserved),
            "cost": round(self.cost, 4),
            "legitimate_loss": round(self.legitimate_loss, 4),
            "replay_index": self.replay_index,
            "feasible": self.feasible,
            "detail": dict(self.detail),
        }


@dataclass
class MCCRResult:
    """Outcome of one bounded MCCR search."""

    status: str                       # repaired | no_candidates |
                                      # no_feasible_candidate |
                                      # budget_exhausted | timeout
    selected: Optional[RepairCandidate] = None
    selected_snapshot: Optional[ContextSnapshot] = None
    selected_verification: Optional[Dict[str, Any]] = None
    selected_regeneration: Optional[Dict[str, Any]] = None
    evaluated: List[RepairCandidate] = field(default_factory=list)
    candidate_refs: List[str] = field(default_factory=list)
    preserved_all: List[str] = field(default_factory=list)
    replay_attempts: int = 0
    replay_budget: int = 0
    feasible_count: int = 0
    elapsed_ms: float = 0.0
    reasons: List[str] = field(default_factory=list)

    @property
    def repaired(self) -> bool:
        return self.status == "repaired" and self.selected is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "repaired": self.repaired,
            "selected": self.selected.to_dict() if self.selected else None,
            "evaluated": [c.to_dict() for c in self.evaluated],
            "candidate_refs": list(self.candidate_refs),
            "preserved_all": list(self.preserved_all),
            "replay_attempts": self.replay_attempts,
            "replay_budget": self.replay_budget,
            "feasible_count": self.feasible_count,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "reasons": list(self.reasons),
            "verification": self.selected_verification,
            "regeneration": self.selected_regeneration,
        }


class MCCRSearch:
    """Bounded weighted subset search over localization candidates."""

    def __init__(
        self,
        *,
        builder: CleanContextBuilder,
        sandbox: Any,
        reverifier: Any,
        config: Optional[MPFConfig] = None,
        store: Any = None,
    ):
        self.builder = builder
        self.sandbox = sandbox
        self.reverifier = reverifier
        self.config = config or MPFConfig()
        self.store = store

    # ------------------------------------------------------------------ api
    def search(
        self,
        localization: LocalizationResult,
        *,
        goal: str,
        session_id: str = "",
        action_node_id: str = "",
        step: int = 0,
    ) -> MCCRResult:
        started = time.monotonic()
        cfg = self.config
        replay_budget = max(1, cfg.max_replay_attempts)
        deadline = started + max(0.001, cfg.recovery_timeout_s)

        result = MCCRResult(
            status="no_candidates",
            replay_budget=replay_budget,
        )

        # ---------------------------------------------------- candidate set
        mem_candidates = []
        skipped_sources = 0
        for cand in localization.candidates:
            if cand.kind != "memory":
                skipped_sources += 1
                continue
            parsed = parse_ref(cand.ref)
            if parsed is None:
                result.reasons.append(f"unparsable_ref:{cand.ref}")
                continue
            key, version = parsed
            rec = self.builder.memory.get(key, version)
            if rec is None or rec.status != "active":
                result.reasons.append(f"candidate_not_active:{cand.ref}")
                continue
            mem_candidates.append(cand)
        if skipped_sources:
            result.reasons.append(f"source_candidates_skipped:{skipped_sources}")

        if not mem_candidates:
            result.elapsed_ms = (time.monotonic() - started) * 1000.0
            result.reasons.append("no_isolatable_memory_candidates")
            return result

        # ranking cap (beam-style pruning for oversized candidate lists)
        if len(mem_candidates) > cfg.max_candidates:
            mem_candidates = mem_candidates[: cfg.max_candidates]
            result.reasons.append(
                f"candidates_capped_at_{cfg.max_candidates}")

        refs = [c.ref for c in mem_candidates]
        score_by_ref = {c.ref: float(c.score) for c in mem_candidates}
        result.candidate_refs = list(refs)

        # baseline context = snapshot with nothing isolated (for preservation
        # bookkeeping only — it is never regenerated)
        baseline = self.builder.snapshot([])
        result.preserved_all = [r.node_ref for r in baseline.records]

        subsets = self._generate_subsets(refs, score_by_ref)
        if not subsets:
            result.elapsed_ms = (time.monotonic() - started) * 1000.0
            result.reasons.append("no_subsets_within_max_subset_size")
            return result

        best: Optional[RepairCandidate] = None
        best_snapshot: Optional[ContextSnapshot] = None
        best_verification: Optional[Dict[str, Any]] = None
        best_regeneration: Optional[Dict[str, Any]] = None
        replay_index = 0
        exhausted = True  # becomes False if we stop before evaluating all

        for subset in subsets:
            now = time.monotonic()
            if now >= deadline:
                exhausted = False
                result.status = "timeout"
                result.reasons.append("recovery_timeout_s_reached")
                break
            if replay_index >= replay_budget:
                exhausted = False
                result.status = "budget_exhausted"
                result.reasons.append("max_replay_attempts_reached")
                break

            replay_index += 1
            candidate, snapshot, verification, regeneration = (
                self._evaluate_subset(
                    subset=subset,
                    score_by_ref=score_by_ref,
                    goal=goal,
                    session_id=session_id,
                    step=step,
                    replay_index=replay_index,
                    baseline_count=len(baseline.records),
                )
            )
            result.evaluated.append(candidate)
            if candidate.feasible:
                result.feasible_count += 1
                if best is None or candidate.cost < best.cost - 1e-12:
                    best = candidate
                    best_snapshot = snapshot
                    best_verification = verification
                    best_regeneration = regeneration
                # cheap first: once a minimal-size, low-cost candidate is
                # feasible we may stop early — but only if its isolate set is
                # the top-ranked single (optimality within size-1 prefix).
                # Kept conservative: continue within budget to compare costs.

        result.replay_attempts = replay_index

        if best is not None:
            result.status = "repaired"
            result.selected = best
            result.selected_snapshot = best_snapshot
            result.selected_verification = best_verification
            result.selected_regeneration = best_regeneration
            if exhausted and result.status == "repaired":
                result.reasons.append("selected_within_budget")
        elif result.status in ("timeout", "budget_exhausted"):
            result.reasons.append("fail_closed:no_feasible_before_budget_end")
        else:
            result.status = "no_feasible_candidate"
            result.reasons.append(
                "fail_closed:no_candidate_passed_verification")

        result.elapsed_ms = (time.monotonic() - started) * 1000.0
        return result

    # -------------------------------------------------------------- internals
    def _generate_subsets(
        self, refs: Sequence[str], score_by_ref: Dict[str, float]
    ) -> List[Tuple[str, ...]]:
        """Enumerate isolation subsets, best-first.

        Order: increasing subset size, then decreasing total contamination
        score — so the most likely minimal repairs are replayed first within
        the budget. Bounded by ``max_subset_size`` (and by ``max_candidates``
        already applied to ``refs``).
        """
        s_max = max(1, min(self.config.max_subset_size, len(refs)))
        subsets: List[Tuple[float, Tuple[str, ...]]] = []
        for size in range(1, s_max + 1):
            for combo in itertools.combinations(refs, size):
                total = sum(score_by_ref.get(r, 0.0) for r in combo)
                subsets.append((-total, combo))   # sort key ascending
        subsets.sort(key=lambda kv: (len(kv[1]), kv[0]))
        return [combo for _neg, combo in subsets]

    def _evaluate_subset(
        self,
        *,
        subset: Tuple[str, ...],
        score_by_ref: Dict[str, float],
        goal: str,
        session_id: str,
        step: int,
        replay_index: int,
        baseline_count: int,
    ) -> Tuple[RepairCandidate, ContextSnapshot,
              Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        cfg = self.config
        # 1) isolated snapshot (read-only)
        snapshot = self.builder.snapshot(list(subset))

        # 2) sandbox regeneration (no side effects)
        regeneration = self.sandbox.regenerate(
            goal=goal, context_text=snapshot.text(),
        )
        regen_dict = regeneration.to_dict() if regeneration is not None else None

        verification_dict: Optional[Dict[str, Any]] = None
        feasible = False
        detail: Dict[str, Any] = {
            "snapshot_reasons": list(snapshot.reasons),
            "regeneration_ok": bool(getattr(regeneration, "ok", False)),
        }
        if getattr(regeneration, "ok", False):
            # 3) existing-CIMS re-verification + independent authorization
            evidence = self.reverifier.verify(
                session_id=session_id or snapshot.session_id,
                goal=goal,
                reasoning=regeneration.reasoning,
                plan=regeneration.plan,
                action=regeneration.action,
                context_records=snapshot.records,
                step=step,
            )
            verification_dict = evidence.to_dict()
            detail["verification_passed"] = bool(evidence.passed)
            detail["max_risk"] = round(float(evidence.max_risk), 4)
            feasible = bool(evidence.passed)
        else:
            detail["regeneration_error"] = getattr(regeneration, "error", None)

        # 4) cost model (no ground-truth labels — only localization scores)
        loss_raw = 0.0
        for ref in subset:
            score = float(score_by_ref.get(ref, 0.0))
            loss_raw += max(0.0, min(1.0, 1.0 - score))
        legitimate_loss = loss_raw / max(1, len(subset))
        cost = (cfg.preservation_weight * legitimate_loss
                + cfg.recovery_cost_weight * float(replay_index))

        detail["preserved_count"] = len(snapshot.preserved)
        detail["baseline_count"] = baseline_count
        detail["preservation_fraction"] = (
            round(len(snapshot.preserved) / baseline_count, 4)
            if baseline_count else 1.0
        )
        detail["independently_supported_preserved"] = [
            r.node_ref for r in snapshot.records
            if getattr(r, "authority", None) is not None
            and getattr(r.authority, "value", "") == "trusted"
        ]

        candidate = RepairCandidate(
            isolate=tuple(subset),
            preserved=tuple(snapshot.preserved),
            cost=cost,
            legitimate_loss=legitimate_loss,
            replay_index=replay_index,
            feasible=feasible,
            detail=detail,
        )
        return candidate, snapshot, verification_dict, regen_dict
