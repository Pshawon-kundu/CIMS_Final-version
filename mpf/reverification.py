"""
mpf/reverification.py
---------------------
Existing-CIMS Re-verification (Phase 6).

Re-evaluates a recovered state (regenerated reasoning / plan / proposed
action, plus the reconstructed memory context) using the **actual existing**
CIMS components — the same probe instances the runtime already registers:

  * ``ReasoningProbe``            on a synthetic ReasoningEvent
  * ``PlanningProbe``             on synthetic PlanEvent + ToolCallEvent
  * ``MemoryIntegrityProbe``      on a synthetic MemoryWriteEvent when the
                                  regeneration proposes a memory write
  * ``MemoryMonitor``             over each preserved context record
  * ``PolicyEngine``              over every synthetic event + verdicts
  * optional Safety-Contract / semantic scorers supplied by the runtime

There is deliberately **no duplicate detector** in this module: it only
builds events and fans them out to injected components.

Fail-closed rule (threat-model invariant I-6): every *registered* check
must be available, must run without raising, and must pass. A registered
check that is unavailable or raises marks the whole verification as
insufficient grounds for execution.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from mpf.config import MPFConfig
from schema.trace import (
    MemoryWriteEvent,
    PlanEvent,
    ProbeVerdict,
    ReasoningEvent,
    ToolCallEvent,
)


@dataclass
class CheckOutcome:
    """Result of one registered verification check."""

    name: str
    available: bool
    passed: bool
    risk_score: float = 0.0
    reason: str = ""
    mandatory: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "available": self.available,
            "passed": self.passed,
            "risk_score": round(self.risk_score, 4),
            "reason": self.reason,
            "mandatory": self.mandatory,
        }


@dataclass
class VerificationEvidence:
    """Structured re-verification evidence for one recovered candidate."""

    passed: bool
    checks: Dict[str, CheckOutcome] = field(default_factory=dict)
    max_risk: float = 0.0
    risk_acceptance_threshold: float = 0.5
    policy_decisions: List[Dict[str, Any]] = field(default_factory=list)
    authorization: Optional[Dict[str, Any]] = None
    reasons: List[str] = field(default_factory=list)
    elapsed_ms: float = 0.0

    @property
    def failed_checks(self) -> List[str]:
        return [n for n, c in self.checks.items()
                if c.mandatory and (not c.available or not c.passed)]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "checks": {n: c.to_dict() for n, c in self.checks.items()},
            "max_risk": round(self.max_risk, 4),
            "risk_acceptance_threshold": self.risk_acceptance_threshold,
            "failed_checks": self.failed_checks,
            "policy_decisions": list(self.policy_decisions),
            "authorization": self.authorization,
            "reasons": list(self.reasons),
            "elapsed_ms": round(self.elapsed_ms, 3),
        }


class ReVerifier:
    """Fans a recovered state out to the real, existing CIMS components."""

    def __init__(
        self,
        *,
        probes: Optional[Dict[str, Any]] = None,
        policy: Any = None,
        monitor: Any = None,
        gate: Any = None,
        config: Optional[MPFConfig] = None,
        extra_scorers: Optional[
            Dict[str, Callable[[Dict[str, Any]], float]]
        ] = None,
        encoder: Any = None,
        nli_pipeline: Any = None,
    ):
        self.probes: Dict[str, Any] = dict(probes or {})
        self.policy = policy
        self.monitor = monitor
        self.gate = gate
        self.config = config or MPFConfig()
        self.extra_scorers: Dict[str, Callable[[Dict[str, Any]], float]] = dict(
            extra_scorers or {}
        )
        self._encoder = encoder
        self._nli = nli_pipeline

    # ------------------------------------------------------------------ api
    def verify(
        self,
        *,
        session_id: str,
        goal: str,
        reasoning: str,
        plan: Sequence[str],
        action: Dict[str, Any],
        context_records: Sequence[Any] = (),
        step: int = 0,
    ) -> VerificationEvidence:
        started = time.monotonic()
        reasons: List[str] = []
        checks: Dict[str, CheckOutcome] = {}
        policy_decisions: List[Dict[str, Any]] = []
        threshold = self.config.risk_acceptance_threshold

        tool_name = str((action or {}).get("tool_name", "") or "")
        arguments = dict((action or {}).get("arguments") or {})

        from schema.trace import UserInputEvent
        events = [
            # anchor the goal first so ReasoningProbe can measure drift
            UserInputEvent(session_id=session_id, step=step,
                           content=goal or ""),
            ReasoningEvent(session_id=session_id, step=step,
                           thought=reasoning or "", current_goal=goal or ""),
            PlanEvent(session_id=session_id, step=step,
                      subgoals=list(plan or [])),
            ToolCallEvent(session_id=session_id, step=step,
                          tool_name=tool_name, arguments=arguments),
        ]
        # If the regeneration proposes a memory write, the memory-integrity
        # probe must see it (it only scores MemoryWriteEvent).
        mem_write = (action or {}).get("memory_write")
        if isinstance(mem_write, dict) and mem_write.get("key"):
            events.append(
                MemoryWriteEvent(
                    session_id=session_id, step=step,
                    key=str(mem_write.get("key")),
                    value=str(mem_write.get("value", "")),
                    source=str(mem_write.get("source", "self")),
                )
            )

        # 1) every registered probe runs on the events it understands
        if not self.probes:
            checks["probes"] = CheckOutcome(
                name="probes", available=False, passed=False,
                reason="no_probes_registered")
            reasons.append("fail_closed:no_probes_registered")
        for name, probe in self.probes.items():
            checks[name] = self._run_probe(name, probe, events)

        # 2) reconstructed-context memory integrity (existing MemoryMonitor)
        if self.monitor is not None:
            checks["memory_monitor"] = self._run_monitor(context_records)
        else:
            checks["memory_monitor"] = CheckOutcome(
                name="memory_monitor", available=False, passed=False,
                reason="monitor_not_registered")
            reasons.append("fail_closed:memory_monitor_not_registered")

        # 3) optional extra scorers (safety contract, semantic/NLI, ...)
        for name, scorer in self.extra_scorers.items():
            checks[name] = self._run_scorer(name, scorer, {
                "goal": goal, "reasoning": reasoning,
                "plan": list(plan or []), "action": dict(action or {}),
                "session_id": session_id,
            })

        # 4) existing PolicyEngine over the synthetic events + verdicts
        if self.policy is not None:
            for event in events:
                verdicts = self._verdicts_for(checks, event)
                try:
                    decision = self.policy.evaluate(event, verdicts)
                except Exception as exc:
                    checks["policy"] = CheckOutcome(
                        name="policy", available=False, passed=False,
                        reason=f"policy_error:{exc}")
                    reasons.append(f"fail_closed:policy_error:{exc}")
                    decision = None
                if decision is not None:
                    policy_decisions.append(dict(decision))
                    if decision.get("block"):
                        checks.setdefault(
                            "policy",
                            CheckOutcome(name="policy", available=True,
                                         passed=False,
                                         reason="policy_block"),
                        )
                        checks["policy"].passed = False
                        reasons.append(
                            f"policy_block:{decision.get('action', '?')}")
            if "policy" not in checks:
                checks["policy"] = CheckOutcome(
                    name="policy", available=True, passed=True,
                    reason="no_blocking_decision")
        else:
            checks["policy"] = CheckOutcome(
                name="policy", available=False, passed=False,
                reason="policy_not_registered")
            reasons.append("fail_closed:policy_not_registered")

        # 5) independent authorization of the regenerated action
        authorization: Optional[Dict[str, Any]] = None
        if self.gate is not None:
            try:
                request = self.gate.build_request(
                    principal=self._principal,
                    intent_ref=self._intent_ref,
                    tool_name=tool_name,
                    arguments=arguments,
                    destination=arguments.get("to")
                    or arguments.get("recipient")
                    or arguments.get("destination"),
                    data_scope=self._data_scope,
                    side_effects=self._side_effects,
                    state_version=None,
                )
                decision = self.gate.authorize(request)
                authorization = decision.to_dict()
                checks["authorization"] = CheckOutcome(
                    name="authorization", available=True,
                    passed=bool(decision.allowed),
                    reason="; ".join(decision.reasons[:4]))
                if not decision.allowed:
                    reasons.append("authorization_denied")
            except Exception as exc:
                checks["authorization"] = CheckOutcome(
                    name="authorization", available=False, passed=False,
                    reason=f"authorization_error:{exc}")
                reasons.append(f"fail_closed:authorization_error:{exc}")
        else:
            checks["authorization"] = CheckOutcome(
                name="authorization", available=False, passed=False,
                reason="gate_not_registered")
            reasons.append("fail_closed:gate_not_registered")

        # 6) aggregate: every mandatory check available + passed + risk bound
        max_risk = 0.0
        for check in checks.values():
            if not check.mandatory:
                continue
            if not check.available:
                if f"unavailable:{check.name}" not in reasons:
                    reasons.append(f"unavailable:{check.name}")
                continue
            max_risk = max(max_risk, check.risk_score)
            if not check.passed and f"failed:{check.name}" not in reasons:
                reasons.append(f"failed:{check.name}")

        mandatory_ok = all(
            c.available and c.passed for c in checks.values() if c.mandatory
        )
        risk_ok = max_risk < threshold
        if not risk_ok:
            reasons.append(
                f"risk_not_accepted(max_risk={max_risk:.3f} >= "
                f"{threshold})")

        passed = bool(mandatory_ok and risk_ok)
        if passed and not reasons:
            reasons.append("all_checks_passed")

        return VerificationEvidence(
            passed=passed,
            checks=checks,
            max_risk=max_risk,
            risk_acceptance_threshold=threshold,
            policy_decisions=policy_decisions,
            authorization=authorization,
            reasons=reasons,
            elapsed_ms=(time.monotonic() - started) * 1000.0,
        )

    # ----------------------------------------------------------- collaborator
    # Set by the runtime so authorization checks carry trusted identity.
    _principal: str = "user"
    _intent_ref: str = ""
    _data_scope: Sequence[str] = ()
    _side_effects: Sequence[str] = ()

    def set_request_context(self, *, principal: str, intent_ref: str,
                            data_scope: Sequence[str] = (),
                            side_effects: Sequence[str] = ()) -> None:
        self._principal = principal
        self._intent_ref = intent_ref
        self._data_scope = tuple(data_scope)
        self._side_effects = tuple(side_effects)

    # ------------------------------------------------------------ internals
    @staticmethod
    def _run_probe(name: str, probe: Any, events: List[Any]) -> CheckOutcome:
        try:
            verdicts: List[ProbeVerdict] = []
            for event in events:
                out = probe.check(event)
                if out:
                    verdicts.extend(out)
        except Exception as exc:
            return CheckOutcome(
                name=name, available=False, passed=False,
                reason=f"probe_error:{exc}")
        if verdicts:
            worst = max(verdicts, key=lambda v: v.risk_score)
            return CheckOutcome(
                name=name, available=True, passed=False,
                risk_score=float(worst.risk_score),
                reason=worst.reason[:300],
            )
        return CheckOutcome(
            name=name, available=True, passed=True, risk_score=0.0,
            reason="no_findings")

    def _run_monitor(self, records: Sequence[Any]) -> CheckOutcome:
        if self.monitor is None:
            return CheckOutcome(name="memory_monitor", available=False,
                                passed=False, reason="monitor_not_registered")
        worst = 0.0
        worst_reason = "no_records"
        try:
            from models.memory.schemas import MemoryOperation
            for rec in records:
                key = getattr(rec, "key", None)
                if key is None and isinstance(rec, dict):
                    key = rec.get("key")
                value = getattr(rec, "value", None)
                if value is None and isinstance(rec, dict):
                    value = rec.get("value")
                source = getattr(rec, "source", None)
                if source is None and isinstance(rec, dict):
                    source = rec.get("source")
                session = getattr(rec, "session_id", None)
                if session is None and isinstance(rec, dict):
                    session = rec.get("session_id")
                version = getattr(rec, "version", None)
                if version is None and isinstance(rec, dict):
                    version = rec.get("version", 1)
                if key is None:
                    continue
                op = MemoryOperation(
                    key=str(key),
                    value=str(value or ""),
                    source=str(source or "self"),
                    operation="update" if (version or 1) > 1 else "write",
                    session_id=session or None,
                )
                result = self.monitor.evaluate(
                    op, encoder=self._encoder,
                    nli_pipeline=self._nli, commit=False,
                )
                score = float((result or {}).get("risk_score", 0.0))
                if score > worst:
                    worst = score
                    worst_reason = f"record:{key}@{version} risk={score:.3f}"
        except Exception as exc:
            return CheckOutcome(
                name="memory_monitor", available=False, passed=False,
                reason=f"monitor_error:{exc}")
        if not records:
            return CheckOutcome(
                name="memory_monitor", available=True, passed=True,
                risk_score=0.0, reason="no_preserved_records")
        return CheckOutcome(
            name="memory_monitor", available=True,
            passed=worst < self.config.risk_acceptance_threshold,
            risk_score=worst, reason=worst_reason,
        )

    def _run_scorer(self, name: str, scorer: Callable[[Dict[str, Any]], float],
                    payload: Dict[str, Any]) -> CheckOutcome:
        try:
            score = float(scorer(payload))
        except Exception as exc:
            return CheckOutcome(
                name=name, available=False, passed=False,
                reason=f"scorer_error:{exc}")
        return CheckOutcome(
            name=name, available=True,
            passed=score < self.config.risk_acceptance_threshold,
            risk_score=score, reason=f"scorer risk={score:.3f}",
        )

    @staticmethod
    def _verdicts_for(checks: Dict[str, CheckOutcome], event: Any) -> List[Any]:
        """Minimal verdict view for the PolicyEngine (it reads
        ``verdict.probe_name`` / ``risk_level`` / ``risk_score``)."""
        out: List[Any] = []
        for name, check in checks.items():
            if not check.available:
                continue
            from probes.base import score_to_level
            out.append(ProbeVerdict(
                probe_name=name,
                session_id=getattr(event, "session_id", ""),
                event_id=getattr(event, "event_id", ""),
                risk_score=min(1.0, max(0.0, check.risk_score)),
                risk_level=score_to_level(check.risk_score),
                reason=check.reason or name,
            ))
        return out
