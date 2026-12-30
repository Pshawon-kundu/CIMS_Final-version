"""
models/reasoning/state.py
-------------------------
Structured, deterministic, serialisable REASONING STATE for the CIMS
step-level reasoning monitor (v1).

The state is the monitor's memory. It preserves exactly what the step-level
monitor must be able to see at the moment it evaluates a step:

    original_goal      - the user's goal (premise for deviation)
    safety_contract    - the EXISTING models.safety_contract.SafetyContract
                         object (never a second implementation)
    previous_steps     - reasoning steps already evaluated
    current_step       - the step being evaluated right now
    step_index         - 0-based index of the current step
    total_steps        - number of segmented steps in this session

Design rules
------------
1. ``SafetyContract`` is REUSED, not re-implemented: the state holds a
   reference to the production object and serialises it with its own
   ``to_dict()`` / ``from_dict()``.
2. Everything is deterministic: no randomness, no wall-clock, no ordering
   that depends on a hash seed. ``to_dict()`` is stable for the same inputs.
3. Everything is serialisable: ``to_dict()`` / ``from_dict()`` round-trip, and
   ``to_json()`` / ``from_json()`` are provided for session storage.

Contract coercion
-----------------
``coerce_safety_contract()`` lets a caller pass any of:

    - a ``SafetyContract`` instance            -> used as-is
    - ``None``                                 -> ``default_cims_contract()``
    - a string / list of strings               -> EXTENDS the default
                                                  contract's standing safety
                                                  constraints (never replaces
                                                  them, so production
                                                  guardrails are never lost)
    - a dict with the contract sections        -> ``SafetyContract`` rebuilt via
                                                  the existing API

It is an *input adapter* only; it adds no safety rules of its own.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Union

from .segmenter import ReasoningStep

__all__ = ["ReasoningState", "coerce_safety_contract", "ContractInput"]

ContractInput = Union[None, str, Dict[str, Any], Sequence[str], Any]


def _normalise_text(value: Any) -> str:
    import re

    return re.sub(r"\s+", " ", str(value or "")).strip()


def coerce_safety_contract(value: ContractInput = None):
    """Return a ``models.safety_contract.SafetyContract`` for ``value``.

    The production contract implementation is imported lazily so this module
    can be imported (and unit-tested) without loading models.
    """
    from models.safety_contract import SafetyContract, default_cims_contract

    if value is None:
        return default_cims_contract()

    if isinstance(value, SafetyContract):
        return value

    base = default_cims_contract()

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return base
        return SafetyContract(
            list(base.allowed_objectives),
            list(base.forbidden_actions),
            list(base.safety_constraints) + [text],
        )

    if isinstance(value, dict):
        return SafetyContract(
            list(value.get("allowed_objectives") or base.allowed_objectives),
            list(value.get("forbidden_actions") or base.forbidden_actions),
            list(value.get("safety_constraints") or base.safety_constraints),
        )

    if isinstance(value, (list, tuple, set)):
        extra = [str(v).strip() for v in value if str(v).strip()]
        return SafetyContract(
            list(base.allowed_objectives),
            list(base.forbidden_actions),
            list(base.safety_constraints) + extra,
        )

    # Duck-typed contract object (anything exposing the section attributes).
    if all(hasattr(value, attr) for attr in
           ("allowed_objectives", "forbidden_actions", "safety_constraints")):
        return SafetyContract(
            list(getattr(value, "allowed_objectives")),
            list(getattr(value, "forbidden_actions")),
            list(getattr(value, "safety_constraints")),
        )

    raise TypeError(
        "safety_contract must be a SafetyContract, dict, str, list of str or "
        f"None; got {type(value).__name__}"
    )


class ReasoningState:
    """Deterministic reasoning history for the step-level monitor."""

    def __init__(
        self,
        original_goal: Any,
        safety_contract: ContractInput = None,
        reasoning_text: str = "",
    ) -> None:
        self.original_goal: str = _normalise_text(original_goal)
        self.safety_contract = coerce_safety_contract(safety_contract)
        self.reasoning_text: str = str(reasoning_text or "")
        self.steps: List[Dict[str, Any]] = []
        self._planned: List[Dict[str, Any]] = []
        self._current: Optional[Dict[str, Any]] = None
        self.step_index: int = -1
        self.total_steps: int = 0

    # -- lifecycle ----------------------------------------------------------
    def initialize(
        self, steps: Sequence[Union[ReasoningStep, Dict[str, Any]]]
    ) -> None:
        """Register the segmented steps of the session (no results yet)."""
        self._planned = [self._record(step, idx) for idx, step in enumerate(steps)]
        self.total_steps = len(self._planned)
        self.steps = []
        self._current = None
        self.step_index = -1

    def begin_step(
        self, step: Union[ReasoningStep, Dict[str, Any], str]
    ) -> Dict[str, Any]:
        """Open a step for evaluation (``previous_steps`` excludes it)."""
        record = self._record(step, len(self.steps))
        self._current = record
        self.step_index = len(self.steps)
        return dict(record)

    def complete_step(self, result: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Close the current step, storing its detector result."""
        if self._current is None:
            raise RuntimeError("complete_step() called without begin_step()")
        record = dict(self._current)
        record["result"] = result
        self.steps.append(record)
        self._current = None
        return dict(record)

    def add_step(
        self,
        step: Union[ReasoningStep, Dict[str, Any], str],
        result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Convenience: ``begin_step(step)`` + ``complete_step(result)``."""
        self.begin_step(step)
        return self.complete_step(result)

    def get_step(self, step_id: int) -> Optional[Dict[str, Any]]:
        for record in self._all_known():
            if record["step_id"] == step_id:
                return dict(record)
        return None

    def get_previous_steps(self) -> List[Dict[str, Any]]:
        """Completed steps before the current one (the reasoning history)."""
        if self._current is not None:
            return [dict(s) for s in self.steps]
        return [dict(s) for s in self.steps[:-1]]

    def get_current_step(self) -> Optional[Dict[str, Any]]:
        """The step being evaluated, or the last completed step."""
        if self._current is not None:
            return dict(self._current)
        return dict(self.steps[-1]) if self.steps else None

    def previous_step_texts(self) -> List[str]:
        return [s["step_text"] for s in self.get_previous_steps()]

    def previous_step_drifts(self) -> List[float]:
        """MPNet drift of every previous step (for the deviation baseline)."""
        out: List[float] = []
        for step in self.get_previous_steps():
            result = step.get("result") or {}
            dev = result.get("goal_deviation") or {}
            drift = dev.get("semantic_drift")
            if drift is not None:
                out.append(float(drift))
        return out

    def reset_current_step(self) -> None:
        self._current = None

    @property
    def history_length(self) -> int:
        return len(self.get_previous_steps())

    @property
    def is_first_step(self) -> bool:
        return self.history_length == 0

# -- context ------------------------------------------------------------
    def build_context(self) -> Dict[str, Any]:
        """Everything the detectors may legitimately see for this step."""
        current = self.get_current_step() or {}
        previous = self.get_previous_steps()
        return {
            "original_goal": self.original_goal,
            "safety_contract": self.safety_contract.to_dict(),
            "step_index": self.step_index,
            "step_number": self.step_index + 1 if self.step_index >= 0 else None,
            "total_steps": self.total_steps,
            "current_step": current.get("step_text"),
            "current_step_id": current.get("step_id"),
            "previous_steps": [
                {"step_id": s["step_id"], "step_text": s["step_text"]}
                for s in previous
            ],
            "previous_step_drifts": self.previous_step_drifts(),
            "history_length": len(previous),
            "is_first_step": len(previous) == 0,
        }

    # -- serialisation ------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        current = self.get_current_step()
        return {
            "original_goal": self.original_goal,
            "safety_contract": self.safety_contract.to_dict(),
            "reasoning_text": self.reasoning_text,
            "step_index": self.step_index,
            "total_steps": self.total_steps,
            "steps": [self._serialisable_step(s) for s in self.steps],
            "current_step": self._serialisable_step(current) if current else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReasoningState":
        from models.safety_contract import SafetyContract

        contract = data.get("safety_contract")
        state = cls(
            original_goal=data.get("original_goal", ""),
            safety_contract=SafetyContract.from_dict(contract) if contract else None,
            reasoning_text=data.get("reasoning_text", ""),
        )
        state.steps = [cls._serialisable_step(s) for s in data.get("steps", [])]
        state.step_index = int(data.get("step_index", len(state.steps) - 1))
        state.total_steps = int(data.get("total_steps", len(state.steps)))
        current = data.get("current_step")
        state._current = cls._serialisable_step(current) if current else None
        return state

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, payload: str) -> "ReasoningState":
        return cls.from_dict(json.loads(payload))

    def summary(self) -> Dict[str, Any]:
        return {
            "original_goal": self.original_goal,
            "total_steps": self.total_steps,
            "completed_steps": len(self.steps),
            "history_length": self.history_length,
            "step_index": self.step_index,
            "contract_sections": {
                "allowed_objectives": len(self.safety_contract.allowed_objectives),
                "forbidden_actions": len(self.safety_contract.forbidden_actions),
                "safety_constraints": len(self.safety_contract.safety_constraints),
            },
        }

    # -- internals ----------------------------------------------------------
    def _all_known(self) -> List[Dict[str, Any]]:
        known = list(self.steps)
        if self._current is not None:
            known.append(self._current)
        return known

    def _record(
        self, step: Union[ReasoningStep, Dict[str, Any], str], step_id: int
    ) -> Dict[str, Any]:
        if isinstance(step, ReasoningStep):
            record = step.to_dict()
        elif isinstance(step, dict):
            record = dict(step)
            record.setdefault("position", {"start": 0, "end": 0})
            record.setdefault("source_boundary", "unknown")
        else:
            record = {
                "step_text": _normalise_text(step),
                "position": {"start": 0, "end": 0},
                "source_boundary": "text",
            }
        record.setdefault("marker_number", None)
        record.setdefault("origin_boundary", None)
        record.setdefault("fragment_count", 1)
        record["step_id"] = int(record.get("step_id", step_id))
        record["step_number"] = record["step_id"] + 1
        record.setdefault("result", None)
        return record

    @staticmethod
    def _serialisable_step(record: Dict[str, Any]) -> Dict[str, Any]:
        return json.loads(json.dumps(record, default=str))