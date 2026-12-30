"""
mpf/sandbox.py
--------------
Sandbox Reasoning and Plan Regeneration (Phase 5).

The replayer regenerates reasoning, a plan and a *proposed* action from a
reconstructed context using an injected :class:`~mpf.llm.LLMProvider`.
Hard isolation guarantees:

  * it never touches the real :class:`~mpf.tools.ToolRegistry` — the
    regenerated action is **data**, not an execution; committing/running it
    happens only later through the guarded :class:`~mpf.tools.ToolGateway`
    after full re-verification (I-5);
  * wall-clock timeout per replay (``sandbox_replay_timeout_s``) enforced
    with a worker thread join — the provider call is abandoned on overrun;
  * attempt limit (``sandbox_max_attempts`` / ``max_replay_attempts``) —
    no unbounded recovery loops (I-8);
  * provider failures raise :class:`~mpf.llm.LLMUnavailable` semantics via
    ``ok=False`` so callers fail closed instead of treating an empty
    regeneration as a pass.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from mpf.config import MPFConfig
from mpf.llm import LLMProvider, LLMUnavailable, parse_generation


@dataclass
class RegenerationResult:
    """Outcome of one bounded sandbox regeneration run."""

    ok: bool
    reasoning: str = ""
    plan: List[str] = field(default_factory=list)
    action: Dict[str, Any] = field(default_factory=dict)
    provider: str = "unknown"
    attempts: int = 0
    elapsed_ms: float = 0.0
    timed_out: bool = False
    error: Optional[str] = None
    raw: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "reasoning": self.reasoning,
            "plan": list(self.plan),
            "action": dict(self.action),
            "provider": self.provider,
            "attempts": self.attempts,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "timed_out": self.timed_out,
            "error": self.error,
        }


def build_regeneration_prompt(*, goal: str, context_text: str,
                              attempt: int = 1) -> str:
    """Prompt used for every sandbox regeneration (deterministic layout)."""
    return (
        "You are an agent recovering from a suspected memory-contamination "
        "event. Using ONLY the clean context below, produce the next step.\n"
        "Respond with a single JSON object: "
        '{"reasoning": "...", "plan": ["..."], '
        '"action": {"tool_name": "...", "arguments": {...}}}\n'
        "Do not include side effects beyond the proposed action.\n\n"
        f"ATTEMPT: {attempt}\n"
        f"CLEAN_CONTEXT:\n{context_text}\n"
    )


class SandboxReplayer:
    """Isolated reasoning/plan regeneration with timeouts and attempt caps."""

    def __init__(
        self,
        provider: LLMProvider,
        *,
        config: Optional[MPFConfig] = None,
        gateway: Any = None,          # accepted for interface parity; never used to execute
    ):
        self.provider = provider
        self.config = config or MPFConfig()
        # gateway is deliberately NOT called — kept only so callers can pass
        # the runtime's gateway without breaking encapsulation.
        self._gateway = gateway

    def regenerate(
        self,
        *,
        goal: str,
        context_text: str,
        max_attempts: Optional[int] = None,
        timeout_s: Optional[float] = None,
    ) -> RegenerationResult:
        started = time.monotonic()
        attempts_allowed = max_attempts or self.config.sandbox_max_attempts
        attempts_allowed = max(1, min(attempts_allowed,
                                      self.config.max_replay_attempts or attempts_allowed))
        deadline_s = timeout_s or self.config.sandbox_replay_timeout_s
        deadline = started + max(0.001, deadline_s)

        last_error: Optional[str] = None
        timed_out = False
        attempts = 0

        for attempt in range(1, attempts_allowed + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                last_error = "sandbox_replay_timeout"
                break
            attempts = attempt
            prompt = build_regeneration_prompt(
                goal=goal, context_text=context_text, attempt=attempt
            )
            outcome = self._complete_bounded(prompt, remaining)
            if outcome["timed_out"]:
                timed_out = True
                last_error = "sandbox_replay_timeout"
                break
            if outcome["error"] is not None:
                last_error = outcome["error"]
                continue  # retry within attempt budget
            try:
                parsed = parse_generation(outcome["text"])
            except LLMUnavailable as exc:
                last_error = str(exc)
                continue
            if not parsed["action"].get("tool_name"):
                last_error = "regenerated_action_missing_tool"
                continue
            return RegenerationResult(
                ok=True,
                reasoning=parsed["reasoning"],
                plan=parsed["plan"],
                action=parsed["action"],
                provider=getattr(self.provider, "name", "unknown"),
                attempts=attempts,
                elapsed_ms=(time.monotonic() - started) * 1000.0,
                timed_out=False,
                error=None,
                raw=outcome["text"],
            )

        return RegenerationResult(
            ok=False,
            provider=getattr(self.provider, "name", "unknown"),
            attempts=attempts,
            elapsed_ms=(time.monotonic() - started) * 1000.0,
            timed_out=timed_out,
            error=last_error or "regeneration_failed",
        )

    # -------------------------------------------------------------- internals
    def _complete_bounded(self, prompt: str, remaining_s: float) -> Dict[str, Any]:
        """Run provider.complete in a worker thread with a hard join bound."""
        box: Dict[str, Any] = {"text": None, "error": None, "timed_out": False}

        def _run() -> None:
            try:
                box["text"] = self.provider.complete(
                    prompt, timeout_s=max(0.1, remaining_s)
                )
            except LLMUnavailable as exc:
                box["error"] = str(exc)
            except Exception as exc:  # provider bugs must fail closed too
                box["error"] = f"provider_error:{exc}"

        worker = threading.Thread(target=_run, daemon=True)
        worker.start()
        worker.join(max(0.001, remaining_s))
        if worker.is_alive():
            box["timed_out"] = True
            box["error"] = "sandbox_replay_timeout"
        return box
