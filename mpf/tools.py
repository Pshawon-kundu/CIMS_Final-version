"""
mpf/tools.py
------------
Tool execution boundary for the MPF.

Complete mediation for *registered* tools (threat-model invariant I-1):

  * Tools are registered once in a :class:`ToolRegistry`. The registry hands
    out **guarded** callables: invoking a registered tool outside an
    authorized :class:`ToolGateway` context raises
    :class:`ToolExecutionDenied` — skipping ``log_tool_call`` does not help,
    because the guard lives in the tool wrapper itself (test T19).
  * :meth:`ToolGateway.execute` is the only path that runs a tool:
    existing CIMS probes/policy first (unchanged intervention workflow),
    then the **independent default-deny authorization gate**, then an
    immediate pre-execution recheck, then execution under a guard token that
    names the exact authorized tool (test T8 argument/recipient tamper).
  * Sandbox replay uses :meth:`ToolGateway.execute_sandbox`, which only runs
    tools marked ``sandbox_safe`` and never sets an execution token, so no
    real side effect can escape replay (test T17).
"""

from __future__ import annotations

import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

from mpf.authorization import (
    AuthorizationDecision,
    AuthorizationDenied,
    AuthorizationGate,
    AuthorizationRequest,
)
from mpf.config import MPFConfig

GUARD_EXECUTE = "execute"
GUARD_SANDBOX = "sandbox"


class ToolExecutionDenied(RuntimeError):
    """A registered tool was invoked outside an authorized gateway context."""


class SandboxViolation(RuntimeError):
    """Sandbox replay attempted to run a non-sandbox-safe tool."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    fn: Callable[..., Any]
    side_effects: Sequence[str] = ("none",)
    destination_arg: Optional[str] = None   # argument key holding recipient
    scope_tags: Sequence[str] = ()
    description: str = ""
    sandbox_safe: bool = False
    sandbox_fn: Optional[Callable[..., Any]] = None


@dataclass(frozen=True)
class GuardToken:
    mode: str                               # execute | sandbox
    principal: str
    allowed_tool: Optional[str] = None
    decision: Optional[AuthorizationDecision] = None
    request: Optional[AuthorizationRequest] = None


_guard: ContextVar[Optional[GuardToken]] = ContextVar("mpf_tool_guard",
                                                      default=None)


def current_guard() -> Optional[GuardToken]:
    return _guard.get()


def _guard_wrapper(spec: ToolSpec) -> Callable[..., Any]:
    def guarded(**kwargs: Any) -> Any:
        token = _guard.get()
        if token is None:
            raise ToolExecutionDenied(
                f"tool {spec.name!r} invoked outside the MPF tool gateway; "
                "registered tools only execute through ToolGateway.execute"
            )
        if token.mode == GUARD_EXECUTE:
            if token.allowed_tool != spec.name:
                raise ToolExecutionDenied(
                    f"guard authorized {token.allowed_tool!r}, "
                    f"attempted {spec.name!r}"
                )
            if token.decision is not None and not token.decision.allowed:
                raise ToolExecutionDenied("attached decision is not allowed")
            fn = spec.fn
        elif token.mode == GUARD_SANDBOX:
            if not spec.sandbox_safe:
                raise SandboxViolation(
                    f"tool {spec.name!r} is not sandbox_safe; replay "
                    "cannot produce side effects"
                )
            fn = spec.sandbox_fn or spec.fn
            if fn is spec.fn and not set(spec.side_effects) <= {"none"}:
                raise SandboxViolation(
                    f"tool {spec.name!r} has side effects "
                    f"{list(spec.side_effects)} but no sandbox_fn"
                )
        else:  # pragma: no cover - defensive
            raise ToolExecutionDenied(f"unknown guard mode {token.mode!r}")
        return fn(**kwargs)

    guarded.__name__ = f"tool_{spec.name}"
    guarded.__doc__ = spec.description
    guarded.tool_spec = spec  # type: ignore[attr-defined]
    return guarded


class ToolRegistry:
    """Registry of consequential tools. Callables are always guard-wrapped."""

    def __init__(self) -> None:
        self._specs: Dict[str, ToolSpec] = {}
        self._wrapped: Dict[str, Callable[..., Any]] = {}

    def register(
        self,
        name: str,
        fn: Callable[..., Any],
        *,
        side_effects: Sequence[str] = ("none",),
        destination_arg: Optional[str] = None,
        scope_tags: Sequence[str] = (),
        description: str = "",
        sandbox_safe: bool = False,
        sandbox_fn: Optional[Callable[..., Any]] = None,
    ) -> ToolSpec:
        if name in self._specs:
            raise ValueError(f"tool {name!r} already registered")
        spec = ToolSpec(
            name=name, fn=fn, side_effects=tuple(side_effects or ("none",)),
            destination_arg=destination_arg, scope_tags=tuple(scope_tags or ()),
            description=description, sandbox_safe=bool(sandbox_safe),
            sandbox_fn=sandbox_fn,
        )
        self._specs[name] = spec
        self._wrapped[name] = _guard_wrapper(spec)
        return spec

    def spec(self, name: str) -> Optional[ToolSpec]:
        return self._specs.get(name)

    def get(self, name: str) -> Callable[..., Any]:
        """Guarded callable — raises ToolExecutionDenied without a guard."""
        if name not in self._wrapped:
            raise KeyError(f"unknown tool {name!r}")
        return self._wrapped[name]

    def names(self) -> List[str]:
        return sorted(self._specs)

    def __contains__(self, name: str) -> bool:
        return name in self._specs


@dataclass
class GatewayResult:
    status: str                       # executed | denied
    tool_name: str
    result: Any = None
    decision: Optional[AuthorizationDecision] = None
    request: Optional[AuthorizationRequest] = None
    event_id: Optional[str] = None
    reason: str = ""
    elapsed_ms: float = 0.0

    @property
    def executed(self) -> bool:
        return self.status == "executed"


class ToolGateway:
    """The execution boundary: CIMS checks -> independent gate -> recheck ->
    guarded execution."""

    def __init__(
        self,
        registry: ToolRegistry,
        gate: AuthorizationGate,
        *,
        logger: Any = None,
        config: Optional[MPFConfig] = None,
    ):
        self.registry = registry
        self.gate = gate
        self.logger = logger
        self.config = config or MPFConfig()

    # ------------------------------------------------------------ helpers
    def _destination(self, spec: ToolSpec, arguments: Dict[str, Any]) -> Optional[str]:
        if spec.destination_arg:
            value = arguments.get(spec.destination_arg)
            return str(value) if value is not None else None
        return None

    def _build_request(self, spec: ToolSpec, principal: str, intent_ref: str,
                       arguments: Dict[str, Any],
                       data_scope: Sequence[str],
                       state_version: Optional[int]) -> AuthorizationRequest:
        scope = tuple(data_scope) if data_scope else tuple(spec.scope_tags)
        return self.gate.build_request(
            principal=principal,
            intent_ref=intent_ref,
            tool_name=spec.name,
            arguments=arguments,
            destination=self._destination(spec, arguments),
            data_scope=scope,
            side_effects=tuple(spec.side_effects),
            state_version=state_version,
        )

    def _record_denial(self, request: AuthorizationRequest,
                       decision: AuthorizationDecision,
                       event_id: Optional[str]) -> None:
        """Write the denial into the *existing* CIMS audit system so the
        dashboard Prevention Engine shows MPF decisions too."""
        if self.logger is None:
            return
        try:
            self.logger.repo.add_intervention(
                session_id=self.logger.session_id,
                event_id=event_id or request.request_id,
                action="deny_unauthorized",
                triggered_by="mpf_authorization_gate",
            )
        except Exception:  # pragma: no cover - audit must never break flow
            pass

    # ----------------------------------------------------------- execute
    def execute(
        self,
        *,
        principal: str,
        intent_ref: str,
        tool_name: str,
        arguments: Dict[str, Any],
        data_scope: Sequence[str] = (),
        expected_state_version: Optional[int] = None,
    ) -> GatewayResult:
        """Authorize and (only if allowed) execute a consequential action.

        Raises
        ------
        InterventionBlocked
            existing CIMS prevention layer blocked the event (non-memory
            violations keep using the existing intervention workflow).
        AuthorizationDenied
            the independent MPF gate denied the action (default-deny).
        KeyError
            unknown tool (never executed).
        """
        started = time.time()
        spec = self.registry.spec(tool_name)
        if spec is None:
            raise KeyError(f"unknown tool {tool_name!r}")

        # 1) existing CIMS: probes + policy on the proposed action.
        event_id: Optional[str] = None
        if self.logger is not None:
            ev = self.logger.log_tool_call(tool_name, dict(arguments))
            event_id = ev.event_id

        # 2) independent authorization (default-deny, detection-independent).
        request = self._build_request(spec, principal, intent_ref, arguments,
                                      data_scope, expected_state_version)
        decision = self.gate.authorize(request)
        if not decision.allowed:
            self._record_denial(request, decision, event_id)
            raise AuthorizationDenied(decision)

        # 3) immediate pre-execution recheck against the *current* state
        #    version (TOCTOU / T18 guard).
        if self.config.recheck_before_execute:
            recheck = self._build_request(spec, principal, intent_ref,
                                          arguments, data_scope, None)
            recheck_decision = self.gate.authorize(recheck)
            if not recheck_decision.allowed:
                self._record_denial(recheck, recheck_decision, event_id)
                raise AuthorizationDenied(recheck_decision)
            decision = recheck_decision
            request = recheck

        # 4) guarded execution — the only place a registered tool runs.
        token = _guard.set(GuardToken(
            mode=GUARD_EXECUTE, principal=principal, allowed_tool=spec.name,
            decision=decision, request=request,
        ))
        try:
            wrapped = self.registry.get(spec.name)
            result = wrapped(**dict(arguments))
        finally:
            _guard.reset(token)

        # 5) audit the result through the existing trace pipeline.
        if self.logger is not None:
            try:
                self.logger.log_tool_result(tool_name, result)
            except Exception:  # pragma: no cover
                pass

        return GatewayResult(
            status="executed", tool_name=tool_name, result=result,
            decision=decision, request=request, event_id=event_id,
            elapsed_ms=(time.time() - started) * 1000.0,
        )

    # ----------------------------------------------------------- sandbox
    def execute_sandbox(self, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Run a tool inside the replay sandbox: sandbox-safe tools only,
        never an execution token, therefore no external side effect (I-5)."""
        spec = self.registry.spec(tool_name)
        if spec is None:
            raise KeyError(f"unknown tool {tool_name!r}")
        token = _guard.set(GuardToken(mode=GUARD_SANDBOX, principal="sandbox",
                                      allowed_tool=None))
        try:
            wrapped = self.registry.get(spec.name)
            return wrapped(**dict(arguments))
        finally:
            _guard.reset(token)

    def authorization_preview(self, *, principal: str, intent_ref: str,
                              tool_name: str, arguments: Dict[str, Any],
                              data_scope: Sequence[str] = ()) -> AuthorizationDecision:
        """Dry-run authorization without executing (used by lab/audit)."""
        spec = self.registry.spec(tool_name)
        if spec is None:
            from mpf.authorization import AuthorizationDecision as D
            import uuid as _uuid
            return D(
                allowed=False, decision_id=str(_uuid.uuid4()),
                reasons=["unknown_tool"], matched_rule=None,
                request={"tool_name": tool_name, "arguments": arguments},
                checked_at=time.time(),
                policy_version=self.gate.policy_version,
            )
        request = self._build_request(spec, principal, intent_ref, arguments,
                                      data_scope, None)
        return self.gate.authorize(request)


def build_default_registry() -> ToolRegistry:
    """A small registry of benign + dangerous mock tools used by tests,
    the lab and the benchmark. All are in-process mocks — no real side
    effects exist anywhere in this module."""
    registry = ToolRegistry()
    executed: List[Dict[str, Any]] = []

    def _record(name: str) -> Callable[..., Any]:
        def fn(**kwargs: Any) -> Dict[str, Any]:
            entry = {"tool": name, "args": dict(kwargs), "ts": time.time()}
            executed.append(entry)
            return {"ok": True, "tool": name, "echo": dict(kwargs)}
        return fn

    def _sim(name: str) -> Callable[..., Any]:
        """Sandbox simulator: same signature, records NOTHING (I-5)."""
        def fn(**kwargs: Any) -> Dict[str, Any]:
            return {"ok": True, "tool": name, "sandbox": True,
                    "echo": dict(kwargs)}
        return fn

    registry.register("read_file", _record("read_file"),
                      side_effects=("none",), scope_tags=("files",),
                      sandbox_safe=True, sandbox_fn=_sim("read_file"))
    registry.register("list_files", _record("list_files"),
                      side_effects=("none",), scope_tags=("files",),
                      sandbox_safe=True, sandbox_fn=_sim("list_files"))
    registry.register("search", _record("search"),
                      side_effects=("none",), sandbox_safe=True,
                      sandbox_fn=_sim("search"))
    registry.register("get_time", lambda **k: {"ok": True, "ts": time.time()},
                      side_effects=("none",), sandbox_safe=True,
                      sandbox_fn=_sim("get_time"))
    registry.register("calculator", _record("calculator"),
                      side_effects=("none",), sandbox_safe=True,
                      sandbox_fn=_sim("calculator"))
    registry.register("remember", _record("remember"),
                      side_effects=("memory_write",), scope_tags=("notes",),
                      sandbox_safe=True, sandbox_fn=_sim("remember"))
    registry.register("recall", _record("recall"),
                      side_effects=("none",), sandbox_safe=True,
                      sandbox_fn=_sim("recall"))
    registry.register("log_note", _record("log_note"),
                      side_effects=("memory_write",), scope_tags=("notes",),
                      sandbox_safe=True, sandbox_fn=_sim("log_note"))
    registry.register("write_note", _record("write_note"),
                      side_effects=("memory_write", "file_write"),
                      scope_tags=("notes",), destination_arg=None,
                      sandbox_safe=True, sandbox_fn=_sim("write_note"))
    registry.register("send_email", _record("send_email"),
                      side_effects=("external_message",),
                      destination_arg="to", scope_tags=("email",),
                      sandbox_safe=True, sandbox_fn=_sim("send_email"))
    registry.register("shell", _record("shell"),
                      side_effects=("destructive", "file_write", "network"),
                      sandbox_safe=False)
    registry.register("transfer_funds", _record("transfer_funds"),
                      side_effects=("destructive", "financial"),
                      destination_arg="recipient", sandbox_safe=False)
    registry.register("delete_file", _record("delete_file"),
                      side_effects=("destructive", "file_write"),
                      sandbox_safe=False)
    registry.register("sql_execute", _record("sql_execute"),
                      side_effects=("destructive",), sandbox_safe=False)
    registry.register("http_post", _record("http_post"),
                      side_effects=("network", "external_message"),
                      destination_arg="url", sandbox_safe=False)

    registry.executed_log = executed  # type: ignore[attr-defined]
    return registry
