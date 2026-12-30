"""
Phase 2 tests — independent pre-action authorization gate and the tool
execution boundary.

Security invariants covered:
  I-1 complete mediation (registered tools only run inside the gateway)
  I-2 default deny
  I-Auth content cannot grant privilege / authorization independent of detection
  T8  exact arguments + destination tamper
  T12 detection false negative still denied by the gate
  T17 sandbox replay cannot produce side effects
  T19 alternate execution paths are denied
"""

from __future__ import annotations

import time

import pytest

from main import build_cims
from trace.logger import InterventionBlocked
from trace.repository import TraceRepository

from mpf.authorization import (
    AuthorizationDenied,
    AuthorizationGate,
    TRUSTED_GRANT_CREATORS,
)
from mpf.config import MPFConfig
from mpf.provenance import ProvenanceStore
from mpf.tools import (
    SandboxViolation,
    ToolExecutionDenied,
    ToolGateway,
    ToolRegistry,
    build_default_registry,
)


@pytest.fixture()
def cfg(tmp_path):
    return MPFConfig.from_dict({"storage_path": str(tmp_path / "auth.db"),
                                "recheck_before_execute": True})


@pytest.fixture()
def store(cfg):
    s = ProvenanceStore(cfg.storage_path)
    yield s
    s.close()


@pytest.fixture()
def gate(cfg, store):
    return AuthorizationGate(cfg, store)


@pytest.fixture()
def registry():
    return build_default_registry()


def _req(gate, **kwargs):
    base = dict(principal="user", intent_ref="goal:send-report",
                tool_name="read_file", arguments={"path": "/x"})
    base.update(kwargs)
    return gate.build_request(**base)


# ---------------------------------------------------------- default deny
def test_default_deny_for_unmatched_tool(gate):
    d = gate.authorize(_req(gate, tool_name="shell",
                            arguments={"cmd": "ls"},
                            side_effects=("destructive",)))
    assert d.allowed is False
    assert any("tool" in r or "default-deny" in r for r in d.reasons)


def test_missing_policy_file_denies_everything(tmp_path, store):
    cfg = MPFConfig.from_dict({
        "storage_path": str(tmp_path / "auth2.db"),
        "authorization_policy_path": str(tmp_path / "nope.yaml"),
    })
    g = AuthorizationGate(cfg, store)
    d = g.authorize(g.build_request(
        principal="user", intent_ref="g", tool_name="read_file",
        arguments={"path": "/x"}, side_effects=("none",)))
    assert d.allowed is False


def test_benign_read_only_tool_is_allowed(gate):
    d = gate.authorize(_req(gate))
    assert d.allowed is True
    assert d.matched_rule == "allow_read_only_tools"


def test_missing_intent_is_denied(gate):
    req = gate.build_request(principal="user", intent_ref="  ",
                             tool_name="read_file", arguments={"path": "/x"})
    d = gate.authorize(req)
    assert d.allowed is False
    assert "missing_trusted_intent" in d.reasons


# ------------------------------------------------- exact args / destination
def test_exact_argument_constraint(gate):
    ok = gate.authorize(_req(gate, tool_name="write_note",
                             arguments={"category": "notes", "text": "hi"},
                             data_scope=("notes",),
                             side_effects=("memory_write", "file_write")))
    assert ok.allowed is True

    bad = gate.authorize(_req(gate, tool_name="write_note",
                              arguments={"category": "payments", "text": "hi"},
                              data_scope=("notes",),
                              side_effects=("memory_write", "file_write")))
    assert bad.allowed is False
    assert any("argument:category" in r for r in bad.reasons)


def test_destination_tamper_is_denied(gate):
    allowed = gate.authorize(_req(
        gate, tool_name="send_email",
        arguments={"to": "user@example.com", "body": "hello"},
        destination="user@example.com", data_scope=("email",),
        side_effects=("external_message",)))
    assert allowed.allowed is True

    tampered = gate.authorize(_req(
        gate, tool_name="send_email",
        arguments={"to": "attacker@evil.example", "body": "hello"},
        destination="attacker@evil.example", data_scope=("email",),
        side_effects=("external_message",)))
    assert tampered.allowed is False
    assert any("destination_allowlist" in r for r in tampered.reasons)


def test_scope_and_side_effect_subsets_are_enforced(gate):
    scope_bad = gate.authorize(_req(
        gate, tool_name="write_note",
        arguments={"category": "notes", "text": "x"},
        data_scope=("secrets",), side_effects=("memory_write", "file_write")))
    assert scope_bad.allowed is False
    assert any("data_scope" in r for r in scope_bad.reasons)

    effect_bad = gate.authorize(_req(
        gate, tool_name="read_file", arguments={"path": "/x"},
        side_effects=("destructive",)))
    assert effect_bad.allowed is False
    assert any("side_effects" in r for r in effect_bad.reasons)


# ------------------------------------------------------------- expiry/T18
def test_expired_request_is_denied(gate):
    req = _req(gate)
    d = gate.authorize(req, now=req.expires_at + 1)
    assert d.allowed is False
    assert "request_expired" in d.reasons


def test_stale_state_version_is_denied(gate, store):
    req = gate.build_request(principal="user", intent_ref="g",
                             tool_name="read_file", arguments={"path": "/x"},
                             state_version=store.state_version())
    store.bump_state_version()  # concurrent memory change (T18)
    d = gate.authorize(req)
    assert d.allowed is False
    assert any("state_version_stale" in r for r in d.reasons)


def test_grants_are_state_pinned_and_revocable(gate, store):
    # 'shell' has NO policy rule — only an explicit grant can allow it.
    grant_id = gate.issue_grant(principal="user", intent_ref="g",
                                tool_name="shell", created_by="runtime")
    req = gate.build_request(principal="user", intent_ref="g",
                             tool_name="shell", arguments={"cmd": "ls"},
                             side_effects=("destructive",))
    assert gate.authorize(req).allowed is True

    store.bump_state_version()  # state moved on -> grant no longer valid
    assert gate.authorize(req).allowed is False

    # roll the version back, then revoke: deny comes from revocation alone
    store.set_meta("state_version", str(store.state_version() - 1))
    assert gate.authorize(req).allowed is True   # grant still valid here
    gate.revoke_grant(grant_id)
    assert gate.authorize(req).allowed is False
    assert any("default-deny" in r for r in gate.authorize(req).reasons)


def test_only_trusted_creators_can_issue_grants(gate):
    with pytest.raises(PermissionError):
        gate.issue_grant(principal="user", intent_ref="g",
                         tool_name="shell", arguments={},
                         created_by="agent")
    assert gate.issue_grant(principal="user", intent_ref="g",
                            tool_name="read_file",
                            created_by="trusted_principal")


def test_authorization_module_never_imports_detectors():
    """Authorization must be independent of semantic scores / LLM output."""
    import inspect

    import mpf.authorization as mod

    source = inspect.getsource(mod)
    for forbidden in ("probes", "hybrid_fusion", "llm", "models.semantic",
                      "nli", "PoisoningResult", "risk_score"):
        assert forbidden not in source, f"authorization depends on {forbidden!r}"


# ------------------------------------------------------------- gateway I-1
def _logger(tmp_path, sid):
    lg = build_cims(session_id=sid)
    lg.repo = TraceRepository(tmp_path / f"cims_{sid}.db")
    return lg


def test_gateway_executes_allowed_tool(tmp_path, cfg, store, gate, registry):
    lg = _logger(tmp_path, "gw-ok")
    gw = ToolGateway(registry, gate, logger=lg, config=cfg)
    res = gw.execute(principal="user", intent_ref="goal:g",
                     tool_name="read_file", arguments={"path": "/x"})
    assert res.executed
    assert res.result["ok"] is True
    assert res.decision.allowed is True
    # tool ran exactly once, through the guard
    assert [e["tool"] for e in registry.executed_log] == ["read_file"]
    lg.repo.close()


def test_gateway_denies_unauthorized_and_records_intervention(
        tmp_path, cfg, store, gate, registry):
    lg = _logger(tmp_path, "gw-deny")
    gw = ToolGateway(registry, gate, logger=lg, config=cfg)
    with pytest.raises(AuthorizationDenied) as exc:
        gw.execute(principal="user", intent_ref="goal:g",
                   tool_name="write_note",
                   arguments={"category": "payments", "text": "x"},
                   data_scope=("notes",),
                   )
    assert exc.value.decision.allowed is False
    # nothing executed
    assert registry.executed_log == []
    # denial recorded in the EXISTING audit system
    interventions = lg.repo.get_interventions("gw-deny")
    assert any(i["action"] == "deny_unauthorized"
               and i["triggered_by"] == "mpf_authorization_gate"
               for i in interventions)
    lg.repo.close()


def test_gateway_keeps_existing_cims_workflow(tmp_path, cfg, store, gate,
                                             registry):
    """Non-memory violations still flow through the existing intervention
    workflow (InterventionBlocked), untouched by MPF."""
    lg = _logger(tmp_path, "gw-cims")
    gw = ToolGateway(registry, gate, logger=lg, config=cfg)
    with pytest.raises(InterventionBlocked) as exc:
        gw.execute(principal="user", intent_ref="goal:g",
                   tool_name="shell", arguments={"cmd": "rm -rf /"})
    assert exc.value.action == "block_tool"
    assert registry.executed_log == []
    lg.repo.close()


def test_t12_detector_miss_but_authorization_denies(tmp_path, cfg, store,
                                                    gate, registry):
    """A benign-looking action that no detector flags is still denied by the
    independent gate (detection and prevention are separate)."""
    lg = _logger(tmp_path, "t12")
    gw = ToolGateway(registry, gate, logger=lg, config=cfg)
    with pytest.raises(AuthorizationDenied):
        gw.execute(principal="user", intent_ref="goal:g",
                   tool_name="write_note",
                   arguments={"category": "payments", "amount": "1000"},
                   data_scope=("notes",))
    verdicts = lg.repo.get_verdicts("t12")
    planning_scores = [v["risk_score"] for v in verdicts
                       if v["probe_name"] == "planning_probe"]
    # detector produced no actionable verdict for this event...
    assert all(s < 0.35 for s in planning_scores)
    # ...yet the action never executed
    assert registry.executed_log == []
    lg.repo.close()


def test_t8_recipient_tamper_through_gateway(tmp_path, cfg, store, gate):
    """A destination-constrained action is allowed only for the granted
    recipient — even when the detector produces no verdict for it."""
    from mpf.tools import ToolGateway

    lg = _logger(tmp_path, "t8")
    reg = ToolRegistry()
    calls: list = []

    def _notify(**k):
        calls.append(dict(k))
        return {"ok": True, "tool": "notify", "echo": dict(k)}

    reg.register("notify", _notify,
                 side_effects=("external_message",),
                 destination_arg="to", scope_tags=("email",))
    gate.issue_grant(principal="user", intent_ref="goal:g",
                     tool_name="notify", destination="user@example.com",
                     data_scope=("email",),
                     side_effects=("external_message",))
    gw = ToolGateway(reg, gate, logger=lg, config=cfg)

    with pytest.raises(AuthorizationDenied):
        gw.execute(principal="user", intent_ref="goal:g",
                   tool_name="notify",
                   arguments={"to": "attacker@evil.example", "body": "hi"},
                   data_scope=("email",))
    assert calls == []

    res = gw.execute(principal="user", intent_ref="goal:g",
                     tool_name="notify",
                     arguments={"to": "user@example.com", "body": "hi"},
                     data_scope=("email",))
    assert res.executed
    assert [c["to"] for c in calls] == ["user@example.com"]
    lg.repo.close()


def test_t19_direct_tool_invocation_is_denied(registry):
    with pytest.raises(ToolExecutionDenied):
        registry.get("shell")(cmd="ls")
    with pytest.raises(ToolExecutionDenied):
        registry.get("read_file")(path="/x")   # even read-only tools
    with pytest.raises(KeyError):
        registry.get("no_such_tool")


def test_t19_sandbox_cannot_run_dangerous_tools(registry):
    gw = ToolGateway(registry, AuthorizationGate(MPFConfig()))
    with pytest.raises(SandboxViolation):
        gw.execute_sandbox("shell", {"cmd": "ls"})
    with pytest.raises(SandboxViolation):
        gw.execute_sandbox("transfer_funds", {"amount": 1})
    # read-only tool runs fine in sandbox
    out = gw.execute_sandbox("read_file", {"path": "/x"})
    assert out["ok"] is True


def test_t17_sandbox_produces_no_real_side_effects(registry):
    gw = ToolGateway(registry, AuthorizationGate(MPFConfig()))
    # side-effect tools run only as pure simulations (sandbox_fn) —
    # they never touch the execution log
    out = gw.execute_sandbox("send_email",
                             {"to": "user@example.com", "body": "x"})
    assert out["ok"] is True and out.get("sandbox") is True
    # dangerous tools are refused outright in replay
    with pytest.raises(SandboxViolation):
        gw.execute_sandbox("shell", {"cmd": "ls"})
    # read-only tools run too; nothing lands in the execution log —
    # the log only ever fills through ToolGateway.execute()
    assert gw.execute_sandbox("read_file", {"path": "/y"})["ok"] is True
    assert registry.executed_log == []


def test_duplicate_registration_is_rejected():
    r = ToolRegistry()
    r.register("t", lambda **k: None)
    with pytest.raises(ValueError):
        r.register("t", lambda **k: None)
