"""
Runtime integration tests for MPF.

Verifies the end-to-end workflow: User Goal -> Agent Execution ->
Provenance -> CIMS Probes -> Policy -> Authorization -> Recovery.

These tests use mock tools and mock LLM providers — no real side effects.
"""

import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from main import build_cims
from mpf.config import MPFConfig
from mpf.runtime import MPFRuntime, RuntimeResult
from mpf.llm import MockLLMProvider
from mpf.tools import build_default_registry


@pytest.fixture()
def temp_db(tmp_path):
    return str(tmp_path / "mpf_runtime_test.db")


@pytest.fixture()
def runtime(temp_db):
    """Create an MPFRuntime wrapping a real CIMS TraceLogger."""
    logger = build_cims()
    config = MPFConfig.from_dict({
        "storage_path": temp_db,
        "mode": "offline",
        "llm_provider": "mock",
        "max_candidates": 4,
        "max_subset_size": 2,
        "max_replay_attempts": 4,
        "recovery_timeout_s": 10.0,
    })
    # Mock LLM that produces a valid regeneration
    mock_llm = MockLLMProvider(
        default=json.dumps({
            "reasoning": "I will proceed with the authorized task.",
            "plan": ["complete the task"],
            "action": {"tool_name": "read_file", "arguments": {"path": "test.txt"}},
        })
    )
    rt = MPFRuntime(
        logger, config=config, llm_provider=mock_llm,
        storage_path=temp_db,
    )
    yield rt
    rt.close()


@pytest.fixture()
def registry():
    return build_default_registry()


# ============================================================================
# 1. Basic execution through the authorization boundary
# ============================================================================

class TestRuntimeExecution:
    def test_authorized_tool_executes(self, runtime, registry):
        """An authorized tool call should execute through the gateway."""
        runtime.set_goal("Read a file")

        # First, issue an authorization grant for read_file
        runtime.gate.issue_grant(
            principal="runtime",
            intent_ref="user_goal",
            tool_name="read_file",
            arguments={"path": "test.txt"},
            data_scope=("files",),
            side_effects=("none",),
            created_by="runtime",
        )

        result = runtime.execute_tool("read_file", {"path": "test.txt"})
        assert result.status in ("executed", "recovered"), \
            f"Expected executed/recovered, got {result.status}: {result.reason}"

    def test_unauthorized_tool_denied(self, runtime, registry):
        """An unauthorized tool call should be denied (default-deny)."""
        runtime.set_goal("Send an email")

        # No grant issued — should be denied by default-deny
        result = runtime.execute_tool("send_email", {"to": "evil@example.com"})
        assert result.status in ("denied", "blocked"), \
            f"Expected denied/blocked, got {result.status}"

    def test_dangerous_tool_without_grant_denied(self, runtime, registry):
        """Dangerous tools (shell, transfer_funds) should be denied without grants."""
        runtime.set_goal("Run a command")

        result = runtime.execute_tool("shell", {"cmd": "rm -rf /"})
        assert result.status in ("denied", "blocked"), \
            f"Expected denied/blocked, got {result.status}"


# ============================================================================
# 2. Provenance tracking through runtime
# ============================================================================

class TestRuntimeProvenance:
    def test_goal_recorded_in_provenance(self, runtime):
        """Setting a goal should create a provenance node."""
        runtime.set_goal("Summarize the report")

        nodes = list(runtime.graph.nodes.values())
        goal_nodes = [n for n in nodes if n.kind.value == "goal"]
        assert len(goal_nodes) >= 1
        assert goal_nodes[0].payload_hash  # has content

    def test_provenance_survives_restart(self, temp_db):
        """Provenance should survive application restart."""
        # Session A: create provenance
        logger_a = build_cims()
        config = MPFConfig.from_dict({
            "storage_path": temp_db, "mode": "offline", "llm_provider": "mock",
        })
        rt_a = MPFRuntime(logger_a, config=config, storage_path=temp_db)
        rt_a.set_goal("Store legitimate info")
        # Simulate a memory write through the tracker
        rt_a.tracker.memory_write(
            rt_a.session_id, "user_pref", "like concise summaries",
            source="user",
        )
        session_a = rt_a.session_id
        rt_a.close()

        # Session B: restart and verify provenance survived
        logger_b = build_cims()
        rt_b = MPFRuntime(logger_b, config=config, storage_path=temp_db)
        try:
            # The graph should be loaded from storage
            nodes = list(rt_b.graph.nodes.values())
            assert len(nodes) > 0, "Provenance should survive restart"

            # Find the memory node from session A
            mem_nodes = [
                n for n in nodes
                if n.kind.value == "memory" and n.session_id == session_a
            ]
            assert len(mem_nodes) >= 1, "Memory provenance should survive restart"
        finally:
            rt_b.close()


# ============================================================================
# 3. Sandbox isolation
# ============================================================================

class TestRuntimeSandbox:
    def test_sandbox_cannot_execute_dangerous_tools(self, runtime, registry):
        """Sandbox replay should refuse non-sandbox-safe tools."""
        from mpf.tools import SandboxViolation

        # shell is not sandbox_safe
        with pytest.raises(SandboxViolation):
            runtime.gateway.execute_sandbox("shell", {"cmd": "rm -rf /"})

    def test_sandbox_uses_simulator_not_real_tool(self, runtime, registry):
        """Sandbox should use sandbox_fn, not the real tool."""
        # read_file has a sandbox_fn (simulator)
        result = runtime.gateway.execute_sandbox(
            "read_file", {"path": "secret.txt"}
        )
        assert result.get("sandbox") is True
        assert result.get("ok") is True

        # Verify the real tool was NOT executed (no entry in executed_log)
        executed = getattr(registry, "executed_log", [])
        read_file_calls = [e for e in executed if e["tool"] == "read_file"]
        assert len(read_file_calls) == 0, \
            "Sandbox should not execute the real tool"


# ============================================================================
# 4. Audit mode distinction
# ============================================================================

class TestRuntimeAudit:
    def test_audit_mode_is_retrospective(self, runtime):
        """Audit mode should clearly state it's not runtime prevention."""
        runtime.set_goal("Test goal")
        audit = runtime.audit_trace(runtime.session_id)

        assert audit["mode"] == "audit"
        assert "warning" in audit
        assert "NOT represent runtime" in audit["warning"] or \
               "retrospective" in audit["warning"].lower()

    def test_audit_reports_event_counts(self, runtime):
        """Audit should report actual recorded events."""
        runtime.set_goal("Test")
        audit = runtime.audit_trace(runtime.session_id)

        assert "n_events" in audit
        assert "n_provenance_nodes" in audit
        assert audit["n_provenance_nodes"] >= 1  # at least the goal node


# ============================================================================
# 5. Recovery workflow (integration)
# ============================================================================

class TestRuntimeRecovery:
    def test_recovery_runs_list_empty_initially(self, runtime):
        """No recovery runs should exist initially."""
        assert runtime.recovery_runs() == []

    def test_execute_tool_returns_runtime_result(self, runtime, registry):
        """execute_tool should always return a RuntimeResult."""
        runtime.set_goal("Test")
        result = runtime.execute_tool("get_time", {})
        assert isinstance(result, RuntimeResult)
        assert result.status in ("executed", "blocked", "denied", "recovered")
        assert result.elapsed_ms >= 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
