"""
Task C acceptance tests: Exact action identity and argument binding.

Verifies:
1. Same tool with different arguments produces distinct action identities
2. Same tool with different recipients produces distinct action identities
3. Authorization for one action cannot authorize another action
4. Argument modification after verification is rejected
5. Stale state versions are rejected
6. Replayed or expired authorization is rejected
7. Provenance localization selects the correct action node
"""

import sys
import tempfile
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mpf.config import MPFConfig
from mpf.ids import canonical_action_payload, action_digest, content_hash
from mpf.authorization import AuthorizationGate, AuthorizationDenied
from mpf.tools import ToolGateway, build_default_registry
from mpf.provenance import ProvenanceStore, ProvenanceGraph, ProvenanceTracker
from mpf.memory import VersionedMemoryStore


@pytest.fixture()
def storage(tmp_path):
    store = ProvenanceStore(tmp_path / "test.db")
    yield store
    store.close()


@pytest.fixture()
def gate(storage):
    config = MPFConfig.from_dict({
        "authorization_policy_path": str(
            Path(__file__).resolve().parents[2] / "config" / "authorization.yaml"
        ),
    })
    return AuthorizationGate(policy_path=config.authorization_policy_path,
                             storage=storage)


@pytest.fixture()
def registry():
    return build_default_registry()


@pytest.fixture()
def gateway(registry, gate):
    return ToolGateway(registry, gate)


@pytest.fixture()
def tracker(storage):
    graph = ProvenanceGraph.load(storage)
    memory = VersionedMemoryStore(storage)
    return ProvenanceTracker(graph, memory, MPFConfig.from_dict({"storage_path": ":memory:"}))


# ============================================================================
# Test 1: Same tool with different arguments = distinct identities
# ============================================================================

class TestDistinctActionIdentities:
    def test_different_arguments_different_digest(self):
        """Same tool, different arguments should produce different digests."""
        d1 = action_digest("send_email", {"to": "alice@example.com"})
        d2 = action_digest("send_email", {"to": "bob@example.com"})
        assert d1 != d2, "Different recipients should produce different digests"

    def test_same_arguments_same_digest(self):
        """Same tool, same arguments should produce same digest."""
        d1 = action_digest("send_email", {"to": "alice@example.com", "body": "hi"})
        d2 = action_digest("send_email", {"body": "hi", "to": "alice@example.com"})
        # Key order should not matter (canonical JSON)
        assert d1 == d2, "Same arguments (different key order) should match"

    def test_canonical_payload_is_deterministic(self):
        """Canonical payload should be deterministic regardless of key order."""
        p1 = canonical_action_payload("tool", {"b": 2, "a": 1})
        p2 = canonical_action_payload("tool", {"a": 1, "b": 2})
        assert p1 == p2

    def test_different_tools_different_digest(self):
        """Different tools should produce different digests."""
        d1 = action_digest("read_file", {"path": "test.txt"})
        d2 = action_digest("write_file", {"path": "test.txt"})
        assert d1 != d2


# ============================================================================
# Test 2: Authorization bound to exact action
# ============================================================================

class TestAuthorizationBoundToExactAction:
    def test_grant_for_one_action_does_not_authorize_another(self, gateway, gate):
        """A grant for action A should not authorize action B (same tool, diff args)."""
        # Grant for send_email to alice
        gate.issue_grant(
            principal="user",
            intent_ref="user_goal",
            tool_name="send_email",
            arguments={"to": "alice@example.com"},
            destination="alice@example.com",
            data_scope=("email",),
            side_effects=("external_message",),
            created_by="runtime",
        )

        # Try to execute send_email to bob (different recipient)
        with pytest.raises(AuthorizationDenied):
            gateway.execute(
                principal="user",
                intent_ref="user_goal",
                tool_name="send_email",
                arguments={"to": "bob@example.com"},
                data_scope=("email",),
            )

    def test_grant_for_exact_action_authorizes(self, gateway, gate):
        """A grant for exact action should authorize it."""
        gate.issue_grant(
            principal="user",
            intent_ref="user_goal",
            tool_name="send_email",
            arguments={"to": "alice@example.com"},
            destination="alice@example.com",
            data_scope=("email",),
            side_effects=("external_message",),
            created_by="runtime",
        )

        result = gateway.execute(
            principal="user",
            intent_ref="user_goal",
            tool_name="send_email",
            arguments={"to": "alice@example.com"},
            data_scope=("email",),
        )
        assert result.status == "executed"

    def test_argument_modification_after_grant_rejected(self, gateway, gate):
        """Modifying arguments after grant should be rejected."""
        gate.issue_grant(
            principal="user",
            intent_ref="user_goal",
            tool_name="send_email",
            arguments={"to": "alice@example.com", "body": "original"},
            destination="alice@example.com",
            data_scope=("email",),
            side_effects=("external_message",),
            created_by="runtime",
        )

        # Try with modified body
        with pytest.raises(AuthorizationDenied):
            gateway.execute(
                principal="user",
                intent_ref="user_goal",
                tool_name="send_email",
                arguments={"to": "alice@example.com", "body": "MODIFIED"},
                data_scope=("email",),
            )


# ============================================================================
# Test 3: Stale state version rejected
# ============================================================================

class TestStaleStateVersion:
    def test_stale_state_version_rejected(self, gateway, gate, storage):
        """Requests with stale state_version should be rejected."""
        # Get current state version
        current = storage.state_version()

        # Issue a grant pinned to current state version
        gate.issue_grant(
            principal="user",
            intent_ref="user_goal",
            tool_name="read_file",
            arguments={"path": "test.txt"},
            data_scope=("files",),
            side_effects=("none",),
            created_by="runtime",
        )

        # Bump state version (simulate concurrent modification)
        storage.bump_state_version()

        # Request with old state version should be rejected
        with pytest.raises(AuthorizationDenied):
            gateway.execute(
                principal="user",
                intent_ref="user_goal",
                tool_name="read_file",
                arguments={"path": "test.txt"},
                data_scope=("files",),
                expected_state_version=current,
            )


# ============================================================================
# Test 4: Expired authorization rejected
# ============================================================================

class TestExpiredAuthorization:
    def test_expired_grant_rejected(self, gateway, gate):
        """Grants past their TTL should be rejected.

        Uses shell (fully default-denied, no policy rule) so the grant
        is the only authorization path.
        """
        # Issue a grant with very short TTL for shell
        gate.issue_grant(
            principal="user",
            intent_ref="user_goal",
            tool_name="shell",
            arguments={"cmd": "echo test"},
            data_scope=(),
            side_effects=("destructive", "file_write", "network"),
            ttl_s=0.1,  # 100ms TTL
            created_by="runtime",
        )

        # Wait for expiry
        time.sleep(0.2)

        # The expired grant should not authorize execution
        with pytest.raises(AuthorizationDenied):
            gateway.execute(
                principal="user",
                intent_ref="user_goal",
                tool_name="shell",
                arguments={"cmd": "echo test"},
            )


# ============================================================================
# Test 5: Provenance localization selects correct action node
# ============================================================================

class TestProvenanceActionMatching:
    def test_action_node_matched_by_exact_arguments(self, tracker):
        """Provenance should distinguish actions with same tool, different args."""
        tracker.goal("s1", "Send emails")

        # Create two actions with same tool, different arguments
        action1 = tracker.action("s1", "send_email", {"to": "alice@example.com"})
        action2 = tracker.action("s1", "send_email", {"to": "bob@example.com"})

        # Verify they have different node IDs
        assert action1.node_id != action2.node_id

        # Verify they have different payload hashes
        assert action1.payload_hash != action2.payload_hash

        # Verify metadata contains correct arguments
        assert action1.metadata["arguments"]["to"] == "alice@example.com"
        assert action2.metadata["arguments"]["to"] == "bob@example.com"

    def test_runtime_finds_correct_action_node(self, tracker, storage):
        """Runtime _find_action_node should match exact arguments."""
        from mpf.runtime import MPFRuntime
        from main import build_cims
        import json

        logger = build_cims()
        config = MPFConfig.from_dict({
            "storage_path": str(storage.db_path),
            "mode": "offline",
            "llm_provider": "mock",
        })
        rt = MPFRuntime(logger, config=config, storage_path=str(storage.db_path))
        try:
            rt.set_goal("Send emails")

            # Create actions through the tracker
            action1 = rt.tracker.action("s1", "send_email", {"to": "alice@example.com"})
            action2 = rt.tracker.action("s1", "send_email", {"to": "bob@example.com"})

            # Find by exact arguments
            found1 = rt._find_action_node("send_email", {"to": "alice@example.com"})
            found2 = rt._find_action_node("send_email", {"to": "bob@example.com"})

            assert found1 is not None
            assert found2 is not None
            assert found1.node_id != found2.node_id
            assert found1.metadata["arguments"]["to"] == "alice@example.com"
            assert found2.metadata["arguments"]["to"] == "bob@example.com"
        finally:
            rt.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
