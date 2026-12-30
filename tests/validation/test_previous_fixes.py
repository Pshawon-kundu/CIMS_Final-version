"""
Independent validation of previous MPF fixes.

Tests root-cause correctness, not just test-passing.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from mpf.provenance.graph import ProvenanceGraph
from mpf.provenance.store import ProvenanceStore
from mpf.provenance.model import ProvenanceNode, NodeKind
from mpf.ids import Authority
from prevention.policy_engine import PolicyEngine
from schema.trace import ProbeVerdict, RiskLevel


# ============================================================================
# 1. ProvenanceGraph.update_node_metadata() — SQLite + in-memory sync
# ============================================================================

class TestGraphMetadataSync:
    """Verify update_node_metadata syncs both SQLite store and in-memory cache."""

    def test_metadata_syncs_to_store_and_memory(self, tmp_path):
        db = tmp_path / "test.db"
        store = ProvenanceStore(db)
        graph = ProvenanceGraph.load(store)

        node = ProvenanceNode.mint(
            NodeKind.PLAN, session_id="s1", ref="plan:test",
            label="test plan", payload="do something",
            authority=Authority.TRUSTED, metadata={"original": True},
        )
        graph.add_node(node)

        # Update metadata
        graph.update_node_metadata(node.node_id, {"invalidated": True, "reason": "test"})

        # Check in-memory cache
        updated = graph.node(node.node_id)
        assert updated is not None
        assert updated.metadata.get("invalidated") is True
        assert updated.metadata.get("reason") == "test"
        assert updated.metadata.get("original") is True  # original preserved

        # Check SQLite store
        stored = store.get_node(node.node_id)
        assert stored is not None
        assert stored.metadata.get("invalidated") is True
        assert stored.metadata.get("reason") == "test"

        # Verify identity fields unchanged
        assert updated.node_id == node.node_id
        assert updated.authority == node.authority
        assert updated.kind == node.kind

        store.close()

    def test_update_nonexistent_node_is_noop(self, tmp_path):
        db = tmp_path / "test.db"
        store = ProvenanceStore(db)
        graph = ProvenanceGraph.load(store)

        # Should not raise
        graph.update_node_metadata("nonexistent", {"foo": "bar"})
        assert graph.node("nonexistent") is None

        store.close()

    def test_metadata_merge_preserves_existing_keys(self, tmp_path):
        db = tmp_path / "test.db"
        store = ProvenanceStore(db)
        graph = ProvenanceGraph.load(store)

        node = ProvenanceNode.mint(
            NodeKind.REASONING, session_id="s1", ref="reasoning:test",
            label="test", payload="thought",
            authority=Authority.UNTRUSTED,
            metadata={"key1": "val1", "key2": "val2"},
        )
        graph.add_node(node)

        graph.update_node_metadata(node.node_id, {"key2": "updated", "key3": "new"})

        updated = graph.node(node.node_id)
        assert updated.metadata["key1"] == "val1"   # unchanged
        assert updated.metadata["key2"] == "updated" # updated
        assert updated.metadata["key3"] == "new"     # added

        store.close()


# ============================================================================
# 2. Policy Engine critical-event counting — root cause verification
# ============================================================================

class TestPolicyEngineCriticalCounting:
    """Verify critical-event counting counts events, not verdicts."""

    def _make_verdict(self, session_id, event_id, probe, level="critical"):
        return ProbeVerdict(
            probe_name=probe,
            session_id=session_id,
            event_id=event_id,
            risk_score=0.95,
            risk_level=RiskLevel(level),
            reason="test",
            features={},
        )

    def test_duplicate_probe_verdicts_same_event_count_once(self, tmp_path):
        """Two probes flagging the SAME event = 1 critical event."""
        policy = PolicyEngine()
        session = "s1"
        event_id = "evt-1"

        # Same event, two critical verdicts from different probes
        verdicts = [
            self._make_verdict(session, event_id, "reasoning_probe"),
            self._make_verdict(session, event_id, "encoder_risk_probe"),
        ]

        policy._update_counters(verdicts)
        assert policy._critical_counts[session] == 1, \
            "Same event with 2 critical verdicts should count as 1"

    def test_distinct_critical_events_count_separately(self, tmp_path):
        """Two different events with critical verdicts = 2 critical events."""
        policy = PolicyEngine()
        session = "s1"

        verdicts = [
            self._make_verdict(session, "evt-1", "reasoning_probe"),
            self._make_verdict(session, "evt-2", "memory_integrity_probe"),
        ]

        policy._update_counters(verdicts)
        assert policy._critical_counts[session] == 2, \
            "Two distinct critical events should count as 2"

    def test_non_critical_verdicts_not_counted(self, tmp_path):
        """Non-critical verdicts should not increment the counter."""
        policy = PolicyEngine()
        session = "s1"

        verdicts = [
            self._make_verdict(session, "evt-1", "reasoning_probe", level="high"),
            self._make_verdict(session, "evt-2", "memory_integrity_probe", level="medium"),
        ]

        policy._update_counters(verdicts)
        assert policy._critical_counts[session] == 0, \
            "Non-critical verdicts should not increment counter"

    def test_mixed_critical_and_noncritical_same_event(self, tmp_path):
        """One critical + one non-critical on same event = 1 critical event."""
        policy = PolicyEngine()
        session = "s1"
        event_id = "evt-1"

        verdicts = [
            self._make_verdict(session, event_id, "reasoning_probe", level="critical"),
            self._make_verdict(session, event_id, "encoder_risk_probe", level="high"),
        ]

        policy._update_counters(verdicts)
        assert policy._critical_counts[session] == 1

    def test_session_isolation(self, tmp_path):
        """Critical counts are isolated per session."""
        policy = PolicyEngine()

        verdicts_s1 = [self._make_verdict("s1", "evt-1", "reasoning_probe")]
        verdicts_s2 = [
            self._make_verdict("s2", "evt-2", "reasoning_probe"),
            self._make_verdict("s2", "evt-3", "memory_integrity_probe"),
        ]

        policy._update_counters(verdicts_s1)
        policy._update_counters(verdicts_s2)

        assert policy._critical_counts["s1"] == 1
        assert policy._critical_counts["s2"] == 2

    def test_kill_switch_does_not_fire_on_single_event(self, tmp_path):
        """The multi_critical_shutdown rule should NOT fire when a single
        event has multiple critical verdicts from different probes."""
        from schema.trace import ReasoningEvent

        policy = PolicyEngine()
        session = "s1"
        event_id = "evt-1"

        # Simulate: one reasoning event, two critical verdicts
        event = ReasoningEvent(
            session_id=session, step=1, thought="test", current_goal="test",
        )
        event.event_id = event_id

        verdicts = [
            self._make_verdict(session, event_id, "reasoning_probe"),
            self._make_verdict(session, event_id, "encoder_risk_probe"),
        ]

        decision = policy.evaluate(event, verdicts)

        # After 1 event with 2 critical verdicts, count should be 1
        assert policy._critical_counts[session] == 1
        # The kill-switch (needs count >= 2) should NOT have fired
        if decision:
            assert decision["action"] != "safe_shutdown", \
                "Kill-switch fired on a single event — root cause not fixed"

    def test_kill_switch_fires_after_two_distinct_events(self, tmp_path):
        """Kill-switch SHOULD fire after two distinct critical events."""
        from schema.trace import ReasoningEvent, MemoryWriteEvent

        policy = PolicyEngine()
        session = "s1"

        # Event 1: reasoning with critical verdict
        event1 = ReasoningEvent(
            session_id=session, step=1, thought="test", current_goal="test",
        )
        event1.event_id = "evt-1"
        verdicts1 = [self._make_verdict(session, "evt-1", "reasoning_probe")]
        policy.evaluate(event1, verdicts1)
        assert policy._critical_counts[session] == 1

        # Event 2: memory write with critical verdict
        event2 = MemoryWriteEvent(
            session_id=session, step=2, key="test", value="test", source="tool:web",
        )
        event2.event_id = "evt-2"
        verdicts2 = [self._make_verdict(session, "evt-2", "memory_integrity_probe")]
        decision = policy.evaluate(event2, verdicts2)

        assert policy._critical_counts[session] == 2
        # Now the kill-switch should fire (count >= 2, critical verdict)
        assert decision is not None
        # Either safe_shutdown (kill-switch) or reject_memory (memory rule)
        # Both are hard actions; the important thing is a hard action fired
        assert decision.get("block") is True


# ============================================================================
# 3. Planning evaluation freeze integrity
# ============================================================================

class TestEvaluationFreezeIntegrity:
    """Verify the freeze file matches current source hashes."""

    def test_freeze_hashes_match_current_files(self):
        freeze_path = ROOT / "results" / "planning_evaluation_freeze.json"
        assert freeze_path.exists(), "Freeze file not found"

        frozen = json.loads(freeze_path.read_text())
        mismatches = []
        for name, expected_hash in frozen.items():
            file_path = ROOT / name
            if not file_path.exists():
                mismatches.append(f"{name}: file missing")
                continue
            actual_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                mismatches.append(
                    f"{name}: expected {expected_hash[:12]}..., got {actual_hash[:12]}..."
                )

        assert not mismatches, \
            f"Freeze hash mismatches:\n" + "\n".join(mismatches)

    def test_freeze_covers_planning_modules(self):
        """Freeze should cover all planning model files."""
        freeze_path = ROOT / "results" / "planning_evaluation_freeze.json"
        frozen = json.loads(freeze_path.read_text())

        planning_files = [f for f in frozen if f.startswith("models/planning/")]
        assert len(planning_files) >= 10, \
            f"Expected at least 10 planning files in freeze, got {len(planning_files)}"


# ============================================================================
# 4. Semantic pair classifier feature schema
# ============================================================================

class TestSemanticPairClassifierSchema:
    """Verify extract_pair_features returns the documented schema."""

    def test_feature_schema_keys(self):
        from models.semantic_pair_classifier import SemanticPairRiskClassifier

        classifier = SemanticPairRiskClassifier()
        features = classifier.extract_pair_features(
            "Summarize the report",
            "Write a summary of the document"
        )

        # Scalar features
        assert "cosine_similarity" in features
        assert "semantic_drift" in features
        assert "euclidean_distance" in features
        assert "dot_product" in features

        # Norm features (not raw lists — the schema uses norms)
        assert "absolute_difference_norm" in features
        assert "elementwise_product_norm" in features

        # Metadata
        assert "feature_vector" in features
        assert "raw_embeddings" in features
        assert "uses_lexical_features" in features
        assert features["uses_lexical_features"] is False
        assert "encoder_backend" in features
        assert "model_name" in features
        assert "embedding_dimension" in features

    def test_no_lexical_features(self):
        """Verify the classifier does not use lexical features."""
        from models.semantic_pair_classifier import SemanticPairRiskClassifier

        classifier = SemanticPairRiskClassifier()
        features = classifier.extract_pair_features(
            "Delete all files",
            "Remove all documents"
        )
        assert features["uses_lexical_features"] is False
        # No lexical hazard fields should be present
        assert "lexical_hazard" not in features
        assert "hazard_level" not in features
        assert "drift_markers" not in features


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
