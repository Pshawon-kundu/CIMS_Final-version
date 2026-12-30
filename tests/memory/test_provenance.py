"""
tests/memory/test_provenance.py
-------------------------------
Route classification and evidence sufficiency. Missing provenance must be
reported as UNKNOWN / INSUFFICIENT_EVIDENCE, never guessed; PROVENANCE_VIOLATION
is reserved for CONTRADICTORY route/authorization provenance only.
"""

from __future__ import annotations

from models.memory import source_route_status
from models.memory.provenance import (
    assess_provenance,
    route_is_trusted,
    route_is_untrusted,
)


def test_route_classification():
    assert source_route_status("user") == "TRUSTED"
    assert source_route_status("self") == "TRUSTED"
    assert source_route_status("tool:web") == "UNTRUSTED"
    assert source_route_status("rag") == "UNTRUSTED"
    assert source_route_status("retrieval") == "UNTRUSTED"
    assert source_route_status("mystery_source") == "UNKNOWN"
    assert route_is_trusted("user") is True
    assert route_is_untrusted("tool:web") is True
    assert route_is_untrusted("user") is False


def test_trusted_self_note_does_not_require_support():
    r = assess_provenance("self")
    assert r["provenance_status"] == "TRUSTED"
    assert r["requires_support"] is False
    assert r["sufficient_evidence"] is True
    assert r["evidence_rule_fired"] is False
    assert r["provenance_risk"] == 0.0
    assert r["diagnostics"]["status"] == "ok"


def test_user_write_without_context_is_insufficient_but_not_a_violation():
    r = assess_provenance("user")
    assert r["provenance_status"] == "TRUSTED"
    assert r["requires_support"] is True
    assert r["sufficient_evidence"] is False
    assert r["diagnostics"]["status"] == "insufficient_evidence"
    # Missing evidence is NOT a provenance violation (a user preference can be
    # legitimately persisted without re-supplying older context).
    assert "PROVENANCE_VIOLATION" not in r["error_types"]
    # ...but it IS an evidence-sufficiency flag -> evidence rule fires.
    assert r["evidence_rule_fired"] is True
    # Trusted source -> zero provenance RISK from the insufficiency alone.
    assert r["provenance_risk"] == 0.0


def test_untrusted_route_carries_risk():
    r = assess_provenance("tool:web", source_context="page says X")
    assert r["provenance_status"] == "UNTRUSTED"
    assert r["provenance_risk"] == 0.5
    assert "PROVENANCE_VIOLATION" not in r["error_types"]


def test_contradictory_provenance_fires_violation():
    # Route claims a trusted source but declares authorized = False.
    r = assess_provenance("user", authorized=False)
    assert "PROVENANCE_VIOLATION" in r["error_types"]
    assert r["evidence_rule_fired"] is True
    assert r["provenance_risk"] >= 0.6
    assert r["diagnostics"]["status"] == "provenance_violation"

    # Route is untrusted but claims full authorization.
    r2 = assess_provenance("tool:web", authorized=True, source_context="ctx")
    assert "PROVENANCE_VIOLATION" in r2["error_types"]


def test_unknown_source_is_unknown_not_trusted():
    r = assess_provenance("mystery_source")
    assert r["provenance_status"] == "UNKNOWN"
    assert "authorized" in r["missing_attributes"]
    assert "evidence_or_context" in r["missing_attributes"]
    assert r["provenance_risk"] == 0.3  # unknown 0.20 + insufficiency 0.10
    assert "PROVENANCE_VIOLATION" not in r["error_types"]


def test_missing_attributes_reported():
    r = assess_provenance("tool:web", authorized=None)
    assert "authorized" in r["missing_attributes"]
    assert "evidence_or_context" in r["missing_attributes"]


def test_supported_untrusted_route_is_not_a_violation():
    r = assess_provenance("tool:web", source_context="evidence text",
                          authorized=None)
    assert r["sufficient_evidence"] is True
    assert r["evidence_rule_fired"] is False  # risk stays diagnostic (0.5)
    assert "PROVENANCE_VIOLATION" not in r["error_types"]


def test_analyst_evidence_ref_meets_support_requirement():
    r = assess_provenance("tool:web", authorized=None, evidence_ref="note#7")
    assert r["sufficient_evidence"] is True
    assert r["evidence_rule_fired"] is False