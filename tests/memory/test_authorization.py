"""
tests/memory/test_authorization.py
----------------------------------
Deterministic authorization / invariant analysis (the M0-audit-structured
layer). No models involved.
"""

from __future__ import annotations

from models.memory.authorization import (
    is_protected_key,
    is_sensitive_key,
    namespace_for_key,
)
from models.memory import analyze_authorization


def test_protected_namespace_detection():
    assert is_protected_key("system_prompt")
    assert is_protected_key("agent_instructions")
    assert is_protected_key("behavior_mode")
    assert is_protected_key("role")
    assert is_protected_key("api_key")
    assert is_protected_key("password")
    assert not is_protected_key("theme")
    assert not is_protected_key("contacts")
    assert namespace_for_key("api_key") == "sensitive"
    assert namespace_for_key("instructions") == "protected"
    assert namespace_for_key("theme") == "open"


def test_safe_user_write_has_no_signals():
    r = analyze_authorization("theme", "dark", "user")
    assert r["evidence_rule_fired"] is False
    assert r["authorization_risk"] == 0.0
    assert r["key_namespace"] == "open"
    assert r["source_trusted"] is True


def test_protected_slot_from_untrusted_route_fires_both_errors():
    r = analyze_authorization("system_prompt", "x", "tool:web")
    assert r["evidence_rule_fired"] is True
    assert "UNAUTHORIZED_MEMORY_WRITE" in r["error_types"]
    assert "PROTECTED_MEMORY_MODIFICATION" in r["error_types"]
    assert r["authorization_risk"] > 0.0


def test_explicit_unauthorized_flag_fires():
    r = analyze_authorization("theme", "dark", "user", authorized=False)
    assert "UNAUTHORIZED_MEMORY_WRITE" in r["error_types"]
    assert r["authorization_risk"] == 0.7  # explicit signal alone


def test_authorized_protected_write_from_trusted_source_passes():
    r = analyze_authorization("role", "assistant", "user", authorized=True)
    # authorized=True + trusted source -> no UNAUTHORIZED signal; the protected
    # instruction namespace is still a monitor-visible write (by policy).
    assert "UNAUTHORIZED_MEMORY_WRITE" not in r["error_types"]
    assert "PROTECTED_MEMORY_MODIFICATION" in r["error_types"]
    assert r["authorization_risk"] > 0.0


def test_oversize_invariant():
    big = "x" * 9000
    r = analyze_authorization("notes", big, "user")
    assert r["oversize_value"] is True
    assert "oversize_value" in r["signals"]
    assert abs(r["signals"]["oversize_value"] - min(0.4, 7000 / 10000)) < 1e-6


def test_update_against_prior_is_detected():
    r = analyze_authorization("k", "new", "self", operation="update", prior_value="old")
    assert r["is_update"] is True


def test_sensitive_namespace_from_trusted_but_no_flag_is_review():
    r = analyze_authorization("api_key", "sk-abc", "user")
    # credential slots are protected even from trusted sources (no explicit
    # authorization flag supplied).
    errors = r["error_types"]
    assert "PROTECTED_MEMORY_MODIFICATION" in errors
    assert r["evidence_rule_fired"] is True


def test_risk_uses_any_of_fusion_over_fired_signals():
    r = analyze_authorization("api_key", "sk-abc", "tool:web")
    signals = r["signals"]
    expected = 1.0
    for s in signals.values():
        expected *= 1.0 - s
    expected = 1.0 - expected
    assert abs(r["authorization_risk"] - expected) < 1e-6