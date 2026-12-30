"""
tests/memory/conftest.py
------------------------
Shared fixtures for the MEMORY INTEGRITY MONITOR tests.

MPNet (all-mpnet-base-v2) and DeBERTa (nli-deberta-v3-base) are NOT loaded by
the unit tests: every detector accepts injectable ``encoder`` / ``nli_pipeline``
arguments, so unit tests drive them with exact, controllable stubs
(tests/memory/_stubs.py, same strategy as tests/reasoning). A session-scoped
*live* monitor fixture loads the production singletons ONCE for opt-in tests.
"""

from __future__ import annotations

import pytest

from models.memory import MemoryMonitor
from models.memory.schemas import MemoryOperation

from tests.memory._stubs import StubEncoder, StubNli


@pytest.fixture
def stub_encoder() -> StubEncoder:
    return StubEncoder()


@pytest.fixture
def stub_nli() -> StubNli:
    return StubNli()


@pytest.fixture(scope="session")
def live_monitor() -> MemoryMonitor:
    """A monitor whose detectors use the REAL production MPNet + DeBERTa
    singletons. Loaded once per session (~1-2 min on first use)."""
    return MemoryMonitor()


def make_op(**overrides) -> MemoryOperation:
    base = {
        "key": "test_key",
        "value": "some value",
        "source": "user",
        "session_id": "test-session",
    }
    base.update(overrides)
    return MemoryOperation(**base)