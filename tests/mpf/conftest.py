"""MPF test fixtures: isolated in-memory / temp-file storage per test."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

# Ensure the project root (cims\cims) is importable regardless of rootdir.
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from mpf.config import MPFConfig
from mpf.memory import VersionedMemoryStore
from mpf.provenance import ProvenanceGraph, ProvenanceStore, ProvenanceTracker


@pytest.fixture()
def db_path(tmp_path) -> Path:
    return tmp_path / "mpf_test.db"


@pytest.fixture()
def storage(db_path):
    store = ProvenanceStore(db_path)
    yield store
    store.close()


@pytest.fixture()
def memory(storage):
    return VersionedMemoryStore(storage)


@pytest.fixture()
def graph(storage):
    return ProvenanceGraph.load(storage)


@pytest.fixture()
def tracker(graph, memory):
    cfg = MPFConfig.from_dict({"storage_path": ":memory:"})
    return ProvenanceTracker(graph, memory, cfg)
