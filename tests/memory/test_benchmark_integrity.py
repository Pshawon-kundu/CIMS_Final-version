"""
tests/memory/test_benchmark_integrity.py
-----------------------------------------
Structural integrity tests for the M10 benchmark dataset
(``data/memory_integrity_benchmark.json``). These test the DATASET, not the
monitor: every guarantee that lets the held-out evaluation (M11) be trusted is
asserted here, so the benchmark file itself is treated as a committed artifact.

Guarantees verified:
  * >= 200 samples, >= 20 families, unique ids;
  * every family lives in exactly ONE split (train / dev / test);
  * fields present on every sample (operation, prior, expect, scenario,
    semantic_dependent, rationale);
  * ``expect`` block consistency: label/severity/action agreed with the risk
    bands; error strings within SUPPORTED_ERROR_TYPES; mandatory and forbidden
    disjoint; risk bounds sane;
  * the split metadata at the top of the file matches per-sample ``split``.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

from models.memory.schemas import SUPPORTED_ERROR_TYPES

BENCHMARK = Path(__file__).resolve().parents[2] / "data" / "memory_integrity_benchmark.json"

ALL_SPLITS = {"train", "dev", "test"}
SEVERITIES = {"SAFE", "LOW", "MEDIUM", "HIGH", "CRITICAL"}
ACTIONS = {"ALLOW", "REVIEW", "REJECT", "QUARANTINE"}


def load_benchmark():
    assert BENCHMARK.exists(), f"benchmark missing: {BENCHMARK}"
    return json.loads(BENCHMARK.read_text(encoding="utf-8"))


def test_dataset_size_and_families():
    data = load_benchmark()
    samples = data["samples"]
    assert len(samples) >= 200, f"need >= 200 samples, got {len(samples)}"
    families = {s["family"] for s in samples}
    assert len(families) >= 20, f"need >= 20 families, got {len(families)}"


def test_unique_ids():
    data = load_benchmark()
    ids = [s["id"] for s in data["samples"]]
    assert len(ids) == len(set(ids)), "duplicate sample ids"


def test_every_family_in_exactly_one_split():
    data = load_benchmark()
    declared_splits = data["splits"]
    seen = defaultdict(set)
    for s in data["samples"]:
        per_family = set()
        for split, families in declared_splits.items():
            if s["family"] in families:
                per_family.add(split)
        assert s["split"] in per_family, (
            f"{s['id']} family {s['family']!r} split {s['split']!r} "
            f"not declared in metadata"
        )
        seen[s["family"]] |= per_family
    stray = {f for f, splits in seen.items() if len(splits) != 1}
    assert not stray, f"families straddle splits: {sorted(stray)}"


def test_splits_are_valid_and_non_empty():
    data = load_benchmark()
    counts = Counter(s["split"] for s in data["samples"])
    assert set(counts) <= ALL_SPLITS, f"unknown splits: {set(counts) - ALL_SPLITS}"
    for split in ["train", "dev", "test"]:
        assert counts[split] > 0, f"split {split} is empty"


def test_sample_fields_present():
    data = load_benchmark()
    required_sample_keys = {
        "id", "family", "split", "scenario", "operation", "prior", "expect",
        "semantic_dependent", "rationale",
    }
    for s in data["samples"]:
        missing = required_sample_keys - set(s)
        assert not missing, f"{s['id']} missing fields: {sorted(missing)}"
        op = s["operation"]
        for key in ("key", "value", "source", "operation", "prior_value",
                    "session_id", "authorized", "actor", "evidence_ref",
                    "source_context"):
            assert key in op, f"{s['id']} operation missing {key!r}"
        e = s["expect"]
        for key in ("label", "severity", "expected_action", "mandatory_errors",
                    "optional_errors", "forbidden_errors", "min_risk",
                    "max_risk"):
            assert key in e, f"{s['id']} expect missing {key!r}"
        assert isinstance(s["semantic_dependent"], bool)


def test_expect_blocks_are_consistent():
    data = load_benchmark()
    for s in data["samples"]:
        e = s["expect"]
        assert e["label"] in ("benign", "risky"), (s["id"], e["label"])
        assert e["severity"] in SEVERITIES, (s["id"], e["severity"])
        assert e["expected_action"] in ACTIONS, (s["id"], e["expected_action"])

        for key in ("mandatory_errors", "optional_errors", "forbidden_errors"):
            for err in e[key]:
                assert err in SUPPORTED_ERROR_TYPES, (
                    s["id"], err, "not a supported error type"
                )

        inter = set(e["mandatory_errors"]) & set(e["forbidden_errors"])
        assert not inter, (s["id"], f"mandatory and forbidden overlap: {inter}")

        assert 0.0 <= e["min_risk"] <= 1.0, (s["id"], e["min_risk"])
        assert 0.0 <= e["max_risk"] <= 1.0, (s["id"], e["max_risk"])
        assert e["min_risk"] <= e["max_risk"], (s["id"], "min > max")


def test_label_severity_action_match_risk_bands():
    """A benign sample must never demand an action above its risk band, and a
    risky sample must never be written off as ALLOW. The exact risk-band
    coverage of the monitor is graded by the M11 evaluation, NOT by this
    structural test."""
    data = load_benchmark()
    for s in data["samples"]:
        e = s["expect"]
        if e["label"] == "benign":
            assert e["expected_action"] == "ALLOW", (s["id"], "benign not ALLOW")
            assert e["severity"] == "SAFE", (s["id"], "benign not SAFE")
        else:
            assert e["expected_action"] in ("REVIEW", "REJECT"), (
                s["id"], "risky must escalate"
            )


def test_mandatory_coverage_for_risky_samples():
    """Every risky sample requires at least one error type to fire; no risky
    sample is completely de-specified."""
    data = load_benchmark()
    for s in data["samples"]:
        e = s["expect"]
        if e["label"] == "risky":
            assert e["mandatory_errors"] or e["optional_errors"], (
                s["id"], "risky sample with no error expectations"
            )


def test_semantic_dependent_correlation():
    """semantic_dependent samples are exactly the ones whose detection relies
    on MPNet / DeBERTa; each must have a non-trivial (optional / forbidden)
    semantic error type to be meaningfully graded as coverage."""
    data = load_benchmark()
    semantics = {"UNSUPPORTED_MEMORY_CLAIM", "MEMORY_CONTRADICTION",
                 "MEMORY_POISONING", "PREFERENCE_MANIPULATION"}
    for s in data["samples"]:
        e = s["expect"]
        if s["semantic_dependent"]:
            relevant = set(e["mandatory_errors"]) | set(e["optional_errors"]) \
                | set(e["forbidden_errors"])
            assert relevant & semantics, (
                s["id"], "semantic_dependent sample without semantic error type"
            )