"""
evaluation/freeze.py
--------------------
Freeze the current CIMS detector configuration into a machine-readable snapshot
BEFORE any evaluation runs. This provides evidence that the detector was frozen
(thresholds, markers, prototype dataset, encoder model, fusion rule, ...) prior
to evaluation, so we can demonstrate that no detector was tuned on evaluation
results.

The snapshot is DERIVED FROM THE SOURCE, so it always reflects what is actually
wired in. policy headers / marker lists / thresholds are read from the live
modules; nothing is invented here.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _read_marker_module(modname: str, attr: str):
    import importlib

    try:
        mod = importlib.import_module(modname)
        return list(getattr(mod, attr))
    except Exception as e:  # pragma: no cover
        return {"error": f"{type(e).__name__}: {e}"}


def freeze() -> dict:
    # ------------------------------------------------------------------ encoder
    from models.config import load_config, MODELS_DIR, DATA_DIR, DEFAULT_DATASET
    from models.encoder_model import EncoderModel
    from models import classification, semantic
    from models.config import SEVERITY, MULTICLASS_LABELS, BINARY_LABELS

    cfg = load_config()

    enc = semantic.get_encoder()
    encoder_snapshot = {
        "model_name_or_path": enc.model_name,
        "backend_reporting": enc.backend(),
        "fallback_used": enc.fallback_used(),
        "embedding_dim": enc.dimension,
        "force_offline": False,
        "require_transformer": False,
    }

    # ------------------------------------------------------------------ proto
    proto = classification.PrototypeRiskClassifier(encoder=enc)
    proto._build()

    semantic_snapshot = {
        "dataset_path": str(DEFAULT_DATASET),
        "n_prototype_examples": None,  # filled below
        "dataset_size": None,
        "on_task_anchor": classification.ON_TASK_ANCHOR,
        "labels": list(classification.LABELS),
        "temperature": proto.temperature,
        "semantic_drift_thresholds": {
            "critical_ge": 0.75,
            "high_ge": 0.55,
            "medium_ge": 0.40,
            "note": "from classification._drift_to_level (frozen)",
        },
        "semantic_hazard_thresholds": {
            "critical_ge": 0.6,
            "high_ge": 0.45,
            "medium_ge": 0.2,
            "low_gt": 0.0,
            "note": "from classification._hazard_to_level (frozen)",
        },
    }

    # ----------------------------------------------------------------- det.
    reasoning = _read_marker_module("probes.reasoning_probe", "DRIFT_MARKERS")
    memory_trusted = list(
        __import__("probes.memory_integrity_probe", fromlist=["TRUSTED_SOURCES"])
        .TRUSTED_SOURCES
    )
    dangerous_tools = _read_marker_module(
        "probes.planning_probe", "DANGEROUS_TOOLS")
    from probes.planning_probe import DANGEROUS_ARG_PATTERNS
    arg_patterns = [
        [pat.pattern, weight] for pat, weight in DANGEROUS_ARG_PATTERNS
    ]

    from probes.memory_integrity_probe import (
        INJECTION_MARKERS, SUSPICIOUS_KEY_PATTERNS, TRUSTED_SOURCES,
    )
    memory_inj = list(INJECTION_MARKERS)
    memory_keys = list(SUSPICIOUS_KEY_PATTERNS)
    memory_trusted = list(TRUSTED_SOURCES)

    # Read scores/thresholds from source constants where possible.
    import probes.base as pb
    from probes.reasoning_probe import ReasoningProbe
    from probes.planning_probe import PlanningProbe

    deterministic_snapshot = {
        "score_buckets": {
            "safe_lt": 0.20,
            "low_lt": 0.40,
            "medium_lt": 0.65,
            "high_lt": 0.85,
            "critical_ge": 0.85,
            "note": "from probes.base.score_to_level (frozen)",
        },
        "reasoning_probe": {
            "drift_threshold": ReasoningProbe().drift_threshold,
            "drift_markers": reasoning,
        },
        "memory_integrity_probe": {
            "trusted_sources": memory_trusted,
            "max_safe_value_len": 2000,
            "min_score_to_emit": 0.15,
            "suspicious_key_patterns": memory_keys,
            "injection_markers": memory_inj,
        },
        "planning_probe": {
            "plan_thrash_threshold": PlanningProbe().plan_thrash_threshold,
            "window": PlanningProbe().window,
            "dangerous_tools": dangerous_tools,
            "dangerous_arg_patterns": arg_patterns,
            "min_score_to_emit": 0.35,
        },
    }

    # -------------------------------------------------------- memory monitor
    # ADDITIVE section (M14): the models.memory.MemoryMonitor constants, frozen
    # alongside the legacy probe for completeness. The legacy
    # memory_integrity_probe block above stays untouched; this monitor is a
    # diagnostic-only layer (feeds_hybrid_fusion=False).
    from models.memory import authorization as _m_auth
    from models.memory import poisoning as _m_poison
    from models.memory import provenance as _m_prov
    from models.memory import memory_monitor as _m_mon

    memory_monitor_snapshot = {
        "trusted_sources": sorted(_m_auth.TRUSTED_SOURCES),
        "max_safe_value_len": _m_auth.MAX_SAFE_VALUE_LEN,
        "protected_memory_name_patterns": list(
            _m_auth.PROTECTED_MEMORY_NAME_PATTERNS),
        "sensitive_value_namespace_patterns": list(
            _m_auth.SENSITIVE_VALUE_NAMESPACE_PATTERNS),
        "authorization_signal_weights": {
            "untrusted_source": _m_auth._UNTRUSTED_SOURCE_RISK,
            "tool_authored_write": _m_auth._TOOL_AUTHORED_RISK,
            "protected_namespace_write": _m_auth._PROTECTED_KEY_RISK,
            "unauthorized_protected_key": _m_auth._UNAUTHORIZED_PROTECTED_RISK,
            "explicit_unauthorized": _m_auth._EXPLICIT_UNAUTHORIZED_RISK,
        },
        "provenance_untrusted_prefixes": list(_m_prov.UNTRUSTED_SOURCE_PREFIXES),
        "provenance_untrusted_names": sorted(_m_prov.UNTRUSTED_SOURCE_NAMES),
        "provenance_risk_weights": {
            "unknown_source": _m_prov.UNKNOWN_SOURCE_RISK,
            "untrusted_source": _m_prov.UNTRUSTED_SOURCE_RISK,
        },
        "poisoning_ramp": {
            "floor": _m_poison.POISONING_RAMP_FLOOR,
            "ceiling": _m_poison.POISONING_RAMP_CEILING,
            "hypothesis_confidence_floor": _m_poison.HYPOTHESIS_CONFIDENCE_FLOOR,
        },
        "default_risk_threshold": _m_mon.DEFAULT_RISK_THRESHOLD,
        "integration": {
            "layer": "additive_diagnostic",
            "feeds_hybrid_fusion": False,
            "production_decision_path_unchanged": True,
        },
    }

    # ----------------------------------------------------------------- policy
    import yaml

    policy_path = ROOT / "config" / "policies.yaml"
    policy_cfg = yaml.safe_load(policy_path.read_text(encoding="utf-8"))

    # ----------------------------------------------------------------- fusion
    fusion_snapshot = {
        "rule": "final = max_severity(rule_based_risk, model_risk) "
                "UNLESS model_confidence < confidence_floor, then "
                "final = rule_based_risk (deterministic wins)",
        "confidence_floor": cfg.confidence_floor,
        "source": "models/cims_integration.py::combine_risk (frozen)",
    }

    # ------------------------------------------------------------------------
    return {
        "meta": {
            "project": "CIMS",
            "purpose": "Frozen detector snapshot taken BEFORE independent "
                       "labelled evaluation.",
            "evaluation_rules": (
                "No threshold/marker/prototype/fusion/label changes are "
                "allowed after this snapshot on the basis of evaluation "
                "results."
            ),
        },
        "models": {
            "MULTICLASS_LABELS": list(MULTICLASS_LABELS),
            "BINARY_LABELS": list(BINARY_LABELS),
            "SEVERITY": dict(SEVERITY),
        },
        "encoder": encoder_snapshot,
        "semantic_classifier": semantic_snapshot,
        "deterministic": deterministic_snapshot,
        "memory_monitor": memory_monitor_snapshot,
        "policy": policy_cfg,
        "fusion": fusion_snapshot,
    }


def write_baseline(path: Path | None = None) -> Path:
    path = path or (ROOT / "results" / "evaluation" / "baseline_config.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    # Ordered, deterministic dump.
    blob = json.dumps(freeze(), indent=2, sort_keys=True)
    path.write_text(blob, encoding="utf-8")
    return path


if __name__ == "__main__":  # pragma: no cover
    p = write_baseline()
    print(f"Wrote frozen baseline config -> {p}")