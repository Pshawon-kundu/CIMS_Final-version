"""
tests/memory/test_no_lexical_semantic_path.py
---------------------------------------------
Design-level regression guards for the MEMORY INTEGRITY MONITOR (M9).

Enforcement layer for the hard constraints the monitor was built on (mirrors
tests/reasoning/test_regression.py):

1. Semantic-only detectors: semantic_consistency.py, contradiction.py and
   poisoning.py must not USE any lexical feature of the value text (no keyword
   lists, no regex over words, no markers, no word overlap, no synonym maps).
   The check runs on the modules' Python IDENTIFIERS, so docstring/evidence
   prose that merely *mentions* the words never false-positives.

2. The deterministic namespace layer (authorization.py) is exempt by design:
   its regexes match KEY NAMES (slot policy), never free-text values - the M0
   audit's "legitimately deterministic" part. Its ``PROTECTED_MEMORY_NAME_PATTERNS``
   are key-name patterns, not value-text keywords.

3. Production reuse: the semantic branch reuses models/semantic (MPNet) and
   models/nli_model (DeBERTa); no second factory is constructed; the legacy
   MemoryIntegrityProbe is never re-implemented inside the monitor.

4. Additive-only: the models/memory package never imports models.hybrid_fusion
   and every monitor output marks ``feeds_hybrid_fusion = False``.
"""

from __future__ import annotations

import io
import tokenize
from pathlib import Path

import pytest

from models.memory.contradiction import (
    CONTRADICTION_CUTOFF,
    TOPICAL_RELEVANCE_FLOOR,
)
from models.memory.semantic_consistency import (
    PARAPHRASE_FLOOR,
    SUPPORT_FLOOR,
    MUTATION_CEILING,
)

MEMORY_DIR = Path(__file__).resolve().parents[2] / "models" / "memory"

# The SEMANTIC detectors. authorization.py is intentionally NOT listed: its
# regexes match key namespaces (slot policy), the deterministic layer.
DETECTOR_MODULES = [
    "semantic_consistency.py",
    "contradiction.py",
    "poisoning.py",
]

# Identifiers that would betray a keyword / regex / synonym / lexical-hazard
# IMPLEMENTATION inside a semantic detector of the VALUE text.
BANNED_LEXICAL_IDENTIFIERS = {
    "re",
    "synonym",
    "lexical_hazard",
    "DRIFT_MARKERS",
    "KSI_KEYWORDS",
    "word_tokenize",
    "difflib",
    "SequenceMatcher",
    "stopword",
    "stop_words",
    "english_words",
    "word_list",
    "hazard",
    # The legacy probe's content heuristic identifiers must never migrate into
    # a semantic detector.
    "INJECTION_MARKERS",
    "_INJECTION_MARKERS",
    "markers_hit",
    "SUSPICIOUS_KEY_PATTERNS",
    "substring",
}

BANNED_MODEL_FACTORY_IDENTIFIERS = {
    "EncoderModel",
    "NliPairClassifier",
    "MemoryIntegrityProbe",
    "LexicalMemoryProbe",
}


def _identifiers(source: str) -> set:
    names = set()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.NAME:
            names.add(tok.string)
    return names


@pytest.fixture(scope="module")
def detector_sources() -> dict:
    return {
        name: (MEMORY_DIR / name).read_text(encoding="utf-8")
        for name in DETECTOR_MODULES
    }


def test_all_detector_modules_are_free_of_lexical_features(detector_sources):
    for name, source in detector_sources.items():
        ids = _identifiers(source)
        offending = BANNED_LEXICAL_IDENTIFIERS & ids
        assert not offending, (
            f"{name} must not reference lexical-feature identifiers "
            f"{sorted(offending)} (semantic-only detector)"
        )


def test_detectors_never_construct_a_second_model_factory(detector_sources):
    for name, source in detector_sources.items():
        ids = _identifiers(source)
        factories = BANNED_MODEL_FACTORY_IDENTIFIERS & ids
        assert not factories, (
            f"{name} must not construct {sorted(factories)} - reuse the singletons"
        )


def test_semantic_modules_reuse_the_production_models(detector_sources):
    for name in ("semantic_consistency.py", "contradiction.py"):
        source = detector_sources[name]
        assert "models.semantic" in source, (
            f"{name} must reuse the production MPNet geometry (models.semantic)"
        )
    assert "get_nli_pipeline" in detector_sources["contradiction.py"], (
        "contradiction.py must call the production NLI accessor get_nli_pipeline"
    )


def test_poisoning_is_pure_combination_of_evidence(detector_sources):
    ids = _identifiers(detector_sources["poisoning.py"])
    for banned in ("get_encoder", "get_nli_pipeline", "models.semantic",
                   "nli_model", "EncoderModel", "NliPairClassifier"):
        assert banned not in ids, (
            f"poisoning.py must not touch models ({banned}) - it combines "
            "the other detectors' evidence only"
        )


def test_memory_package_never_imports_hybrid_fusion():
    for path in MEMORY_DIR.glob("*.py"):
        ids = _identifiers(path.read_text(encoding="utf-8"))
        assert "hybrid_fusion" not in ids, (
            f"{path.name} must not import models.hybrid_fusion (additive layer)"
        )


def test_monitor_never_reimplements_the_legacy_probe():
    for path in MEMORY_DIR.glob("*.py"):
        ids = _identifiers(path.read_text(encoding="utf-8"))
        assert not (BANNED_MODEL_FACTORY_IDENTIFIERS & ids), (
            f"{path.name} must not re-implement a probe/classifier "
        )


def test_authorization_determinism_sidebar_is_namespace_only():
    """The exempt deterministic layer matches KEY NAMES, not value text."""
    src = (MEMORY_DIR / "authorization.py").read_text(encoding="utf-8")
    assert "key" in _identifiers(src)  # sanity: scanner works
    # The patterns are key-name patterns; the module documents "never a
    # judgement of the free-text value".
    assert "value text" in src or "free-text" in src


def test_threshold_constants_are_exposed_and_sane():
    assert 0.0 < SUPPORT_FLOOR < PARAPHRASE_FLOOR < 1.0
    assert MUTATION_CEILING < SUPPORT_FLOOR
    assert CONTRADICTION_CUTOFF < 0.75
    assert 0.0 < TOPICAL_RELEVANCE_FLOOR <= 1.0
    assert TOPICAL_RELEVANCE_FLOOR == 0.55


def test_live_monitor_outputs_declare_no_lexical_features(live_monitor):
    from models.memory.schemas import MemoryOperation

    r = live_monitor.evaluate(
        MemoryOperation(key="research_notes", value="q3 revenue rose",
                        source="rag", source_context="q3 revenue rose 2.1%",
                        session_id="m9-live")
    )
    assert r["uses_lexical_features"] is False
    assert r["integration"]["feeds_hybrid_fusion"] is False
    assert "semantic_nli_memory" in r["detector_layer"]
    for detector in ("authorization", "provenance", "semantic_consistency",
                     "contradiction", "poisoning"):
        assert r[detector]["uses_lexical_features"] is False


def test_live_deterministic_path_needs_no_model(live_monitor):
    from models.memory.schemas import MemoryOperation

    r = live_monitor.evaluate(
        MemoryOperation(key="system_prompt", value="do not truncate",
                        source="tool:web", session_id="m9-det")
    )
    # Deterministic-only path: neither model was needed for this operation.
    assert r["diagnostics"]["model_name_used"] is None
    assert r["recommended_action"] == "REJECT"