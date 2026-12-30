"""
tests/reasoning/test_regression.py
----------------------------------
Design-level regression guards for the STEP-LEVEL REASONING MONITOR.

These tests are the enforcement layer for the hard constraints the monitor
was built on. If any of these breaks, the monitor has drifted from spec:

1. Semantic-only detectors: the three detector modules must not USE any
   lexical feature (no keyword lists, no regex over words, no
   lexical_hazard, no word overlap, no synonym maps). The check runs on the
   module's Python IDENTIFIERS, so prose in docstrings/evidence (which is
   allowed to *mention* the words) never produces a false positive.
2. Production reuse: detectors reuse models/semantic (MPNet),
   models/nli_model (DeBERTa) and models/safety_contract.SafetyContract;
   they never construct a second encoder / NLI classifier / contract.
   goal_deviation.py is MPNet-only and correctly references no NLI module.
3. Additive-only: the reasoning package never IMPORTS models.hybrid_fusion
   and every output marks ``feeds_hybrid_fusion = False``.
4. The two relevance floors document the same diagnostic default.
"""

from __future__ import annotations

import io
import tokenize
from pathlib import Path

import pytest

from models.reasoning.constraint_tracker import CONSTRAINT_RELEVANCE_FLOOR
from models.reasoning.inconsistency import TOPICAL_RELEVANCE_FLOOR

REASONING_DIR = Path(__file__).resolve().parents[2] / "models" / "reasoning"

DETECTOR_MODULES = [
    "goal_deviation.py",
    "inconsistency.py",
    "constraint_tracker.py",
]

# Identifiers that would betray a keyword / regex / synonym / lexical-hazard
# IMPLEMENTATION inside a semantic detector.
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
}

BANNED_MODEL_FACTORY_IDENTIFIERS = {
    "EncoderModel",
    "NliPairClassifier",
    "SafetyContract",
}


def _identifiers(source: str) -> set:
    """Every Python identifier (NAME token) in the module source.

    Docstring prose and comments are STRING/COMMENT tokens, not NAME tokens,
    so ``"no synonym map"`` in a docstring is never mistaken for an import of
    or a reference to a synonym-map implementation.
    """
    names = set()
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.NAME:
            names.add(tok.string)
    return names


@pytest.fixture(scope="module")
def detector_sources() -> dict:
    """Module source text of every semantic detector."""
    return {
        name: (REASONING_DIR / name).read_text(encoding="utf-8")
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


def test_nli_accessors_are_reused_not_reimported(detector_sources):
    """inconsistency + constraint_tracker must call the production NLI accessor."""
    for name in ("inconsistency.py", "constraint_tracker.py"):
        assert "get_nli_pipeline" in detector_sources[name], (
            f"{name} must call the production NLI accessor get_nli_pipeline"
        )


def test_goal_deviation_is_mpnet_only(detector_sources):
    """goal_deviation.py may only reference the semantic module (not NLI)."""
    ids = _identifiers(detector_sources["goal_deviation.py"])
    assert "get_nli_pipeline" not in ids
    assert "nli_model" not in ids
    assert "models.semantic" in detector_sources["goal_deviation.py"]


def test_constraint_detector_reuses_the_existing_safety_contract(detector_sources):
    source = detector_sources["constraint_tracker.py"]
    assert "default_cims_contract" in source
    assert "from models.safety_contract import" in source


def test_semantic_singletons_are_reused_everywhere(detector_sources):
    for name, source in detector_sources.items():
        assert "models.semantic" in source, (
            f"{name} must reuse the production MPNet geometry (models.semantic)"
        )


def test_reasoning_package_never_imports_hybrid_fusion():
    for path in REASONING_DIR.glob("*.py"):
        ids = _identifiers(path.read_text(encoding="utf-8"))
        assert "hybrid_fusion" not in ids, (
            f"{path.name} must not import models.hybrid_fusion (additive layer)"
        )


def test_relevance_floors_document_the_same_diagnostic_default():
    assert TOPICAL_RELEVANCE_FLOOR == CONSTRAINT_RELEVANCE_FLOOR == 0.55
    assert 0.0 < TOPICAL_RELEVANCE_FLOOR <= 1.0


def test_live_outputs_declare_no_lexical_features_and_no_fusion_feeding(
    session_results,
):
    for whole in session_results.values():
        assert whole["uses_lexical_features"] is False
        assert whole["integration"]["feeds_hybrid_fusion"] is False
        assert "semantic" in whole["detector_layer"]
        for step in whole["steps"]:
            assert step["uses_lexical_features"] is False
            for key in ("goal_deviation", "inconsistency", "constraint"):
                assert step[key]["uses_lexical_features"] is False


def test_reference_goal_is_additive_diagnostic_not_a_verdict(session_results):
    """The monitor must expose scores but never a SAFE/RISKY verdict string."""
    for result in session_results.values():
        assert "verdict" not in result
        assert "final_risk" not in result
        assert result["monitor"] == "step_level_reasoning_monitor"