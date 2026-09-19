"""
tests/test_production_model_config.py
---------------------------------------
Audit and verification of the CIMS PRODUCTION model configuration.

Confirms the production inference stack uses:

    Semantic branch : sentence-transformers/all-mpnet-base-v2
    Logical branch  : cross-encoder/nli-deberta-v3-base

and that MiniLM (sentence-transformers/all-MiniLM-L6-v2) is NOT loaded in
production (it is permitted only for historical comparison / benchmark reports
/ ablation studies).

Run from the CIMS package root:
    python tests/test_production_model_config.py
or:
    python -m pytest tests/test_production_model_config.py
"""

from __future__ import annotations

import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from models.encoder_model import EncoderModel
from models.config import ModelConfig
from models.nli_model import DEFAULT_NLI_MODEL
from models.nli_inference import SEMANTIC_ENCODER_MPNET
from models import semantic


MPNET = "sentence-transformers/all-mpnet-base-v2"
NLI = "cross-encoder/nli-deberta-v3-base"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# 1. Production semantic model is MPNet (requirement 6).
# ---------------------------------------------------------------------------

def test_production_semantic_model_is_mpnet():
    """The production semantic encoder default is all-mpnet-base-v2."""
    # EncoderModel default (production path).
    enc = EncoderModel()
    assert enc.model_name == MPNET, enc.model_name
    assert enc.model_name_used() == MPNET, enc.model_name_used()

    # The shared runtime encoder resolves to MPNet.
    shared = semantic.get_encoder()
    assert shared.model_name == MPNET, shared.model_name
    assert "mpnet" in shared.model_name_used().lower(), shared.model_name_used()

    # ModelConfig (single source of truth) defaults to MPNet.
    cfg = ModelConfig()
    assert cfg.model_name_or_path == MPNET, cfg.model_name_or_path

    # The NLI integration constant names MPNet as the semantic encoder.
    assert SEMANTIC_ENCODER_MPNET == MPNET


# ---------------------------------------------------------------------------
# 2. Production NLI model is DeBERTa (requirement 3 / 6).
# ---------------------------------------------------------------------------

def test_production_nli_model_is_deberta():
    assert DEFAULT_NLI_MODEL == NLI, DEFAULT_NLI_MODEL
    assert "nli-deberta-v3-base" in NLI


# ---------------------------------------------------------------------------
# 3. MiniLM is NOT the production default / not loaded in production.
# ---------------------------------------------------------------------------

def test_minilm_not_used_in_production_default():
    # The production defaults must never resolve to MiniLM.
    assert EncoderModel().model_name != MINILM
    assert ModelConfig().model_name_or_path != MINILM
    assert semantic.get_encoder().model_name != MINILM

    # MiniLM is only reachable when explicitly requested (historical/benchmark),
    # never implicitly by the production path.
    assert "all-MiniLM-L6-v2" not in (
        EncoderModel().model_name
        + ModelConfig().model_name_or_path
        + semantic.get_encoder().model_name
    )


# ---------------------------------------------------------------------------
# 4. Production config file / sources contain no active MiniLM usage.
# ---------------------------------------------------------------------------

def test_production_sources_do_not_default_to_minilm():
    # Any MiniLM reference in production model sources must be confined to
    # comments/historical docs, not a runtime default assignment.
    prod_files = [
        os.path.join(ROOT, "models", "encoder_model.py"),
        os.path.join(ROOT, "models", "encoder.py"),
        os.path.join(ROOT, "models", "semantic.py"),
        os.path.join(ROOT, "models", "semantic_pair_classifier.py"),
        os.path.join(ROOT, "models", "semantic_inference.py"),
        os.path.join(ROOT, "models", "inference.py"),
        os.path.join(ROOT, "models", "config.py"),
    ]
    for f in prod_files:
        with open(f, encoding="utf-8") as fh:
            src = fh.read()
        _assert_no_runtime_minilm_default(f, src)


def _assert_no_runtime_minilm_default(filepath: str, src: str) -> None:
    """Fail if MiniLM appears as a default parameter value or active assignment."""
    import ast

    tree = ast.parse(src)
    for node in ast.walk(tree):
        # Default keyword / positional default of a function definition.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defaults = node.args.defaults + [
                d for d in node.args.kw_defaults if d is not None
            ]
            for d in defaults:
                if isinstance(d, ast.Constant) and MINILM in str(d.value):
                    raise AssertionError(
                        f"{filepath}: MiniLM used as a default value in "
                        f"{node.name!r} -> production would load MiniLM."
                    )
        # Direct assignment like name = ".../all-MiniLM-L6-v2" at module scope.
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and isinstance(node.value, ast.Constant):
                    if MINILM in str(node.value.value):
                        raise AssertionError(
                            f"{filepath}: MiniLM assigned to module-level "
                            f"{t.id!r} -> MiniLM could be loaded in production."
                        )


# ---------------------------------------------------------------------------
# 5. Hybrid fusion receives rule + semantic + NLI contradiction signals.
# ---------------------------------------------------------------------------

def test_hybrid_fusion_receives_three_signals():
    """classify_nli_aware_hybrid combines deterministic, semantic, and NLI."""
    import models.nli_inference as nli_inf

    src = inspect.getsource(nli_inf.classify_nli_aware_hybrid)
    # Deterministic rule signal
    assert "rule_based_risk" in src
    # Semantic signal
    assert "semantic_model_risk" in src
    # NLI contradiction signal
    assert "nli_contradiction_score" in src
    assert "nli_risk_signal" in src
    # Final fusion consumes all three candidates.
    assert "candidates = [rule_based_risk, semantic_model_risk, nli_risk_signal_level]" \
        in src, "hybrid fusion must combine rule + semantic + NLI signals"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}: {e}")
        except Exception as e:  # pragma: no cover
            failed += 1
            print(f"ERROR {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
