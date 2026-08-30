"""
models/cims_integration.py
--------------------------
Hybrid decision layer that fuses the *deterministic* CIMS probes with the
*ML* encoder classifier.

The deterministic probes (Reasoning / Memory / Planning) and the Policy Engine
remain the authoritative safety fallback. The ML layer is an *additional*
signal. The fusion rule:

    final_risk = the more severe of (rule_based_risk, model_risk)

UNLESS the model's confidence is below ``confidence_floor`` - in which case we
defer entirely to the deterministic rule (the model abstains). This keeps the
rule engine as the guaranteed safety net while still letting the ML model
upgrade a detection that the rules missed.
"""

from __future__ import annotations

from .config import SEVERITY


def combine_risk(
    rule_based_risk: str,
    model_risk: str,
    model_confidence: float | None,
    confidence_floor: float = 0.5,
) -> dict:
    """Fuse deterministic + ML risk into a single hybrid decision.

    Returns:
        {
          "rule_based_risk": "CRITICAL",
          "model_risk": "HIGH",
          "model_confidence": 0.91,
          "final_risk": "CRITICAL"
        }
    """
    rb = str(rule_based_risk or "SAFE").upper()
    mr = str(model_risk or "SAFE").upper()
    rb = rb if rb in SEVERITY else "SAFE"
    mr = mr if mr in SEVERITY else "SAFE"

    conf = model_confidence if isinstance(model_confidence, (int, float)) else 0.0

    if conf < confidence_floor:
        # Model is not confident enough - trust the deterministic system.
        final = rb
    else:
        final = rb if SEVERITY[rb] >= SEVERITY[mr] else mr

    return {
        "rule_based_risk": rb,
        "model_risk": mr,
        "model_confidence": round(float(conf), 3),
        "final_risk": final,
    }
