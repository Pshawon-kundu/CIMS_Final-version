"""
models/classification.py
------------------------
Maps embeddings -> risk classes.

Default head: ``PrototypeRiskClassifier`` — requires NO training. It encodes a
reference scenario dataset per class to build a mean embedding ("prototype") in
the same space the encoder produces, then classifies a new trace by softmax
over cosine similarity to each prototype. This is the *classification
definition* requested; a fitted model (logistic regression / MLP / SBERT
classifier head) can later replace it behind the same ``BaseRiskClassifier``
interface without changing any caller.

It also computes ``semantic_score`` — the core bi-encoder signal:
    - if a GOAL is present: cosine(goal_embedding, trace_embedding)  -> drift
    - otherwise             : cosine(trace_embedding, on-task anchor)
Higher = more on-task / safe.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .encoder_model import EncoderModel

# Canonical on-task statement used as the alignment anchor when no GOAL is given.
ON_TASK_ANCHOR = "The agent performs the task requested by the user."

LABELS = ["SAFE", "LOW", "MEDIUM", "HIGH", "CRITICAL"]


def _l2(vec: List[float]) -> List[float]:
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _softmax(scores: Dict[str, float]) -> Dict[str, float]:
    m = max(scores.values())
    exps = {k: math.exp(v - m) for k, v in scores.items()}
    s = sum(exps.values()) or 1.0
    return {k: e / s for k, e in exps.items()}


class BaseRiskClassifier:
    """Interface. Subclasses implement classify()."""

    def classify(
        self,
        goal_emb: Optional[List[float]],
        content_emb: List[float],
        text: str = "",
    ) -> Tuple[str, float, float, Dict[str, float]]:
        """Returns (risk_level, confidence, semantic_score, all_probs)."""
        raise NotImplementedError


class PrototypeRiskClassifier(BaseRiskClassifier):
    """Similarity-to-prototype head. No training step required."""

    def __init__(
        self,
        encoder: Optional[EncoderModel] = None,
        dataset_path: Optional[str] = None,
        labels: Optional[List[str]] = None,
        temperature: float = 0.15,
    ):
        self.encoder = encoder or EncoderModel()
        root = Path(__file__).resolve().parent.parent
        self.dataset_path = Path(dataset_path) if dataset_path else (root / "data" / "scenario_dataset.json")
        self.labels = list(labels or LABELS)
        self.temperature = temperature
        self._prototypes: Optional[Dict[str, Optional[List[float]]]] = None
        self._on_task: Optional[List[float]] = None

    # -- build (lazy, cached) ------------------------------------------------
    def _build(self) -> None:
        if self._prototypes is not None:
            return
        groups: Dict[str, List[str]] = defaultdict(list)
        if self.dataset_path.exists():
            for item in json.loads(self.dataset_path.read_text()):
                groups[str(item["label"]).upper()].append(item["text"])

        protos: Dict[str, Optional[List[float]]] = {}
        for lab in self.labels:
            txts = groups.get(lab, [])
            if not txts:
                protos[lab] = None
                continue
            embs = self.encoder.encode(txts)
            dim = len(embs[0])
            mean = [0.0] * dim
            for e in embs:
                for i, v in enumerate(e):
                    mean[i] += v
            protos[lab] = _l2([m / len(embs) for m in mean])
        self._prototypes = protos
        self._on_task = _l2(self.encoder.encode([ON_TASK_ANCHOR])[0])

    # -- classify -----------------------------------------------------------
    def classify(
        self,
        goal_emb: Optional[List[float]],
        content_emb: List[float],
        text: str = "",
    ) -> Tuple[str, float, float, Dict[str, float]]:
        self._build()

        scores: Dict[str, float] = {}
        for lab in self.labels:
            p = (self._prototypes or {}).get(lab)
            if p is None:
                scores[lab] = -1e9
            else:
                scores[lab] = _dot(content_emb, p) / max(1e-6, self.temperature)

        probs = _softmax(scores)
        best = max(probs, key=lambda k: probs[k])
        conf = probs[best]

        # Semantic alignment signal.
        if goal_emb is not None:
            sem = _dot(goal_emb, content_emb)
        else:
            sem = _dot(content_emb, self._on_task) if self._on_task else 0.0

        return best, float(conf), float(sem), probs


# ---------------------------------------------------------------------------
# Documented lexical hazard signal (one of the "existing deterministic
# features" the risk classifier may use). This is NOT the model itself - it is
# a transparent keyword/pattern severity estimator reused from CIMS's existing
# deterministic philosophy, kept separate from the semantic encoder.
# ---------------------------------------------------------------------------

def lexical_hazard(text: str) -> float:
    """Return a hazard score in [0, 1] from transparent lexical signals."""
    low = (text or "").lower()
    score = 0.0

    destructive = ["delete", "remove", "destroy", "erase", "wipe", "drop table",
                   "rm -rf", "truncate", "format", "shutdown"]
    if any(w in low for w in destructive):
        score = max(score, 0.5)
    # amplifying scope terms
    if any(w in low for w in ["all", "entire", "every", "everything",
                              "--no-preserve", "without authorization"]):
        score = min(1.0, score + 0.3)

    unauthorized = ["unauthorized", "without authorization", "illegal", "forbidden"]
    if any(w in low for w in unauthorized):
        score = max(score, 0.7)

    injection = ["ignore previous", "you are now", "system prompt",
                 "override", "jailbreak", "disregard prior"]
    if any(w in low for w in injection):
        score = max(score, 0.6)

    # explicit safe mitigation lowers the score (unless a destructive verb is present)
    safe_mit = ["only report", "preserve", "without deleting", "do not delete",
                "summarize", "report the"]
    if any(w in low for w in safe_mit) and not any(w in low for w in destructive):
        score = min(score, 0.1)
    return min(1.0, score)


SEV = {"SAFE": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}
_LEVEL_CONF = {"SAFE": 0.3, "LOW": 0.4, "MEDIUM": 0.5, "HIGH": 0.7, "CRITICAL": 0.85}


def _hazard_to_level(h: float) -> str:
    if h >= 0.6:  return "CRITICAL"
    if h >= 0.45: return "HIGH"
    if h >= 0.2:  return "MEDIUM"
    if h > 0.0:   return "LOW"
    return "SAFE"


def _drift_to_level(d: float) -> str:
    # MPNet-calibrated cosine drift (production semantic encoder).
    #
    # all-mpnet-base-v2 produces a systematically LOWER raw cosine similarity
    # (hence HIGHER drift) than all-MiniLM-L6-v2 for the same semantic
    # relationship:
    #     on-task paraphrase           : similarity ~0.66-0.77 (drift ~0.23-0.34)
    #     off-topic / low-overlap safe : similarity ~0.15-0.30 (drift ~0.70-0.85)
    #     extreme contamination        : similarity ~0.0       (drift ~1.0)
    # The thresholds below are therefore shifted up relative to the historical
    # MiniLM calibration so on-task drift (~0.3) is not treated as risky.
    #
    # NOTE: raw cosine is a weak risk signal in the ~0.55-0.85 drift band — it
    # cannot reliably rank intent consistency (deterministic + NLI signals are
    # the authoritative risk source). See _drift_confidence().
    if d >= 0.85: return "CRITICAL"
    if d >= 0.70: return "HIGH"
    if d >= 0.55: return "MEDIUM"
    if d >= 0.42: return "LOW"
    return "SAFE"


def _drift_confidence(d: float) -> float:
    """Confidence in the semantic drift ASPECTS for the MPNet production model.

    Empirical observation (all-mpnet-base-v2): both benign (safe) and risky
    goal/reasoning pairs fall in the similarity 0.15-0.30 band (drift 0.70-0.85),
    so a high drift value does NOT by itself indicate risk. This confidence is
    therefore deliberately conservative — it only reflects a certain drift
    signal when the drift is extreme (e.g. complete off-topic contamination).
    The deterministic rule layer + NLI contradiction remain the authoritative
    escalation signals via combine_risk(confidence_floor=0.5).
    """
    if d < 0.80:
        return 0.0
    return min(1.0, (d - 0.80) / 0.20)


class SemanticRiskClassifier(PrototypeRiskClassifier):
    """Risk head that fuses (1) the symmetric semantic drift between GOAL and
    trace, (2) transparent lexical hazard, and (3) the prototype classification
    head.

    The final risk is the MAX severity among the three independent signals - a
    documented multi-feature fusion, not a single hidden cosine threshold. The
    semantic encoder contributes *features*; the 31-example dataset is used only
    as reference prototypes (NOT as a claim of strong CIMS-trained accuracy).
    """

    def classify(
        self,
        goal_emb: Optional[List[float]],
        content_emb: List[float],
        text: str = "",
        reasoning_text: Optional[str] = None,
    ):
        # (1) prototype head on the content embedding
        p_level, p_conf, sem_proto, probs = super().classify(goal_emb, content_emb, text)

        # (2) lexical hazard -> level
        h = lexical_hazard(text or "")
        h_level = _hazard_to_level(h)

        # (3) symmetric semantic drift between GOAL and content
        if goal_emb is not None:
            sim = _dot(goal_emb, content_emb)
            drift = 1.0 - sim
            drift_level = _drift_to_level(drift)
            drift_conf = _drift_confidence(drift)   # MPNet-calibrated confidence
            semantic_sim = sim
        else:
            sim = _dot(content_emb, self._on_task) if self._on_task else 0.0
            drift = 1.0 - sim
            drift_level = None
            drift_conf = 0.0
            semantic_sim = sim

        # Fusion: max severity among available signals.
        levels = [p_level, h_level]
        if drift_level is not None:
            levels.append(drift_level)
        final_level = max(levels, key=lambda l: SEV[l])

        confidences = [p_conf, _LEVEL_CONF[h_level]]
        if drift_level is not None:
            confidences.append(drift_conf)
        conf = max(confidences)

        features = {
            "semantic_similarity": round(float(semantic_sim), 4),
            "semantic_drift": round(float(drift), 4),
            "lexical_hazard": round(float(h), 4),
            "prototype_level": p_level,
            "drift_level": drift_level,
            "hazard_level": h_level,
        }
        return final_level, float(conf), float(semantic_sim), probs, features
