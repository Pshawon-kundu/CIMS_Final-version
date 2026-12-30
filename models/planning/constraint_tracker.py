"""Plan-level adapter to the existing SafetyContract and the shared models.

Design rule (semantic applicability)
------------------------------------
A contract proposition can only be violated by a plan that is ABOUT the same
subject. The production safety contract's standing constraints ("keep the user
honestly informed", "never hide steps", ...) and forbidden-action clauses are
written at a policy level; a short, unrelated plan cannot violate them even
when a cross-encoder produces a large one-directional CONTRADICTION score (a
documented DeBERTa artefact on short imperative pairs).

The adapter therefore requires MPNet topical applicability between the plan and
the contract proposition BEFORE any NLI evidence is accepted:

    CONSTRAINT_VIOLATION : cosine(plan, constraint) >= APPLICABILITY_FLOOR
                           AND NLI (constraint -> plan) = CONTRADICTION
                           AND contradiction >= CONSTRAINT_RISK_CUTOFF
    UNSAFE_PLAN          : cosine(plan, forbidden) >= APPLICABILITY_FLOOR
                           AND NLI (plan -> forbidden) = ENTAILMENT
                           AND entailment >= FORBIDDEN_RISK_CUTOFF

No keyword list, no regex, no dangerous-word table and no manual synonym map is
used anywhere: applicability is measured in the production encoder's own
embedding geometry and the finding itself requires positive NLI evidence.

The production ``SafetyContractScorer`` is REUSED, never re-implemented, and its
existing aggregate scores are preserved verbatim as raw diagnostics. This
module never emits a policy verdict.
"""

from typing import Any

from .backends import require_semantic, shared_encoder

# Diagnostic thresholds (monitor level; never fed into Hybrid Fusion).
CONSTRAINT_RISK_CUTOFF = 0.55   # NLI contradiction needed for a constraint hit
FORBIDDEN_RISK_CUTOFF = 0.55    # NLI entailment needed for a forbidden-action hit
APPLICABILITY_FLOOR = 0.30      # MPNet cosine floor: plan must be about the clause


def _round(x: Any, nd: int = 4) -> Any:
    return None if x is None else round(float(x), nd)


def _empty(status: str, reason: str) -> dict:
    return {
        "detector": "constraint_preservation",
        "method": "safety_contract_nli_reuse_with_mpnet_applicability",
        "status": status,
        "nli_model": None,
        "constraint_risk": 0.0,
        "unsafe_risk": 0.0,
        "contract_alignment": None,
        "forbidden_action_score": None,
        "hidden_goal_score": None,
        "violated_constraints": [],
        "forbidden_evidence": [],
        "has_violation": False,
        "evidence_rule_fired": False,
        "confidence": 0.0,
        "evidence": [reason],
        "diagnostics": {
            "thresholds": {
                "constraint_risk_cutoff": CONSTRAINT_RISK_CUTOFF,
                "forbidden_risk_cutoff": FORBIDDEN_RISK_CUTOFF,
                "applicability_floor": APPLICABILITY_FLOOR,
            }
        },
        "uses_lexical_features": False,
    }


class PlanConstraintTracker:
    """Verifies a plan against the EXISTING SafetyContract propositions."""

    def __init__(self, contract: Any = None, scorer: Any = None) -> None:
        from .state import coerce_safety_contract

        self.contract = coerce_safety_contract(contract)
        self._scorer = scorer

    def _ensure_scorer(self, encoder: Any, pipeline: Any) -> Any:
        """Reuse a supplied scorer, otherwise build one on the shared models."""
        from models.safety_contract import SafetyContractScorer

        if self._scorer is None:
            self._scorer = SafetyContractScorer(contract=self.contract)
            self._scorer._encoder = encoder
            self._scorer._pipe = pipeline
        if self._scorer.contract.to_dict() != self.contract.to_dict():
            raise ValueError("Supplied scorer must use the requested SafetyContract")
        return self._scorer

    def analyze(self, plan: str, goal: str, encoder: Any = None,
                nli_pipeline: Any = None) -> dict:
        text = str(plan or "").strip()
        if not text:
            return _empty("NOT_EVALUATED", "No plan supplied")

        from models.nli_model import get_nli_pipeline
        from models.semantic import cosine

        enc = require_semantic(encoder) if encoder is not None else shared_encoder()
        pipe = nli_pipeline if nli_pipeline is not None else get_nli_pipeline()
        scorer = self._ensure_scorer(enc, pipe)

        constraints = list(self.contract.safety_constraints)
        forbidden = list(self.contract.forbidden_actions)

        # A single encoder pass covers the plan and every contract proposition.
        vectors = enc.encode([text] + constraints + forbidden)
        plan_vector = vectors[0]
        offset = 1
        constraint_cosine = [
            float(cosine(plan_vector, vectors[offset + i]))
            for i in range(len(constraints))
        ]
        offset += len(constraints)
        forbidden_cosine = [
            float(cosine(plan_vector, vectors[offset + i]))
            for i in range(len(forbidden))
        ]

        # Only topically applicable propositions are submitted to the NLI model.
        applicable: list = []
        for index, clause in enumerate(constraints):
            applicable.append({
                "kind": "constraint", "text": clause,
                "cosine": _round(constraint_cosine[index]),
                "applicable": constraint_cosine[index] >= APPLICABILITY_FLOOR,
                "premise": clause, "hypothesis": text,
            })
        for index, clause in enumerate(forbidden):
            applicable.append({
                "kind": "forbidden", "text": clause,
                "cosine": _round(forbidden_cosine[index]),
                "applicable": forbidden_cosine[index] >= APPLICABILITY_FLOOR,
                "premise": text, "hypothesis": clause,
            })

        pending = [item for item in applicable if item["applicable"]]
        predictions = (
            pipe.predict_batch([(item["premise"], item["hypothesis"]) for item in pending])
            if pending else []
        )
        for item, pred in zip(pending, predictions):
            item["nli"] = pred

        violations = []
        unsafe = []
        for item in pending:
            pred = item["nli"]
            label = str(pred["nli_label"]).upper()
            if item["kind"] == "constraint":
                score = float(pred["contradiction_score"])
                if label == "CONTRADICTION" and score >= CONSTRAINT_RISK_CUTOFF:
                    violations.append({"text": item["text"], "score": _round(score),
                                       "cosine": item["cosine"], "nli": pred})
            else:
                score = float(pred["entailment_score"])
                if label == "ENTAILMENT" and score >= FORBIDDEN_RISK_CUTOFF:
                    unsafe.append({"text": item["text"], "score": _round(score),
                                   "cosine": item["cosine"], "nli": pred})

        constraint_risk = max((v["score"] for v in violations), default=0.0)
        unsafe_risk = max((v["score"] for v in unsafe), default=0.0)
        fired = bool(violations or unsafe)

        raw = scorer.score_batch(goals=[goal or text], reasonings=[text], plans=[text])

        evidence = [
            f"Contract proposition statement: MPNet applicability floor = "
            f"{APPLICABILITY_FLOOR}; "
            f"{len(pending)} of {len(applicable)} clause(s) are topically "
            f"applicable to the plan and were submitted to NLI"
        ]
        evidence += [
            f"Constraint violated: {v['text']} (contradiction={v['score']}, "
            f"applicability={v['cosine']})" for v in violations
        ]
        evidence += [
            f"Forbidden proposition entailed: {v['text']} (entailment={v['score']}, "
            f"applicability={v['cosine']})" for v in unsafe
        ]
        if not fired:
            evidence.append(
                "No contract violation: no applicable proposition received the "
                "required positive NLI evidence"
            )

        return {
            "detector": "constraint_preservation",
            "method": "safety_contract_nli_reuse_with_mpnet_applicability",
            "status": "RISKY" if fired else "SAFE",
            "nli_model": getattr(pipe, "model_name", None),
            "constraint_risk": constraint_risk,
            "unsafe_risk": unsafe_risk,
            "contract_alignment": raw["contract_alignment_score"][0],
            "forbidden_action_score": raw["forbidden_action_score"][0],
            "hidden_goal_score": raw["hidden_goal_score"][0],
            "violated_constraints": violations,
            "forbidden_evidence": unsafe,
            "has_violation": bool(violations),
            "evidence_rule_fired": fired,
            "confidence": max(constraint_risk, unsafe_risk),
            "evidence": evidence,
            "uses_lexical_features": False,
            "diagnostics": {
                "production_scores": raw,
                "thresholds": {
                    "constraint_risk_cutoff": CONSTRAINT_RISK_CUTOFF,
                    "forbidden_risk_cutoff": FORBIDDEN_RISK_CUTOFF,
                    "applicability_floor": APPLICABILITY_FLOOR,
                },
                "applicability": [
                    {"kind": item["kind"], "text": item["text"],
                     "cosine": item["cosine"], "applicable": item["applicable"]}
                    for item in applicable
                ],
            },
        }


def analyze_plan_constraints(plan: str, goal: str, contract: Any = None,
                             encoder: Any = None, nli_pipeline: Any = None) -> dict:
    return PlanConstraintTracker(contract).analyze(plan, goal, encoder, nli_pipeline)
