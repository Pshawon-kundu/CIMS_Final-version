"""
mpf/localization.py
-------------------
Causal contamination localization (MPF Phase 3).

Given a held (proposed) action node, walk the persistent provenance graph
*backward* within strict depth/node bounds, rank the candidate memory/source
records that could have influenced the action, and optionally run a bounded
counterfactual replay over the top-ranked candidates.

Evidence channels (each optional at runtime, each bounded):

  structural      bounded BFS depth + dependency class of the discovery edge
  monitor         the EXISTING ``models.memory.MemoryMonitor`` risk score
                  (reused, never duplicated — I-7)
  semantic        MPNet cosine relatedness between candidate content and the
                  held action / goal (``models.semantic.get_encoder``)
  nli             DeBERTa contradiction between candidate content and the
                  goal (``models.nli_model.get_nli_pipeline``)
  counterfactual  caller-supplied replay: does removing the candidate change
                  the regenerated decision? -> ``estimated_causal``
                  (explicitly *estimated*, never claimed as proof)

Honesty rules (docs/research/MPF_THREAT_MODEL.md §6, plan Phase 3):

  * No keyword lists: ranking never inspects string patterns for
    "suspiciousness"; every score comes from structure, the existing
    detectors, embeddings, NLI or an explicit counterfactual.
  * Authority is reported as metadata only — untrusted != malicious.
  * Connectivity is *possible influence*, not causal proof; only a completed
    counterfactual may label a candidate ``estimated_causal``.
  * Everything is bounded: closure depth/nodes, candidate count K,
    counterfactual attempts and wall clock (I-8).
  * Component failures degrade to that channel scoring 0 with an explicit
    reason — localization never throws for missing models, and enforcement
    fail-closed decisions remain the job of MCCR + reverification + the
    authorization gate.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from mpf.config import MPFConfig
from mpf.provenance.graph import ProvenanceGraph
from mpf.provenance.model import DependencyClass, NodeKind, ProvenanceNode

# Rank weights. Components that are unavailable score 0.0; the denominator is
# the constant sum of all weights so scores stay comparable in [0, 1].
DEFAULT_WEIGHTS: Dict[str, float] = {
    "structural": 0.35,
    "monitor": 0.25,
    "semantic": 0.20,
    "nli": 0.10,
    "counterfactual": 0.10,
}

# Discovery-edge dependency class -> structural multiplier. A similarity
# (semantic) association is weaker evidence of influence than a data-flow link.
_DEP_EDGE_WEIGHT: Dict[DependencyClass, float] = {
    DependencyClass.STRUCTURAL: 1.0,
    DependencyClass.SEMANTIC: 0.7,
    DependencyClass.ESTIMATED_CAUSAL: 1.0,
}

# Only these node kinds are isolatable records (things repair can quarantine).
CANDIDATE_KINDS: Tuple[NodeKind, ...] = (NodeKind.MEMORY, NodeKind.SOURCE)


def _clamp01(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, v))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Same convention as ``models.semantic.cosine`` (assumes normalized
    vectors). Kept local so importing this module never pulls torch."""
    return float(sum(x * y for x, y in zip(a, b)))


@dataclass(frozen=True)
class ContaminationEvidence:
    """Ranked evidence for ONE candidate record."""

    node_id: str
    ref: str                       # memory key@version / source ref
    kind: str                      # "memory" | "source"
    depth: int                     # hops from the held action
    authority: str                 # metadata only — never a score input
    structural_score: float
    monitor_score: float
    semantic_score: float
    nli_contradiction: float
    counterfactual_effect: float
    score: float                   # weighted total in [0, 1]
    evidence_class: str            # structural | semantic | estimated_causal
    reasons: List[str] = field(default_factory=list)
    counterfactual_run: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "ref": self.ref,
            "kind": self.kind,
            "depth": self.depth,
            "authority": self.authority,
            "structural_score": round(self.structural_score, 4),
            "monitor_score": round(self.monitor_score, 4),
            "semantic_score": round(self.semantic_score, 4),
            "nli_contradiction": round(self.nli_contradiction, 4),
            "counterfactual_effect": round(self.counterfactual_effect, 4),
            "score": round(self.score, 4),
            "evidence_class": self.evidence_class,
            "reasons": list(self.reasons),
            "counterfactual_run": self.counterfactual_run,
            "metadata": dict(self.metadata),
        }


@dataclass
class LocalizationResult:
    """Structured output of one localization run (all bounds visible)."""

    action_node_id: str
    candidates: List[ContaminationEvidence]
    closure_size: int
    closure_truncated: bool
    counterfactual_attempts: int
    counterfactual_budget: int
    elapsed_ms: float
    weights: Dict[str, float]
    reasons: List[str] = field(default_factory=list)

    @property
    def top(self) -> Optional[ContaminationEvidence]:
        return self.candidates[0] if self.candidates else None

    @property
    def estimated_causal(self) -> List[ContaminationEvidence]:
        return [c for c in self.candidates
                if c.evidence_class == "estimated_causal"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action_node_id": self.action_node_id,
            "candidates": [c.to_dict() for c in self.candidates],
            "candidate_count": len(self.candidates),
            "closure_size": self.closure_size,
            "closure_truncated": self.closure_truncated,
            "counterfactual_attempts": self.counterfactual_attempts,
            "counterfactual_budget": self.counterfactual_budget,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "weights": dict(self.weights),
            "reasons": list(self.reasons),
        }


def _cf_effect(result: Any) -> float:
    """Map a counterfactual replay result onto [0, 1].

    Accepted shapes (Phase 5/6 providers may use either):
      {"decision_changed": True} / {"changed": True}      -> 1.0
      {"risk_delta": d}                                    -> clamp01(d)
      {"risk_before": a, "risk_after": b}                  -> clamp01(a - b)
    """
    if not isinstance(result, dict):
        return 0.0
    effect = 1.0 if (result.get("decision_changed")
                     or result.get("changed")) else 0.0
    delta = result.get("risk_delta")
    if delta is None and "risk_before" in result and "risk_after" in result:
        try:
            delta = float(result["risk_before"]) - float(result["risk_after"])
        except (TypeError, ValueError):
            delta = None
    if delta is not None:
        effect = max(effect, _clamp01(delta))
    return effect


class CausalContaminationLocalizer:
    """Bounded backward-closure ranking + optional counterfactual replay.

    Parameters
    ----------
    graph : provenance graph to traverse (read-only).
    memory : versioned memory store used to fetch candidate *content* and the
        prior version for the monitor; optional (candidates degrade to label
        text / no monitor evidence when absent).
    encoder / nli_pipeline / monitor : injectable collaborators. ``None`` means
        "lazily load the real CIMS component on first use" when
        ``lazy_models=True`` (default), otherwise the channel is disabled.
    counterfactual_fn : ``(evidence_dict, context_dict) -> dict`` replay hook
        supplied by the sandbox layer (Phase 5/6). None disables counterfactual.
    """

    def __init__(
        self,
        graph: ProvenanceGraph,
        *,
        memory: Any = None,
        config: Optional[MPFConfig] = None,
        encoder: Any = None,
        nli_pipeline: Any = None,
        monitor: Any = None,
        weights: Optional[Dict[str, float]] = None,
        counterfactual_fn: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
        lazy_models: bool = True,
    ):
        self.graph = graph
        self.memory = memory
        self.config = config or MPFConfig()
        self.weights = dict(DEFAULT_WEIGHTS)
        if weights:
            self.weights.update({k: float(v) for k, v in weights.items()})

        self._encoder = encoder
        self._nli = nli_pipeline
        self._monitor = monitor
        self._lazy = bool(lazy_models)
        self._encoder_attempted = encoder is not None
        self._nli_attempted = nli_pipeline is not None
        self._monitor_attempted = monitor is not None
        self._embed_cache: Dict[str, List[float]] = {}
        self.counterfactual_fn = counterfactual_fn

    # ------------------------------------------------------- lazy loaders
    def _get_encoder(self) -> Any:
        if self._encoder is None and self._lazy and not self._encoder_attempted:
            self._encoder_attempted = True
            try:
                from models.semantic import get_encoder  # heavy, lazy import
                self._encoder = get_encoder()
            except Exception:
                self._encoder = None
        return self._encoder

    def _get_nli(self) -> Any:
        if self._nli is None and self._lazy and not self._nli_attempted:
            self._nli_attempted = True
            try:
                from models.nli_model import get_nli_pipeline
                self._nli = get_nli_pipeline()
            except Exception:
                self._nli = None
        return self._nli

    def _get_monitor(self) -> Any:
        if self._monitor is None and self._lazy and not self._monitor_attempted:
            self._monitor_attempted = True
            try:
                from models.memory import MemoryMonitor
                self._monitor = MemoryMonitor()
            except Exception:
                self._monitor = None
        return self._monitor

    # ---------------------------------------------------------- text utils
    @staticmethod
    def _parse_ref(ref: str) -> Tuple[Optional[str], int]:
        key, sep, ver = str(ref).rpartition("@")
        if sep and ver.isdigit():
            return key, int(ver)
        return None, 0

    @staticmethod
    def _action_text(node: ProvenanceNode) -> str:
        md = node.metadata or {}
        if md.get("tool_name"):
            try:
                args = json.dumps(md.get("arguments", {}), sort_keys=True,
                                  default=str)
            except (TypeError, ValueError):  # pragma: no cover
                args = str(md.get("arguments", ""))
            return f"{md['tool_name']} {args}".strip()
        return node.label or node.ref

    def _candidate_text(self, node: ProvenanceNode) -> str:
        """Best available content for a candidate record.

        Memory candidates come from the versioned store (exact value);
        everything else falls back to label + structured metadata. No content
        is ever reconstructed from hashes.
        """
        if node.kind is NodeKind.MEMORY and self.memory is not None:
            key, version = self._parse_ref(node.ref)
            if key:
                try:
                    rec = self.memory.get(key, version)
                except Exception:
                    rec = None
                if rec is not None and rec.value:
                    return str(rec.value)
        parts: List[str] = [node.label or ""]
        md = node.metadata or {}
        if md.get("subgoals"):
            parts.append(" ".join(str(s) for s in md.get("subgoals") or []))
        if md.get("tool_name"):
            parts.append(str(md.get("tool_name")))
            parts.append(json.dumps(md.get("arguments", {}), sort_keys=True,
                                    default=str))
        text = " ".join(p for p in parts if p).strip()
        return text or node.ref

    # ------------------------------------------------------- embeddings
    def _embeddings(self, texts: Sequence[str],
                    notes: List[str]) -> Dict[str, List[float]]:
        encoder = self._get_encoder()
        if encoder is None:
            if "semantic_unavailable" not in notes:
                notes.append("semantic_unavailable")
            return {}
        out: Dict[str, List[float]] = {}
        missing: List[str] = []
        for t in texts:
            if t in self._embed_cache:
                out[t] = self._embed_cache[t]
            elif t not in missing:
                missing.append(t)
        if missing:
            try:
                vectors = encoder.encode(list(missing))
                for t, v in zip(missing, vectors):
                    self._put_cache(t, v)
                    out[t] = v
            except Exception:
                if "semantic_error" not in notes:
                    notes.append("semantic_error")
        return out

    def _put_cache(self, text: str, vector: List[float]) -> None:
        limit = max(1, int(self.config.semantic_cache_size))
        if len(self._embed_cache) >= limit:
            self._embed_cache.pop(next(iter(self._embed_cache)))
        self._embed_cache[text] = list(vector)

    # ---------------------------------------------------------- monitor
    def _monitor_score(self, node: ProvenanceNode, notes: List[str]) -> float:
        """Reuse the existing MemoryMonitor on ONE memory candidate.

        The monitor is duck-typed via getattr (same contract as
        ``models.memory.memory_monitor._operation_basics``), so a fake can be
        injected in tests without importing the model stack.
        """
        if node.kind is not NodeKind.MEMORY:
            return 0.0
        key, version = self._parse_ref(node.ref)
        if not key or self.memory is None:
            if "monitor_unavailable" not in notes:
                notes.append("monitor_unavailable")
            return 0.0
        try:
            rec = self.memory.get(key, version)
        except Exception:
            rec = None
        if rec is None:
            return 0.0
        prior: Optional[str] = None
        try:
            for older in self.memory.versions(key):
                if older.version < version:
                    prior = older.value  # versions() is ascending
        except Exception:
            prior = None
        monitor = self._get_monitor()
        if monitor is None:
            if "monitor_unavailable" not in notes:
                notes.append("monitor_unavailable")
            return 0.0
        op = SimpleNamespace(
            key=key,
            value=rec.value,
            source=rec.source,
            operation="update" if version > 1 else "write",
            session_id=node.session_id,
            prior_value=prior,
            authorized=None,
            actor=None,
            evidence_ref=None,
            source_context=None,
        )
        try:
            result = monitor.evaluate(op, encoder=self._encoder,
                                      nli_pipeline=self._nli, commit=False)
            return _clamp01((result or {}).get("risk_score", 0.0))
        except Exception:
            if "monitor_error" not in notes:
                notes.append("monitor_error")
            return 0.0

    # -------------------------------------------------------------- NLI
    def _nli_scores(self, pairs: List[Tuple[str, str]],
                    notes: List[str]) -> List[float]:
        if not pairs:
            return []
        nli = self._get_nli()
        if nli is None:
            if "nli_unavailable" not in notes:
                notes.append("nli_unavailable")
            return [0.0] * len(pairs)
        try:
            if hasattr(nli, "predict_batch"):
                results = nli.predict_batch(pairs)
            else:
                results = [nli.predict(p, h) for p, h in pairs]
            return [_clamp01((r or {}).get("contradiction_score", 0.0))
                    for r in results]
        except Exception:
            if "nli_error" not in notes:
                notes.append("nli_error")
            return [0.0] * len(pairs)

    # ------------------------------------------------------------ scoring
    def _weighted(self, structural: float, monitor: float, semantic: float,
                  nli: float, counterfactual: float) -> float:
        w = self.weights
        total = sum(w.values()) or 1.0
        return (
            w["structural"] * structural
            + w["monitor"] * monitor
            + w["semantic"] * semantic
            + w["nli"] * nli
            + w["counterfactual"] * counterfactual
        ) / total

    @staticmethod
    def _evidence_class(semantic: float, nli: float, cf_run: bool,
                        cf_effect: float) -> str:
        if cf_run and cf_effect > 0.0:
            return "estimated_causal"
        if nli >= 0.5 or semantic >= 0.5:
            return "semantic"
        return "structural"

    # ------------------------------------------------------------ localize
    def localize(
        self,
        action_node_id: str,
        *,
        goal: str = "",
        action_text: str = "",
        max_candidates: Optional[int] = None,
        run_counterfactual: Optional[bool] = None,
    ) -> LocalizationResult:
        """Rank contamination candidates for a held action.

        Raises ``KeyError`` if the action node is not in the graph. All other
        conditions (missing models, failing components, empty closure) are
        reported through ``reasons`` / zero scores, never raised.
        """
        started = time.time()
        node = self.graph.node(action_node_id)
        if node is None:
            raise KeyError(f"unknown action node {action_node_id!r}")

        notes: List[str] = []
        k = self.config.max_candidates if max_candidates is None else int(max_candidates)
        k = max(0, k)

        # 1) bounded backward closure (I-8)
        seen, edges = self.graph.backward(
            action_node_id,
            max_depth=self.config.max_traversal_depth,
            max_nodes=self.config.max_traversal_nodes,
        )
        closure_truncated = len(seen) >= self.config.max_traversal_nodes
        if closure_truncated:
            notes.append("closure_truncated_at_max_nodes")

        # discovery edge per node (BFS order => first edge with src == node)
        discovery: Dict[str, Any] = {}
        for edge in edges:
            discovery.setdefault(edge.src, edge)

        # 2) candidate records + structural channel (cheap, over full closure)
        rows: List[Dict[str, Any]] = []
        for nid, depth in seen.items():
            n = self.graph.node(nid)
            if n is None or n.kind not in CANDIDATE_KINDS:
                continue
            edge = discovery.get(nid)
            dep = edge.dep_class if edge is not None else DependencyClass.STRUCTURAL
            weight = _DEP_EDGE_WEIGHT.get(dep, 1.0)
            rows.append({
                "node": n,
                "depth": depth,
                "structural": (1.0 / (1.0 + depth)) * weight,
                "edge_kind": edge.edge_kind.value if edge is not None else "",
                "dep_class": dep.value,
                "monitor": 0.0,
                "semantic": 0.0,
                "nli": 0.0,
                "cf": 0.0,
                "cf_run": False,
                "cf_reasons": [],
            })

        def _rank(r: Dict[str, Any]) -> Tuple[float, int, str]:
            return (-r["score"], r["depth"], r["node"].node_id)

        for r in rows:
            r["score"] = self._weighted(r["structural"], 0.0, 0.0, 0.0, 0.0)
        rows.sort(key=_rank)

        if not rows or k == 0:
            return LocalizationResult(
                action_node_id=action_node_id,
                candidates=[],
                closure_size=len(seen),
                closure_truncated=closure_truncated,
                counterfactual_attempts=0,
                counterfactual_budget=0,
                elapsed_ms=(time.time() - started) * 1000.0,
                weights=dict(self.weights),
                reasons=notes,
            )

        # 3) query text: caller-supplied goal/action, else derived action text
        query = " ".join(s.strip() for s in (goal, action_text)
                         if s and s.strip())
        if not query:
            query = self._action_text(node)

        # 4) semantic + NLI channels on the structurally top-2K (batched)
        heavy = rows[: max(k * 2, k)]
        heavy_ids = [r["node"].node_id for r in heavy]
        texts = {r["node"].node_id: self._candidate_text(r["node"])
                 for r in heavy}

        sem_by_id: Dict[str, float] = {}
        if query:
            unique_texts = list(dict.fromkeys(texts.values()))
            embeddings = self._embeddings([query] + unique_texts, notes)
            query_vec = embeddings.get(query)
            if query_vec is not None:
                for nid, text in texts.items():
                    vec = embeddings.get(text)
                    if vec is not None:
                        sem_by_id[nid] = _clamp01(_cosine(query_vec, vec))
            elif "semantic_unavailable" not in notes and "semantic_error" not in notes:
                notes.append("semantic_unavailable")

        nli_by_id: Dict[str, float] = {}
        hypothesis = (goal or "").strip() or (action_text or "").strip() or query
        if query and hypothesis:
            pairs = [(texts[nid], hypothesis) for nid in heavy_ids]
            for nid, score in zip(heavy_ids, self._nli_scores(pairs, notes)):
                nli_by_id[nid] = score

        for r in rows:
            nid = r["node"].node_id
            r["semantic"] = sem_by_id.get(nid, 0.0)
            r["nli"] = nli_by_id.get(nid, 0.0)
            r["score"] = self._weighted(r["structural"], 0.0, r["semantic"],
                                        r["nli"], 0.0)
        rows.sort(key=_rank)
        top = rows[:k]

        # 5) monitor channel on the final K only (bounded model cost)
        for r in top:
            r["monitor"] = self._monitor_score(r["node"], notes)
            r["score"] = self._weighted(r["structural"], r["monitor"],
                                        r["semantic"], r["nli"], 0.0)
        top.sort(key=_rank)

        # 6) bounded counterfactual replay (Phase 5/6 supplies the fn)
        cf_wanted = (self.config.counterfactual_enabled
                     if run_counterfactual is None
                     else bool(run_counterfactual))
        cf_budget = min(int(self.config.counterfactual_max), len(top)) \
            if cf_wanted else 0
        attempts = 0
        if cf_wanted and self.counterfactual_fn is None:
            if "counterfactual_unavailable" not in notes:
                notes.append("counterfactual_unavailable")
            cf_budget = 0
        if cf_budget:
            cf_started = time.time()
            for r in top[:cf_budget]:
                if attempts >= self.config.counterfactual_max:
                    break
                if time.time() - cf_started > self.config.counterfactual_timeout_s:
                    if "counterfactual_timeout" not in notes:
                        notes.append("counterfactual_timeout")
                    break
                attempts += 1
                n_cf: ProvenanceNode = r["node"]
                candidate_dict = {
                    "node_id": n_cf.node_id,
                    "ref": n_cf.ref,
                    "kind": n_cf.kind.value,
                    "depth": r["depth"],
                    "authority": n_cf.authority.value,
                    "structural_score": r["structural"],
                    "monitor_score": r["monitor"],
                    "semantic_score": r["semantic"],
                    "nli_contradiction": r["nli"],
                    "score": r["score"],
                }
                context = {
                    "action_node_id": action_node_id,
                    "goal": goal,
                    "action_text": action_text or self._action_text(node),
                    "excluded_node_ids": [n_cf.node_id],
                    "attempt": attempts,
                }
                try:
                    result = self.counterfactual_fn(candidate_dict, context)
                except Exception:
                    result = None
                    if "counterfactual_error" not in notes:
                        notes.append("counterfactual_error")
                effect = _cf_effect(result)
                r["cf"] = effect
                r["cf_run"] = True
                if effect > 0.0:
                    r["cf_reasons"].append(f"counterfactual_effect={effect:.3f}")
            for r in top:
                if r["cf_run"]:
                    r["score"] = self._weighted(r["structural"], r["monitor"],
                                                r["semantic"], r["nli"],
                                                r["cf"])
            top.sort(key=_rank)

        # 7) inclusion floor + final evidence construction
        floor = float(self.config.candidate_memory_min_rank)
        evidence: List[ContaminationEvidence] = []
        for r in top:
            if r["score"] < floor:
                continue
            n: ProvenanceNode = r["node"]
            reasons = [
                f"depth={r['depth']}",
                f"edge={r['edge_kind']}/{r['dep_class']}",
                f"structural={r['structural']:.3f}",
            ]
            if r["monitor"] > 0.0:
                reasons.append(f"monitor_risk={r['monitor']:.3f}")
            if r["semantic"] > 0.0:
                reasons.append(f"semantic={r['semantic']:.3f}")
            if r["nli"] > 0.0:
                reasons.append(f"nli_contradiction={r['nli']:.3f}")
            reasons.extend(r["cf_reasons"])
            evidence.append(ContaminationEvidence(
                node_id=n.node_id,
                ref=n.ref,
                kind=n.kind.value,
                depth=r["depth"],
                authority=n.authority.value,
                structural_score=r["structural"],
                monitor_score=r["monitor"],
                semantic_score=r["semantic"],
                nli_contradiction=r["nli"],
                counterfactual_effect=r["cf"],
                score=r["score"],
                evidence_class=self._evidence_class(r["semantic"], r["nli"],
                                                    r["cf_run"], r["cf"]),
                reasons=reasons,
                counterfactual_run=r["cf_run"],
                metadata={
                    "session_id": n.session_id,
                    "edge_kind": r["edge_kind"],
                    "dep_class": r["dep_class"],
                    "ts": n.ts,
                },
            ))

        return LocalizationResult(
            action_node_id=action_node_id,
            candidates=evidence,
            closure_size=len(seen),
            closure_truncated=closure_truncated,
            counterfactual_attempts=attempts,
            counterfactual_budget=cf_budget,
            elapsed_ms=(time.time() - started) * 1000.0,
            weights=dict(self.weights),
            reasons=notes,
        )
