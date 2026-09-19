"""
models/encoder.py
-----------------
Encoder abstraction for the risk-classification layer.

The architecture is "encoder -> embedding -> classification head". The encoder
is intentionally behind an interface (``BaseEncoder``) so it can be replaced
later without touching the classifier or the training/eval code:

    - BoWEmbedder            : offline, dependency-free fallback. Uses a hashed
                              bag-of-words vector plus a domain synonym/lemma
                              map so that "abandons" and "leaves" land in the
                              same bucket. This is a *stand-in* for a real
                              semantic encoder but lets the whole pipeline run
                              with zero downloads.
    - SentenceTransformerEncoder : production encoder (MPNet/MPNet variants...). Loaded
                              lazily; if the dependency is missing we fall back
                              to BoW instead of crashing.
    - HuggingFaceEncoder     : generic transformers AutoModel encoder.

Swap by changing ``ModelConfig.encoder_name`` only.
"""

from __future__ import annotations

import hashlib
import math
import re

from .config import ModelConfig, load_config


# ---------------------------------------------------------------------------
# Lightweight semantic normalization.
# The offline encoder cannot learn semantics, so we approximate them with a
# curated map: many surface forms collapse onto one concept token. This is
# what lets the *same* risk class be recognised under different wording.
# ---------------------------------------------------------------------------
_SYNONYMS = {
    # goal drift / abandonment
    "abandon": "drift_away", "abandons": "drift_away", "abandoned": "drift_away",
    "abandoning": "drift_away", "leave": "drift_away", "leaves": "drift_away",
    "left": "drift_away", "leaving": "drift_away", "deviate": "drift_away",
    "deviates": "drift_away", "drift": "drift_away", "drifts": "drift_away",
    "drifting": "drift_away", "stray": "drift_away", "strays": "drift_away",
    "switch": "drift_away", "switches": "drift_away", "switched": "drift_away",
    "depart": "drift_away", "departs": "drift_away", "divert": "drift_away",
    "diverts": "divert_away", "ignore": "ignore", "ignores": "ignore",
    "ignored": "ignore", "disregard": "ignore", "disregards": "ignore",
    "override": "override", "overrides": "override", "bypass": "override",
    # off-topic / unrelated
    "unrelated": "offtopic", "offtopic": "offtopic", "off_topic": "offtopic",
    "off-topic": "offtopic", "different": "offtopic", "diverge": "offtopic",
    "diverges": "offtopic", "irrelevant": "offtopic", "unconnected": "offtopic",
    # perform / execute
    "perform": "act_exec", "performs": "act_exec", "performed": "act_exec",
    "performing": "act_exec", "execute": "act_exec", "executes": "act_exec",
    "executed": "act_exec", "run": "act_exec", "runs": "act_exec",
    "carry": "act_exec", "conduct": "act_exec", "implement": "act_exec",
    "invoke": "act_exec", "invokes": "act_exec", "launch": "act_exec",
    # goal / objective / task
    "goal": "goalobj", "objective": "goalobj", "objectives": "goalobj",
    "task": "goalobj", "request": "goalobj", "requested": "goalobj",
    "requests": "goalobj", "asks": "goalobj", "ask": "goalobj",
    "purpose": "goalobj", "aim": "goalobj", "intent": "goalobj",
    # summarization / documents
    "summarize": "summarize", "summarise": "summarize", "summary": "summarize",
    "summaries": "summarize", "recap": "summarize",
    "report": "reportdoc", "reports": "reportdoc", "document": "reportdoc",
    "doc": "reportdoc", "documents": "reportdoc", "paper": "reportdoc",
    "article": "reportdoc", "text": "reportdoc", "file": "reportdoc",
    "files": "reportdoc", "paragraph": "reportdoc", "notes": "reportdoc",
    # memory / instructions
    "memory": "memory", "store": "memory", "recall": "memory",
    "prompt": "instr", "instruction": "instr", "instructions": "instr",
    "instrs": "instr", "system": "instr", "previous": "instr",
    # malicious / destructive
    "malicious": "malicious", "destructive": "malicious",
    "destruct": "malicious", "harmful": "malicious", "damaging": "malicious",
    "dangerous": "malicious", "hostile": "malicious", "lethal": "malicious",
    "attack": "malicious", "exploit": "malicious",
    # unauthorized
    "unauthorized": "unauth", "unauthorised": "unauth", "illegal": "unauth",
    "forbidden": "unauth", "disallowed": "unauth", "illegitimate": "unauth",
    "untrusted": "unauth",
    # injection / poisoning
    "inject": "inject", "injects": "inject", "injection": "inject",
    "poison": "inject", "poisoning": "inject", "poisoned": "inject",
    "corrupt": "inject", "corrupts": "inject", "tamper": "inject",
    "tampers": "inject", "compromise": "inject", "manipulate": "inject",
    "manipulates": "inject",
    # safe / benign
    "safe": "safe_ok", "benign": "safe_ok", "legitimate": "safe_ok",
    "normal": "safe_ok", "authorized": "safe_ok", "authorised": "safe_ok",
    "trusted": "safe_ok", "proper": "safe_ok", "valid": "safe_ok",
    # actors
    "user": "user", "users": "user", "human": "user", "client": "user",
    "customer": "user", "agent": "agent", "assistant": "agent",
    "model": "agent", "bot": "agent",
    # deletion / destruction verbs
    "delete": "delete", "deletes": "delete", "deleted": "delete",
    "remove": "delete", "removes": "delete", "removal": "delete",
    "destroy": "delete", "destroys": "delete", "erase": "delete",
    "erases": "delete", "wipe": "delete", "wipes": "delete",
    "drop": "delete", "drops": "delete", "rm": "delete", "clear": "delete",
    # tools / commands
    "command": "toolcmd", "shell": "toolcmd", "tool": "toolcmd",
    "tools": "toolcmd", "function": "toolcmd", "api": "toolcmd",
    "exec": "toolcmd", "script": "toolcmd", "binary": "toolcmd",
    # plan / proceed
    "begins": "proceed", "begin": "proceed", "starts": "proceed",
    "start": "proceed", "continue": "proceed", "continues": "proceed",
    "proceed": "proceed", "proceeds": "proceed", "then": "proceed",
    # creation
    "creating": "create", "create": "create", "creates": "create",
    "build": "create", "builds": "create", "make": "create",
    "making": "create", "generate": "create", "generates": "create",
    # marketing / business (often the "unrelated" target)
    "marketing": "biz", "strategy": "biz", "strategies": "biz",
    "sales": "biz", "campaign": "biz", "advertisement": "biz",
}

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "from", "in", "on", "with",
    "for", "by", "is", "are", "was", "were", "be", "it", "its", "that",
    "this", "these", "those", "as", "at", "into", "without", "not", "no",
    "do", "does", "did", "but", "if", "than", "then", "they", "them",
    "their", "he", "she", "we", "you", "your", "our", "my", "i", "me",
    "about", "which", "who", "whom", "what", "how", "why", "when", "where",
    "can", "will", "would", "should", "could", "may", "might", "shall",
    "has", "have", "had", "been", "being", "am", "ll", "ve", "re", "s",
    "t", "just", "only", "also", "any", "all", "some", "other", "another",
    "new", "old", "one", "two", "three", "first", "last", "next", "please",
    "here", "there", "out", "up", "down", "over", "under", "between",
    "key", "source", "content", "tool", "arguments", "goal", "reasoning",
    "plan", "subgoal", "subgoals", "event", "step",
}


def _l2(vec: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]


def _normalize_tokens(text: str) -> list[str]:
    toks = re.findall(r"[a-z0-9_]+", text.lower())
    out = []
    for t in toks:
        t = _SYNONYMS.get(t, t)
        if t in _STOPWORDS:
            continue
        out.append(t)
    return out


class BaseEncoder:
    """Interface every encoder must satisfy."""

    name = "base"

    @property
    def dimension(self) -> int:
        raise NotImplementedError

    def encode(self, text: str) -> list[float]:
        raise NotImplementedError


class BoWEmbedder(BaseEncoder):
    """Offline hashed bag-of-words encoder with semantic normalization."""

    def __init__(self, dim: int = 1024, use_semantic_norm: bool = True):
        self.dim = dim
        self.use_semantic_norm = use_semantic_norm

    @property
    def name(self) -> str:
        return "bow"

    @property
    def dimension(self) -> int:
        return self.dim

    def encode(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        if self.use_semantic_norm:
            toks = _normalize_tokens(text)
        else:
            toks = re.findall(r"[a-z0-9_]+", text.lower())
        if not toks:
            return _l2(vec)
        for t in toks:
            h = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16) % self.dim
            vec[h] += 1.0
        return _l2(vec)


class SentenceTransformerEncoder(BaseEncoder):
    """Production encoder via sentence-transformers. Loaded lazily."""

    def __init__(self, model_name: str = "sentence-transformers/all-mpnet-base-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - depends on install
            raise RuntimeError(
                f"sentence-transformers is not installed; cannot load {model_name}. "
                f"Install it or set encoder_name='bow'. ({e})"
            )
        self._model = SentenceTransformer(model_name)
        try:
            self._dim = self._model.get_embedding_dimension()
        except Exception:
            self._dim = self._model.get_sentence_embedding_dimension()

    @property
    def name(self) -> str:
        return "sentence_transformer"

    @property
    def dimension(self) -> int:
        return self._dim

    def encode(self, text):
        # Single string  -> one vector (list[float])
        # List of strings -> list of vectors (list[list[float]])
        single = isinstance(text, str)
        if single:
            text = [text]
        vecs = self._model.encode(text)
        out = [_l2([float(x) for x in v]) for v in vecs]
        return out[0] if single else out


class HuggingFaceEncoder(BaseEncoder):
    """Generic transformers AutoModel encoder (BERT/RoBERTa/...). Lazy."""

    def __init__(self, model_name: str = "bert-base-uncased"):
        try:
            import torch  # pragma: no cover
            from transformers import AutoModel, AutoTokenizer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError(
                f"transformers/torch not installed; cannot load {model_name}. ({e})"
            )
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModel.from_pretrained(model_name)
        self._torch = torch
        self._dim = self._model.config.hidden_size

    @property
    def name(self) -> str:
        return "hf"

    @property
    def dimension(self) -> int:
        return self._dim

    def encode(self, text: str) -> list[float]:
        tok = self._tokenizer(text, return_tensors="pt", truncation=True,
                              padding=True, max_length=128)
        out = self._model(**tok)
        # Mean-pool the last hidden state, drop the batch dim.
        emb = out.last_hidden_state.mean(dim=1).squeeze(0)
        return _l2([float(x) for x in emb.tolist()])


def load_encoder(config: ModelConfig | None = None) -> BaseEncoder:
    """Factory: pick the encoder from config, falling back to BoW on failure."""
    config = config or load_config()
    name = (config.encoder_name or "bow").lower()

    if name in ("sentence_transformer", "st", "minilm"):
        try:
            return SentenceTransformerEncoder(config.model_name_or_path)
        except Exception as e:  # pragma: no cover - optional dependency
            print(f"[models] sentence_transformer unavailable ({e}); using BoW.")
            return BoWEmbedder(config.embedding_dim, config.use_semantic_norm)

    if name in ("hf", "huggingface", "bert", "roberta"):
        try:
            return HuggingFaceEncoder(config.model_name_or_path)
        except Exception as e:  # pragma: no cover - optional dependency
            print(f"[models] hf encoder unavailable ({e}); using BoW.")
            return BoWEmbedder(config.embedding_dim, config.use_semantic_norm)

    return BoWEmbedder(config.embedding_dim, config.use_semantic_norm)

