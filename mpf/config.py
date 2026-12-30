"""
mpf/config.py
-------------
Configuration for the Malicious Propagation Firewall (MPF) and the Minimal
Causal Contamination Repair (MCCR) search.

Everything is bounded: candidate counts, subset sizes, replay attempts,
traversal depth and wall-clock recovery timeouts are hard limits so that
recovery can never loop unboundedly (threat-model invariant I-8).

Loading order (later wins):
    1. dataclass defaults below
    2. config/mpf.yaml (if present)
    3. explicit overrides passed to MPFConfig.from_dict(...)
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Optional

_PKG_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MPF_CONFIG_PATH = _PKG_ROOT / "config" / "mpf.yaml"
DEFAULT_AUTHORIZATION_POLICY_PATH = _PKG_ROOT / "config" / "authorization.yaml"
DEFAULT_STORAGE_PATH = _PKG_ROOT / "data" / "mpf.db"

VALID_MODES = ("online", "offline", "audit")
VALID_LLM_PROVIDERS = ("mock", "local", "online")


@dataclass
class MPFConfig:
    # ----------------------------------------------------------------- mode
    mode: str = "online"                       # online | offline | audit
    fail_closed: bool = True                   # I-6: never fail open

    # ------------------------------------------------------------- storage
    storage_path: str = str(DEFAULT_STORAGE_PATH)

    # ---------------------------------------------------------- provenance
    max_traversal_depth: int = 16              # backward closure depth bound
    max_traversal_nodes: int = 512             # backward closure node bound
    max_active_context: int = 32               # observable parents per artifact
    record_semantic_edges: bool = True         # semantic-similarity edges (ranked separately)

    # ------------------------------------------------------- localization
    max_candidates: int = 8                    # K: max contamination candidates ranked
    counterfactual_enabled: bool = True
    counterfactual_max: int = 4                # bounded counterfactual replays
    counterfactual_timeout_s: float = 10.0
    semantic_cache_size: int = 2048
    candidate_memory_min_rank: float = 0.0     # inclusion floor for ranked candidates

    # -------------------------------------------------------------- MCCR
    max_subset_size: int = 3                   # s: max records isolated per candidate
    max_replay_attempts: int = 6               # total sandbox replays per recovery
    recovery_timeout_s: float = 30.0           # wall-clock budget per recovery run
    preservation_weight: float = 1.0           # w_loss: legitimate information loss cost
    recovery_cost_weight: float = 0.25         # w_cost: per-replay recovery cost
    risk_acceptance_threshold: float = 0.5     # post-recovery risk must be < this
    beam_width: int = 4                        # beam used when candidates > max_candidates
    require_authorization_on_replay: bool = True

    # ------------------------------------------------------ authorization
    authorization_policy_path: str = str(DEFAULT_AUTHORIZATION_POLICY_PATH)
    authorization_ttl_s: float = 300.0         # default grant/request expiry
    recheck_before_execute: bool = True        # immediate pre-execution recheck (I-1)

    # -------------------------------------------------------------- LLM
    llm_provider: str = "mock"                 # mock | local | online
    local_llm_base_url: str = "http://localhost:11434/v1"
    local_llm_model: str = "llama3.2"
    online_llm_base_url: str = "https://api.openai.com/v1"
    online_llm_model: str = "gpt-4o-mini"
    online_api_key_env: str = "OPENAI_API_KEY"
    llm_timeout_s: float = 20.0
    offline_refuses_online_provider: bool = True

    # ------------------------------------------------------------- sandbox
    sandbox_replay_timeout_s: float = 15.0
    sandbox_max_attempts: int = 6

    # ------------------------------------------------------------- audit
    audit_label: str = "offline_audit"

    extra: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------ loading
    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]] = None, *,
                  config_path: Optional[Path | str] = None) -> "MPFConfig":
        merged: Dict[str, Any] = {}
        path = Path(config_path) if config_path is not None else DEFAULT_MPF_CONFIG_PATH
        if path is not None and Path(path).exists():
            import yaml

            with open(path, "r", encoding="utf-8") as fh:
                loaded = yaml.safe_load(fh) or {}
            if not isinstance(loaded, dict):
                raise ValueError(f"MPF config root must be a mapping: {path}")
            merged.update(loaded)
        if data:
            merged.update(data)
        known = {f.name for f in fields(cls)}
        kwargs = {k: v for k, v in merged.items() if k in known}
        kwargs["extra"] = {k: v for k, v in merged.items() if k not in known}
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, config_path: Optional[Path | str] = None) -> "MPFConfig":
        return cls.from_dict(config_path=config_path)

    def validate(self) -> None:
        if self.mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {self.mode!r}")
        if self.llm_provider not in VALID_LLM_PROVIDERS:
            raise ValueError(
                f"llm_provider must be one of {VALID_LLM_PROVIDERS}, got {self.llm_provider!r}"
            )
        if self.mode == "offline" and self.llm_provider == "online" and self.offline_refuses_online_provider:
            raise ValueError(
                "offline mode refuses the online LLM provider "
                "(offline_refuses_online_provider=True); use 'local' or 'mock'"
            )
        for name in ("max_candidates", "max_subset_size", "max_replay_attempts",
                     "max_traversal_depth", "max_traversal_nodes", "counterfactual_max"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if not 0.0 <= self.risk_acceptance_threshold <= 1.0:
            raise ValueError("risk_acceptance_threshold must be in [0, 1]")
        if self.recovery_timeout_s <= 0:
            raise ValueError("recovery_timeout_s must be > 0")

    def to_dict(self) -> Dict[str, Any]:
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "extra"}
        out.update(self.extra)
        return out
