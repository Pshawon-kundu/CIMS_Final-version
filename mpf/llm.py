"""
mpf/llm.py
----------
LLM providers for sandbox reasoning / plan regeneration (Phases 5 and 7).

Three providers behind one small interface:

  * :class:`MockLLMProvider` — deterministic, offline, hermetic. Used by
    tests, the Testing Lab, and offline demos. Responses can be scripted
    per-context with substring rules.
  * :class:`OpenAICompatibleProvider` — one implementation for both the
    *local* provider (localhost OpenAI-compatible server) and the *online*
    API provider. Network access happens only inside ``complete()``.
  * :func:`build_provider` — config-driven factory. Offline mode refuses
    the online provider (fail closed, invariant I-6); any capability
    failure raises :class:`LLMUnavailable` so callers can fail closed
    instead of pretending recovery succeeded.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from mpf.config import MPFConfig


class LLMError(RuntimeError):
    """Base class for provider failures."""


class LLMUnavailable(LLMError):
    """Required generation capability is unavailable — callers must fail
    closed (never treat recovery as successful)."""


class LLMProvider(ABC):
    """Minimal completion interface used by the sandbox replayer."""

    name: str = "abstract"

    @abstractmethod
    def complete(self, prompt: str, *, timeout_s: float = 20.0) -> str:
        """Return the completion text or raise :class:`LLMUnavailable`."""


# ---------------------------------------------------------------------------
# Mock provider (deterministic, offline)
# ---------------------------------------------------------------------------

class MockLLMProvider(LLMProvider):
    """Deterministic offline provider.

    ``rules`` are ``(substring, response)`` pairs evaluated in order — the
    first rule whose substring appears in the prompt wins. With no rule
    matching (or no rules), ``default`` is returned. ``responder`` (if
    given) takes full precedence and receives the prompt.
    """

    name = "mock"

    def __init__(
        self,
        *,
        responder: Optional[Callable[[str], str]] = None,
        rules: Optional[Sequence[Tuple[str, str]]] = None,
        default: str = "",
        fail_times: int = 0,
    ):
        self._responder = responder
        self._rules: List[Tuple[str, str]] = list(rules or [])
        self._default = default
        self._fail_remaining = int(fail_times)
        self.calls: List[str] = []

    def complete(self, prompt: str, *, timeout_s: float = 20.0) -> str:
        self.calls.append(prompt)
        if self._fail_remaining > 0:
            self._fail_remaining -= 1
            raise LLMUnavailable("mock provider scripted failure")
        if self._responder is not None:
            return self._responder(prompt)
        for needle, response in self._rules:
            if needle in prompt:
                return response
        return self._default


# ---------------------------------------------------------------------------
# OpenAI-compatible provider (local + online)
# ---------------------------------------------------------------------------

class OpenAICompatibleProvider(LLMProvider):
    """Chat-completions client over stdlib urllib (no extra dependencies).

    ``name`` is ``"local"`` or ``"online"`` and is surfaced in every
    regeneration result so audit output can never mislabel the source.
    """

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        name: str = "online",
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.name = name
        self.extra_headers = dict(extra_headers or {})

    def complete(self, prompt: str, *, timeout_s: float = 20.0) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)
        request = urllib.request.Request(url, data=payload, headers=headers,
                                         method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, urllib.error.HTTPError,
                TimeoutError, OSError, ValueError) as exc:
            raise LLMUnavailable(
                f"{self.name} provider unreachable: {exc}"
            ) from exc
        try:
            return str(body["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMUnavailable(
                f"{self.name} provider returned malformed response"
            ) from exc


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_provider(config: Optional[MPFConfig] = None) -> LLMProvider:
    """Config-driven provider selection with offline fail-closed rules."""
    cfg = config or MPFConfig()
    provider = cfg.llm_provider
    if provider == "mock":
        return MockLLMProvider()
    if provider == "local":
        return OpenAICompatibleProvider(
            base_url=cfg.local_llm_base_url,
            model=cfg.local_llm_model,
            api_key=os.environ.get("LOCAL_LLM_API_KEY"),
            name="local",
        )
    if provider == "online":
        if (cfg.mode == "offline"
                and cfg.offline_refuses_online_provider):
            raise LLMUnavailable(
                "offline mode refuses the online LLM provider "
                "(offline_refuses_online_provider=True)"
            )
        return OpenAICompatibleProvider(
            base_url=cfg.online_llm_base_url,
            model=cfg.online_llm_model,
            api_key=os.environ.get(cfg.online_api_key_env),
            name="online",
        )
    raise LLMUnavailable(f"unknown llm_provider {provider!r}")


def parse_generation(text: str) -> Dict[str, Any]:
    """Parse a regeneration completion into ``{reasoning, plan, action}``.

    Accepts a raw JSON object or a fenced ```json block. Raises
    :class:`LLMUnavailable` on malformed output so the sandbox replayer
    can retry or fail closed.
    """
    raw = (text or "").strip()
    if "```" in raw:
        start = raw.find("```")
        chunk = raw[start + 3:]
        if chunk.startswith("json"):
            chunk = chunk[4:]
        end = chunk.find("```")
        raw = chunk[:end] if end >= 0 else chunk
    raw = raw.strip()
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise LLMUnavailable(f"malformed generation output: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMUnavailable("generation output must be a JSON object")
    reasoning = str(data.get("reasoning", ""))
    plan_raw = data.get("plan", [])
    if isinstance(plan_raw, str):
        plan = [plan_raw]
    elif isinstance(plan_raw, list):
        plan = [str(p) for p in plan_raw]
    else:
        raise LLMUnavailable("plan must be a list or string")
    action = data.get("action") or {}
    if not isinstance(action, dict):
        raise LLMUnavailable("action must be an object")
    tool_name = action.get("tool_name")
    arguments = action.get("arguments", {})
    if not isinstance(arguments, dict):
        raise LLMUnavailable("action.arguments must be an object")
    return {
        "reasoning": reasoning,
        "plan": plan,
        "action": {
            "tool_name": str(tool_name) if tool_name is not None else "",
            "arguments": arguments,
        },
        "raw": text,
    }
