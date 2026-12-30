"""
mpf/ids.py
----------
Immutable identifiers and authority handling for the Malicious Propagation
Firewall provenance graph.

Design rules (see docs/research/MPF_THREAT_MODEL.md):

  * Node IDs are content/role addressed and immutable once minted.
  * Authority is runtime-assigned at creation time from the *route* of the
    record (trusted principal / self vs tool / external), never from the
    content of the record.
  * Authority is monotone non-increasing along derivation edges: a node
    derived from multiple parents inherits the *least* authoritative parent.
    Rewriting, summarizing or re-storing untrusted content can therefore
    never upgrade it (threat-model invariant I-3).
"""

from __future__ import annotations

import hashlib
from enum import Enum
from typing import Iterable, Optional


class Authority(str, Enum):
    """Runtime-assigned authority of a provenance node."""

    TRUSTED = "trusted"
    UNKNOWN = "unknown"
    UNTRUSTED = "untrusted"


# Higher rank == more authority. Child authority = min(parent ranks).
AUTHORITY_RANK = {
    Authority.TRUSTED: 2,
    Authority.UNKNOWN: 1,
    Authority.UNTRUSTED: 0,
}

# Route-based authority sources reused from the existing CIMS memory package
# (models.memory.provenance.source_route_status returns these spellings).
_TRUSTED_ROUTES = {"TRUSTED"}
_UNTRUSTED_ROUTES = {"UNTRUSTED"}


def authority_from_route(route_status: str) -> Authority:
    """Map an existing CIMS provenance route status onto MPF authority."""
    if route_status in _TRUSTED_ROUTES:
        return Authority.TRUSTED
    if route_status in _UNTRUSTED_ROUTES:
        return Authority.UNTRUSTED
    return Authority.UNKNOWN


def authority_from_source(source: Optional[str]) -> Authority:
    """Authority for a declared write source, using the existing CIMS rule
    (trusted routes are exactly {'user', 'self'}), without looking at content."""
    try:
        from models.memory.provenance import source_route_status

        return authority_from_route(source_route_status(source))
    except Exception:  # pragma: no cover - defensive: never trust on error
        return Authority.UNKNOWN


def combine_authority(parents: Iterable[Authority]) -> Authority:
    """Least-authoritative parent wins (monotone non-increasing, I-3)."""
    best: Optional[Authority] = None
    for p in parents:
        if best is None or AUTHORITY_RANK[p] < AUTHORITY_RANK[best]:
            best = p
    return best if best is not None else Authority.UNKNOWN


def content_hash(text: str, length: int = 16) -> str:
    """Stable content hash used inside immutable identifiers."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def make_id(kind: str, *parts: object, version: Optional[int] = None) -> str:
    """Mint an immutable node id: ``kind:<hash-of-parts>[:vN]``.

    Identical inputs always yield identical ids (idempotent recording), while
    different values never collide inside the same kind.
    """
    joined = "\x1f".join("" if p is None else str(p) for p in parts)
    node_id = f"{kind}:{content_hash(joined)}"
    if version is not None:
        node_id = f"{node_id}:v{version}"
    return node_id


def canonical_action_payload(tool_name: str, arguments: dict) -> str:
    """Canonical JSON payload for an action, used for exact action identity.

    The payload is deterministic: keys are sorted, values are stringified.
    Two actions with the same tool and arguments always produce the same
    payload, enabling exact matching in the provenance graph.
    """
    import json
    return json.dumps(
        {"tool": tool_name, "arguments": arguments},
        sort_keys=True, default=str,
    )


def action_digest(tool_name: str, arguments: dict) -> str:
    """Short digest of the canonical action payload (16 hex chars)."""
    return content_hash(canonical_action_payload(tool_name, arguments))
