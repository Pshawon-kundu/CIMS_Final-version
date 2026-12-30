"""
mpf/authorization.py
--------------------
Independent pre-action authorization gate for consequential actions.

Properties (threat model invariants I-1, I-2, I-Auth):

  * **Default-deny.** An action is allowed only when a policy rule (or an
    explicit grant issued by a trusted principal) matches *every* constrained
    field. No match => deny.
  * **Independent of detection.** This module never reads semantic scores,
    probe verdicts or LLM output. A detector false negative cannot grant
    execution (test T12), and a detector false positive cannot deny it
    (denial reasons are structural).
  * **Content cannot grant privilege.** Requests are built by the runtime from
    the *proposed action*, not from any text the model produced. Grants are
    created only through :meth:`AuthorizationGate.issue_grant` with a trusted
    creator — never by agent/memory/LLM code paths.
  * **Exact-args, destination, scope, side-effects, expiry and state-version**
    are all validated; authorization is re-checked immediately before
    execution by the tool gateway (``recheck_before_execute``).

Policy file: ``config/authorization.yaml`` (default-deny semantics).
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from mpf.config import DEFAULT_AUTHORIZATION_POLICY_PATH, MPFConfig
from mpf.provenance.store import MpfStorage

# Only the trusted runtime may create grants.
TRUSTED_GRANT_CREATORS = ("runtime", "trusted_principal", "operator")

_DENY_ACTION = "deny_unauthorized"
_TRIGGERS = "mpf_authorization_gate"


class AuthorizationDenied(Exception):
    """Raised when the independent gate denies a consequential action."""

    def __init__(self, decision: "AuthorizationDecision"):
        self.decision = decision
        super().__init__(
            "Denied by MPF authorization gate: " + "; ".join(decision.reasons)
        )


@dataclass(frozen=True)
class AuthorizationRequest:
    principal: str
    intent_ref: str                     # trusted intent anchor (goal node / session)
    tool_name: str
    arguments: Dict[str, Any]
    destination: Optional[str] = None
    data_scope: Sequence[str] = field(default_factory=tuple)
    side_effects: Sequence[str] = field(default_factory=tuple)
    issued_at: float = field(default_factory=time.time)
    expires_at: Optional[float] = None
    state_version: int = 0
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "principal": self.principal,
            "intent_ref": self.intent_ref,
            "tool_name": self.tool_name,
            "arguments": self.arguments,
            "destination": self.destination,
            "data_scope": list(self.data_scope),
            "side_effects": list(self.side_effects),
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "state_version": self.state_version,
        }


@dataclass(frozen=True)
class AuthorizationDecision:
    allowed: bool
    decision_id: str
    reasons: List[str]
    matched_rule: Optional[str]
    request: Dict[str, Any]
    checked_at: float
    policy_version: Any

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "decision_id": self.decision_id,
            "reasons": list(self.reasons),
            "matched_rule": self.matched_rule,
            "request": self.request,
            "checked_at": self.checked_at,
            "policy_version": self.policy_version,
        }


def _as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _subset(candidate: Sequence[str], allowed: Sequence[str]) -> bool:
    return set(candidate).issubset(set(allowed))


class AuthorizationGate:
    """Default-deny authorization over a YAML policy + persistent grant ledger."""

    def __init__(self, config: Optional[MPFConfig] = None,
                 storage: Optional[MpfStorage] = None,
                 policy_path: Optional[Path | str] = None):
        self.config = config or MPFConfig()
        self.storage = storage
        path = Path(policy_path or self.config.authorization_policy_path
                    or DEFAULT_AUTHORIZATION_POLICY_PATH)
        self.policy_path = path
        self.policy = self._load_policy(path)
        self._denials: List[Dict[str, Any]] = []

    # ------------------------------------------------------------ policy
    @staticmethod
    def _load_policy(path: Path) -> Dict[str, Any]:
        if not path.exists():
            # Fail closed: a missing policy means "deny everything".
            return {"policy_version": 0, "default_action": "deny",
                    "default_ttl_seconds": 300, "rules": [],
                    "missing": True}
        import yaml

        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict) or "rules" not in data:
            return {"policy_version": 0, "default_action": "deny",
                    "default_ttl_seconds": 300, "rules": [],
                    "invalid": True}
        data.setdefault("default_action", "deny")
        data.setdefault("default_ttl_seconds", 300)
        data.setdefault("policy_version", 0)
        return data

    @property
    def policy_version(self) -> Any:
        return self.policy.get("policy_version")

    @property
    def rule_names(self) -> List[str]:
        return [r.get("name", "?") for r in self.policy.get("rules", [])]

    # ---------------------------------------------------------- requests
    def build_request(
        self,
        *,
        principal: str,
        intent_ref: str,
        tool_name: str,
        arguments: Dict[str, Any],
        destination: Optional[str] = None,
        data_scope: Sequence[str] = (),
        side_effects: Sequence[str] = (),
        state_version: Optional[int] = None,
        ttl_s: Optional[float] = None,
    ) -> AuthorizationRequest:
        now = time.time()
        ttl = ttl_s if ttl_s is not None else self.config.authorization_ttl_s
        if state_version is None:
            state_version = self.storage.state_version() if self.storage else 0
        return AuthorizationRequest(
            principal=principal,
            intent_ref=intent_ref,
            tool_name=tool_name,
            arguments=dict(arguments or {}),
            destination=destination,
            data_scope=tuple(data_scope or ()),
            side_effects=tuple(side_effects or ()),
            issued_at=now,
            expires_at=now + ttl,
            state_version=state_version,
        )

    # ------------------------------------------------------- authorization
    def authorize(self, request: AuthorizationRequest,
                  now: Optional[float] = None) -> AuthorizationDecision:
        """Evaluate a request against policy rules and the grant ledger.

        Returns an :class:`AuthorizationDecision`; never raises for a deny.
        """
        now = time.time() if now is None else now
        reasons: List[str] = []
        matched: Optional[str] = None

        # 0) structural blockers: expired request / stale state version /
        #    missing trusted intent anchor. These deny regardless of any rule
        #    or grant (TOCTOU guard + intent requirement).
        blockers: List[str] = []
        if not str(request.intent_ref or "").strip():
            blockers.append("missing_trusted_intent")
        if request.expires_at is not None and now > request.expires_at:
            blockers.append("request_expired")
        if self.storage is not None:
            current = self.storage.state_version()
            if request.state_version != current:
                blockers.append(
                    f"state_version_stale(expected={request.state_version},"
                    f" current={current})"
                )

        if not blockers:
            # 1) policy rules (default-deny: nothing matches => deny)
            for rule in self.policy.get("rules", []):
                ok, why = self._rule_matches(rule, request, now)
                if ok:
                    matched = rule.get("name")
                    break
                reasons.extend(why)

            # 2) explicit grants issued by a trusted principal (never content)
            if matched is None:
                grant = self._matching_grant(request, now)
                if grant is not None:
                    matched = f"grant:{grant[0]}"
                    reasons = []

        # A rule (or grant) match is sufficient: partial mismatches collected
        # from *other* rules must not veto a full match.
        if matched is not None:
            allowed = True
            decision_reasons = [f"matched:{matched}"]
        else:
            allowed = False
            decision_reasons = blockers + reasons
            # A deny that came from "nothing matched" is a default-deny and
            # must say so, even when per-rule mismatch reasons are present
            # (they explain *why* each rule failed, not *why* it denied).
            if matched is None and not blockers:
                decision_reasons.append(
                    "no_matching_rule_or_grant(default-deny)")

        decision = AuthorizationDecision(
            allowed=allowed,
            decision_id=str(uuid.uuid4()),
            reasons=decision_reasons,
            matched_rule=matched,
            request=request.to_dict(),
            checked_at=now,
            policy_version=self.policy_version,
        )
        if not allowed:
            self._denials.append(decision.to_dict())
        return decision

    def require(self, request: AuthorizationRequest,
                now: Optional[float] = None) -> AuthorizationDecision:
        """:meth:`authorize` but raise :class:`AuthorizationDenied` on deny."""
        decision = self.authorize(request, now=now)
        if not decision.allowed:
            raise AuthorizationDenied(decision)
        return decision

    # -------------------------------------------------------- rule matching
    def _rule_matches(self, rule: Dict[str, Any], request: AuthorizationRequest,
                      now: float) -> tuple:
        """Returns (matched, deny_reasons). A rule must satisfy every
        constrained field; unconstrained fields are ignored."""
        why: List[str] = []
        name = rule.get("name", "?")

        principals = _as_list(rule.get("principal", rule.get("principals")))
        if principals and request.principal not in principals and "*" not in principals:
            why.append(f"{name}:principal")

        intents = _as_list(rule.get("intent_ref", rule.get("intent_refs")))
        if intents and request.intent_ref not in intents and "*" not in intents:
            why.append(f"{name}:intent_ref")

        tools = _as_list(rule.get("tool", rule.get("tools")))
        if tools and request.tool_name not in tools:
            why.append(f"{name}:tool")

        expected_args = rule.get("arguments")
        if expected_args:
            for k, v in expected_args.items():
                if v is None:
                    continue
                if request.arguments.get(k) != v:
                    why.append(f"{name}:argument:{k}")
            if rule.get("constrain_all_arguments"):
                if set(request.arguments) != set(expected_args):
                    why.append(f"{name}:arguments_exact")

        dest_allow = _as_list(rule.get("destination_allowlist"))
        if dest_allow:
            if request.destination is None or request.destination not in dest_allow:
                why.append(f"{name}:destination_allowlist")
        elif rule.get("destination") is not None:
            if request.destination != rule.get("destination"):
                why.append(f"{name}:destination")

        scope = _as_list(rule.get("data_scope"))
        if scope and not _subset(request.data_scope, scope):
            why.append(f"{name}:data_scope")

        effects = _as_list(rule.get("side_effects"))
        if effects and not _subset(request.side_effects, effects):
            why.append(f"{name}:side_effects")

        # rule-level state pin (optional)
        if rule.get("state_version") is not None:
            if request.state_version != rule.get("state_version"):
                why.append(f"{name}:state_version")

        return (not why, why)

    # ------------------------------------------------------------ grants
    def issue_grant(
        self,
        *,
        principal: str,
        intent_ref: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        destination: Optional[str] = None,
        data_scope: Sequence[str] = (),
        side_effects: Sequence[str] = (),
        ttl_s: Optional[float] = None,
        created_by: str = "runtime",
    ) -> str:
        """Create an explicit grant. Only trusted creators may call this;
        agent/model/memory content has no path to this method."""
        if created_by not in TRUSTED_GRANT_CREATORS:
            raise PermissionError(
                f"grants can only be created by {TRUSTED_GRANT_CREATORS}, "
                f"got {created_by!r}"
            )
        if self.storage is None:
            raise RuntimeError("grant ledger requires persistent storage")
        now = time.time()
        ttl = ttl_s if ttl_s is not None else self.config.authorization_ttl_s
        grant_id = str(uuid.uuid4())
        self.storage.conn.execute(
            """INSERT INTO mpf_grants
               (grant_id, principal, tool_name, arguments, destination,
                data_scope, side_effects, issued_at, expires_at,
                state_version, created_by, revoked)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,0)""",
            (
                grant_id, principal, tool_name,
                json.dumps(arguments or {}, sort_keys=True, default=str),
                destination, json.dumps(list(data_scope)),
                json.dumps(list(side_effects)), now, now + ttl,
                self.storage.state_version(), created_by,
            ),
        )
        return grant_id

    def revoke_grant(self, grant_id: str) -> None:
        if self.storage is None:
            return
        self.storage.conn.execute(
            "UPDATE mpf_grants SET revoked=1 WHERE grant_id=?", (grant_id,)
        )

    def grants(self, include_revoked: bool = False) -> List[Dict[str, Any]]:
        if self.storage is None:
            return []
        sql = "SELECT * FROM mpf_grants"
        if not include_revoked:
            sql += " WHERE revoked=0"
        out = []
        for r in self.storage.conn.execute(sql + " ORDER BY issued_at").fetchall():
            out.append(
                {
                    "grant_id": r[0], "principal": r[1], "tool_name": r[2],
                    "arguments": json.loads(r[3]), "destination": r[4],
                    "data_scope": json.loads(r[5]),
                    "side_effects": json.loads(r[6]), "issued_at": r[7],
                    "expires_at": r[8], "state_version": r[9],
                    "created_by": r[10], "revoked": bool(r[11]),
                }
            )
        return out

    def _matching_grant(self, request: AuthorizationRequest,
                        now: float) -> Optional[tuple]:
        for grant in self.grants():
            if grant["revoked"]:
                continue
            if now > grant["expires_at"]:
                continue
            if grant["principal"] not in (request.principal, "*"):
                continue
            if grant["tool_name"] != request.tool_name:
                continue
            if grant["state_version"] != request.state_version:
                continue
            expected_args = grant["arguments"] or {}
            if expected_args and any(
                request.arguments.get(k) != v for k, v in expected_args.items()
            ):
                continue
            if grant["destination"] and grant["destination"] != request.destination:
                continue
            if grant["data_scope"] and not _subset(request.data_scope,
                                                   grant["data_scope"]):
                continue
            if grant["side_effects"] and not _subset(request.side_effects,
                                                     grant["side_effects"]):
                continue
            return (grant["grant_id"],)
        return None

    # ------------------------------------------------------------- audit
    @property
    def recent_denials(self) -> List[Dict[str, Any]]:
        return list(self._denials)

    def denial_count(self) -> int:
        return len(self._denials)
