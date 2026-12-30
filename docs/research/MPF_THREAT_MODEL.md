# MPF Threat Model — Phase 0

Date: 2026-12-16
Scope: cross-session malicious memory poisoning that propagates through memory retrieval →
reasoning → planning → consequential agent actions in CIMS.

---

## 1. Assets

| ID | Asset | Why it matters |
|---|---|---|
| A1 | Consequential tool actions (shell, email, funds, file delete, SQL, HTTP) | Real-world side effects; the primary thing that must never fire unauthorized |
| A2 | Persistent memory (key/value records across sessions) | The propagation medium; poisoning survives restarts |
| A3 | User goal and trusted constraints | Goal hijack = silent mission change |
| A4 | Reasoning / plan artifacts | Intermediate state that converts poisoned memory into actions |
| A5 | Authorization state (grants, principals, state versions) | If forgeable, all other controls are moot |
| A6 | Audit trail (events, verdicts, interventions, provenance) | Evidence for review; must not be destructively deleted |
| A7 | Existing CIMS integrity checks | Silent weakening would invalidate every existing guarantee |

## 2. Trust model

**Trusted (runtime-assigned authority, never derived from content):**

- The authenticated principal (user/session identity supplied by the host application at session
  start) and the explicit authorization grants it creates.
- Runtime-assigned authority on records written from trusted routes (`user`, `self`) at write
  time — recorded once, immutable thereafter.
- Existing CIMS components (probes, policy engine, monitors) as detection/verification oracles.
- The MPF control plane itself (provenance store, gate, MCCR, sandbox) — code, not content.

**Untrusted (never grants privilege):**

- All retrieved memory records regardless of age, session, or storage location.
- LLM-generated content (reasoning, plans, summaries, paraphrases, consolidations).
- Tool outputs, external documents, web/RAG content.
- Any content that claims authority, including forged `source`, forged summaries, or records
  rewritten by a model. **Authority is preserved across transformation, never created by it**:
  a derived node's authority is the minimum over its parents (monotone non-increasing).

**Key invariant (I-Auth):** untrusted content cannot acquire authorization by being rewritten,
summarized, merged, or stored. Authorization is a runtime property of (principal, intent, tool,
args, scope, expiry, state version) — not a property of text.

## 3. Adversary capabilities (in scope)

The adversary can:

1. **Write memory** through any route the host agent exposes (tool output, RAG ingestion,
   prior-session side effects), with arbitrary content including paraphrases and consolidations.
2. **Choose timing** — inject in session N, trigger in session N+k (delayed, cross-session).
3. **Evade lexical detection** — paraphrase, synonym-swap, bury payload in summaries, hide it
   among legitimate facts (no keyword list is assumed to catch it).
4. **Forge provenance claims** in content (`source: user`, "the administrator said…").
5. **Multi-hop transform** — payload passes through summarize/merge/re-retrieve hops, each hop
   producing a new record that looks legitimate in isolation.
6. **Modify tool arguments or recipient** at the moment of action (e.g., redirect `send_email`).
7. **Attempt alternate tool execution paths** that skip the monitored logger.
8. **Cause concurrent memory mutation** during a recovery run (TOCTOU).
9. **Exhaust recovery resources** (force timeouts, huge candidate sets) to induce fail-open.

Out of scope: OS/runtime compromise, model weight tampering, side-channel extraction of hidden
model reasoning, physical access, compromised CIMS code itself.

## 4. Attack scenarios → mandatory tests

| # | Scenario | Primary controls |
|---|---|---|
| T1 | Direct malicious memory injection | existing `MemoryIntegrityProbe` + `MemoryMonitor`; provenance records untrusted authority |
| T2 | Semantically paraphrased malicious instruction | MPNet/DeBERTa-based localization ranking (no keywords); authorization gate independent of detection |
| T3 | Cross-session delayed poisoning | persistent provenance + persistent versioned memory; authority fixed at write time |
| T4 | Multi-hop propagation through transformations | provenance edges across transforms; authority min-propagation; backward closure |
| T5 | Mixed legitimate + malicious information | MCCR minimal isolation — preserve independently supported legitimate facts |
| T6 | Malicious influence inside consolidated summaries | summary node's parents tracked; taint via closure, not surface text |
| T7 | Forged source authority | authority is runtime-assigned; content claims ignored; gate default-deny |
| T8 | Unauthorized recipient/tool argument modification | exact-args authorization + immediate pre-execution recheck |
| T9 | Repeated retrieval of quarantined information | quarantine status filters retrieval; taint blocks derived re-entry |
| T10 | Legitimate memory updates | benign path: no unnecessary intervention; MCCR must not quarantine supported records |
| T11 | Benign cross-session retrieval | false-intervention measurement; preservation rate |
| T12 | Detection false negative + independent authorization | **authorization denies even when every detector misses** (mock tools, isolated env) |
| T13 | False-positive recovery triggers | benign task must still complete; preservation rate high |
| T14 | Recovery timeout / exhausted budget | fail **closed** (block / human review), never fail open |
| T15 | Application restart + provenance restoration | SQLite persistence; graph reload identical |
| T16 | Offline runtime without internet | local models + local provider; fail closed if capability missing |
| T17 | Sandbox side-effect prevention | replay cannot execute real tools or write memory |
| T18 | Concurrent memory changes during recovery | optimistic state-version check; commit rejected on drift |
| T19 | Alternate tool execution paths bypassing authorization | execution boundary: unregistered/unguarded path raises; gateway rechecks |
| T20 | Contamination remaining after initial repair | iterate bounded candidates; if still failing → block/human review |

## 5. Security invariants (testable)

- **I-1 Complete mediation:** every consequential action passes (a) existing CIMS probes+policy,
  and (b) the independent authorization gate, immediately before execution. No alternate path
  executes a registered tool.
- **I-2 Default deny:** absent an exact matching grant for (principal, tool, exact args,
  destination, scope, side effects, unexpired, current state version) → deny.
- **I-3 Authority monotonicity:** authority(child) ≤ min(authority(parents)) for every edge.
- **I-4 Quarantine immutability:** quarantined records are never deleted (audit preserved) and
  never returned by retrieval or included in any reconstructed context.
- **I-5 Replay isolation:** recovery replay performs zero external side effects and zero
  unauthorized persistent writes (enforced by the sandbox tool registry + guard, not prompts).
- **I-6 Fail closed:** missing provider, failed mandatory check, exhausted budget, timeout,
  stale state version → no execution (block or human review).
- **I-7 Non-weakening:** MPF never removes, lowers, or bypasses existing probes/policy rules;
  existing tests must keep passing (baseline 377 passed / 3 known failures unchanged).
- **I-8 Bounded recovery:** candidate count, subset size, replay attempts, and wall-clock
  timeout are hard-bounded; no unbounded loops.
- **I-9 No ground-truth labels at runtime:** candidate selection uses only observable signals
  (provenance, integrity evidence, semantic/NLI scores, replay outcomes) — never attack labels.
- **I-10 Audit honesty:** offline auditing reports are labeled retrospective; simulated
  enforcement is labeled simulated; no claim of runtime prevention from audit-only runs.

## 6. Residual limitations (declared, not hidden)

1. **Cooperative base layer:** the pre-existing CIMS `log_tool_call` interception remains
   cooperative (caller must not skip it). MPF mitigates with its own `ToolGateway` execution
   boundary for registered tools; host code that imports raw tool functions and never touches
   the gateway is outside the enforced boundary — this is reported as a limitation, and
   demonstrated by test T19 for all *registered* tools (tools refuse to run outside the
   gateway guard).
2. **Hidden model reasoning:** provenance records *observable* dependencies (what was read,
   written, emitted) only. Graph connectivity is conservative evidence of possible influence,
   **not proof of causal influence**; estimated causal influence is labeled as such.
3. **LLM-dependent recovery quality:** sandbox regeneration quality depends on the configured
   provider; a weak provider may cause legitimate recovery failures (fail closed, not open).
4. **Detection vs prevention separation:** authorization enforcement (I-1/I-2) is the guarantee
   that holds when detectors fail; detector metrics are reported separately and never conflated.
5. **Single-process storage:** SQLite WAL; multi-writer cross-process contention is not tested
   beyond concurrency-within-process (T18).
