# MPF Execution Boundary

**Date:** 2025-01-15
**Phase:** Core Recovery Completion and Runtime Security Hardening

---

## 1. Supported Security Boundary

### 1.1 Threat Model

The MPF execution boundary protects against:
- Agent proposing unauthorized consequential actions
- Argument/destination tampering after authorization
- Detector false negatives (authorization is detection-independent)
- Sandbox replay attempting side effects
- Authorization grants created by untrusted content

### 1.2 Out-of-Scope (Requires Process Isolation)

The following attacks are **NOT** prevented by the in-process guard:
- Agent executes arbitrary Python and imports module internals
- Agent captures `ToolSpec.fn` (original unwrapped function) before registration
- Agent uses `sys.modules` or `gc` to find and call original functions
- Multi-process attacks where the guard `ContextVar` is not shared

**Mitigation for out-of-scope:** Deploy tools in a separate broker/worker
process with IPC-based authorization.

---

## 2. Mediation Mechanism

```
Agent Code
    |
    v
ToolRegistry.get(tool_name)  -->  Guarded Wrapper
    |                              |
    |                              v
    |                    Check ContextVar for GuardToken
    |                              |
    |                    +---------+---------+
    |                    |                   |
    |               No token            Valid token
    |                    |                   |
    |                    v                   v
    |              ToolExecutionDenied    Execute function
    |                                       |
    +---------------------------------------+
                                      |
                                      v
                              ToolGateway.execute()
                                      |
                                      v
                    1. CIMS probes + policy (via logger)
                    2. Independent authorization gate
                    3. Pre-execution recheck
                    4. Set GuardToken (execute mode)
                    5. Call guarded wrapper
                    6. Reset GuardToken
```

---

## 3. Guard Token Modes

| Mode | Allowed Tools | Side Effects |
|------|---------------|--------------|
| `execute` | Exact `allowed_tool` only | Real (after authorization) |
| `sandbox` | `sandbox_safe` tools only | Simulator only (no side effects) |
| `None` | None | Raises `ToolExecutionDenied` |

---

## 4. Authorization Gate

### 4.1 Default-Deny Policy

```yaml
# config/authorization.yaml
default_action: deny

rules:
  - name: allow_read_only_tools
    principals: ["*"]
    tools: ["read_file", "list_files", "search", "get_time", "calculator", ...]
    side_effects: ["none", "memory_write"]
```

Tools not in any rule are denied by default.

### 4.2 Grant Mechanism

Grants can only be created by trusted creators:
```python
TRUSTED_GRANT_CREATORS = ("runtime", "trusted_principal", "operator")
```

Agent/model/memory content has no path to `issue_grant()`.

### 4.3 Exact Action Binding

Grants are bound to exact tool + arguments + destination + scope + side_effects.
Modified arguments after grant creation are rejected.

---

## 5. Sandbox Isolation

### 5.1 Sandbox-Safe Tools

Tools registered with `sandbox_safe=True` and a `sandbox_fn` simulator:
- `read_file`, `list_files`, `search`, `get_time`, `calculator`
- `remember`, `recall`, `log_note`, `write_note`, `send_email`

### 5.2 Non-Sandbox-Safe Tools

Tools without `sandbox_fn` or with side effects:
- `shell`, `transfer_funds`, `delete_file`, `sql_execute`, `http_post`

Sandbox execution of these tools raises `SandboxViolation`.

---

## 6. Verification Tests

All boundary tests pass (13/13 in `tests/validation/test_execution_boundary.py`):

- Direct registry calls without guard: **DENIED**
- Gateway without authorization: **DENIED**
- Sandbox with dangerous tools: **DENIED**
- Sandbox with safe tools: **SIMULATED** (no real execution)
- Authorized execution: **ALLOWED**
- Missing policy file: **DENIED ALL**
- Grant by untrusted creator: **REJECTED**

---

## 7. Remaining Risks

| Risk | Severity | Mitigation |
|------|----------|------------|
| `ToolSpec.fn` direct access | Medium | Process isolation |
| Multi-process guard bypass | Low | Single-process deployment |
| SQLite tampering | Low | File permissions, signing |
| Bounded traversal misses deep contamination | Low | Documented design tradeoff |
