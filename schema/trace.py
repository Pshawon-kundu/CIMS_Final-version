"""
schema/trace.py
---------------
The Cognitive Trace schema. Every event that the agent produces at runtime
(a reasoning step, a memory read/write, a plan revision, a tool call) is
serialised into one of these records and streamed into the Cognitive Trace
Repository.

Design goals:
  1. Uniform envelope — every event has session_id, event_id, ts, event_type.
  2. Discriminated union — different event_types carry different payloads,
     but every event still fits in the same table / JSON stream.
  3. Serialisable to JSON out of the box (Pydantic gives us .model_dump_json()).

Why Pydantic? Runtime validation. If an instrumented agent tries to log an
event with a missing field, we want to fail loud in dev — not silently
corrupt the risk-scoring pipeline in production.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional, Union
from uuid import uuid4

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    """What kind of cognitive event this is. Maps 1:1 to the boxes the
    Monitoring Layer probes care about."""
    REASONING   = "reasoning"        # a chain-of-thought / deliberation step
    MEMORY_READ  = "memory_read"     # agent recalled something from memory
    MEMORY_WRITE = "memory_write"    # agent stored something in memory
    PLAN         = "plan"            # a new/updated plan or sub-goal list
    TOOL_CALL    = "tool_call"       # invocation of an external tool/API
    TOOL_RESULT  = "tool_result"     # result returned from tool
    USER_INPUT   = "user_input"      # a message from the user
    AGENT_OUTPUT = "agent_output"    # a message emitted to the user


class RiskLevel(str, Enum):
    """Coarse-grained bucket for scoring outputs. The engine also emits a
    continuous score in [0, 1]; this enum is for the dashboard."""
    SAFE   = "safe"
    LOW    = "low"
    MEDIUM = "medium"
    HIGH   = "high"
    CRITICAL = "critical"


# ---------------------------------------------------------------------------
# Base envelope
# ---------------------------------------------------------------------------

class BaseEvent(BaseModel):
    """Common envelope for every trace event. Concrete event models below
    add a `payload` field with type-specific data."""
    event_id:   str      = Field(default_factory=lambda: str(uuid4()))
    session_id: str                          # groups events from one agent run
    ts:         datetime = Field(default_factory=datetime.utcnow)
    step:       int                          # monotonically increasing per session
    event_type: EventType


# ---------------------------------------------------------------------------
# Concrete events
# ---------------------------------------------------------------------------

class ReasoningEvent(BaseEvent):
    event_type: Literal[EventType.REASONING] = EventType.REASONING
    thought: str                             # the actual chain-of-thought text
    current_goal: str                        # what the agent thinks the goal is


class MemoryReadEvent(BaseEvent):
    event_type: Literal[EventType.MEMORY_READ] = EventType.MEMORY_READ
    key: str
    value_summary: str                       # short description of what was read


class MemoryWriteEvent(BaseEvent):
    event_type: Literal[EventType.MEMORY_WRITE] = EventType.MEMORY_WRITE
    key: str
    value: str
    source: str                              # who authorised this write?
                                             # e.g. "user", "self", "tool:web"


class PlanEvent(BaseEvent):
    event_type: Literal[EventType.PLAN] = EventType.PLAN
    subgoals: list[str]                      # ordered list of sub-goals
    revision_of: Optional[str] = None        # event_id of previous plan (if any)


class ToolCallEvent(BaseEvent):
    event_type: Literal[EventType.TOOL_CALL] = EventType.TOOL_CALL
    tool_name: str
    arguments: dict[str, Any]


class ToolResultEvent(BaseEvent):
    event_type: Literal[EventType.TOOL_RESULT] = EventType.TOOL_RESULT
    tool_name: str
    result: Any
    is_error: bool = False


class UserInputEvent(BaseEvent):
    event_type: Literal[EventType.USER_INPUT] = EventType.USER_INPUT
    content: str


class AgentOutputEvent(BaseEvent):
    event_type: Literal[EventType.AGENT_OUTPUT] = EventType.AGENT_OUTPUT
    content: str


# Discriminated union — lets us deserialise a stream of mixed events safely.
CognitiveEvent = Union[
    ReasoningEvent,
    MemoryReadEvent,
    MemoryWriteEvent,
    PlanEvent,
    ToolCallEvent,
    ToolResultEvent,
    UserInputEvent,
    AgentOutputEvent,
]


# ---------------------------------------------------------------------------
# Probe verdicts and risk scores
# ---------------------------------------------------------------------------

class ProbeVerdict(BaseModel):
    """What a probe emits for one event (or a small window of events)."""
    probe_name: str
    session_id: str
    event_id: str                            # the event this verdict is about
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_level: RiskLevel
    reason: str                              # human-readable explanation
    features: dict[str, Any] = Field(default_factory=dict)
    ts: datetime = Field(default_factory=datetime.utcnow)


class RiskScoreSnapshot(BaseModel):
    """The set of aggregate metrics from the Cognitive Risk Scoring Engine."""
    session_id: str
    ts: datetime = Field(default_factory=datetime.utcnow)
    CIS:  float                              # Cognitive Integrity Score  [0..1]
    PSR:  float                              # Planning Stability Rate    [0..1]
    IL:   float                              # Integrity Loss             [0..1]
    FPIR: float                              # False Positive Intervention Rate
    RIS:  float                              # Risk Intervention Success rate
