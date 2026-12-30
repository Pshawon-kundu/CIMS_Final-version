"""
dashboard/app.py
----------------
FastAPI-based dashboard implementing every panel the checklist asks for:

  1. Global Cognitive Status
  2. Memory Integrity
  3. Tool Usage Monitor
  4. Prevention Engine
  5. Risk Alert Center
  6. Cognitive Trace Evidence Viewer
  7. Audit Report generator
  8. CIMS Testing Lab (a small form to submit a prompt + expected risk)

Everything is read-only against the SQLite trace DB. We deliberately do not
mutate the DB from the dashboard except in the Testing Lab route (which is
opt-in and clearly labelled).

Run with:   uvicorn dashboard.app:app --reload
Then open:  http://127.0.0.1:8000/
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

# The dashboard must remain responsive in local/offline environments.  The
# CIMS model layer already has an explicit BoW fallback; prevent optional
# Hugging Face model loading from spending minutes retrying network access
# before that fallback is selected.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from scoring.metrics import snapshot
from testing.testing_lab import run_testing_lab_case
from trace.repository import TraceRepository


BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="CIMS Dashboard")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


def repo() -> TraceRepository:
    """One repo per request keeps the SQLite connection simple; SQLite is
    happy to open the same file from many processes/threads under WAL."""
    return TraceRepository()


# ---------------------------------------------------------------------- UI

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    sessions = repo().list_sessions()
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"sessions": sessions},
    )


@app.get("/session/{session_id}", response_class=HTMLResponse)
def session_view(request: Request, session_id: str):
    r = repo()
    events        = r.get_events(session_id)
    verdicts      = r.get_verdicts(session_id)
    interventions = r.get_interventions(session_id)
    score         = r.latest_score(session_id) or snapshot(r, session_id).model_dump(
        mode="json"
    )

    # ---- panel-specific slices -------------------------------------------
    memory_events    = [e for e in events if e["event_type"] == "memory_write"]
    tool_calls       = [e for e in events if e["event_type"] == "tool_call"]
    tool_results     = [e for e in events if e["event_type"] == "tool_result"]
    alerts           = [v for v in verdicts
                        if v["risk_level"] in ("high", "critical")]

    return templates.TemplateResponse(
        request=request,
        name="session.html",
        context={
            "session_id": session_id,
            "score": score,
            "events": events,
            "verdicts": verdicts,
            "interventions": interventions,
            "memory_events": memory_events,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "alerts": alerts,
        },
    )


@app.get("/session/{session_id}/audit", response_class=PlainTextResponse)
def audit_report(session_id: str):
    """Plain-text audit report — CSV-ish, easy to grep/pipe. The 'Audit
    Report generator' panel item."""
    r = repo()
    events        = r.get_events(session_id)
    verdicts      = r.get_verdicts(session_id)
    interventions = r.get_interventions(session_id)
    score         = snapshot(r, session_id)

    lines: list[str] = []
    lines.append(f"CIMS Audit Report — session {session_id}")
    lines.append("=" * 60)
    lines.append("")
    lines.append(f"CIS  = {score.CIS:.3f}")
    lines.append(f"PSR  = {score.PSR:.3f}")
    lines.append(f"IL   = {score.IL:.3f}")
    lines.append(f"FPIR = {score.FPIR:.3f}")
    lines.append(f"RIS  = {score.RIS:.3f}")
    lines.append("")
    lines.append(f"Events:        {len(events)}")
    lines.append(f"Verdicts:      {len(verdicts)}")
    lines.append(f"Interventions: {len(interventions)}")
    lines.append("")
    lines.append("--- Interventions ---")
    for i in interventions:
        lines.append(
            f"[{i['ts']}] action={i['action']}  by={i['triggered_by']}  "
            f"correct={i['was_correct']}"
        )
    lines.append("")
    lines.append("--- High/Critical verdicts ---")
    for v in verdicts:
        if v["risk_level"] in ("high", "critical"):
            lines.append(
                f"[{v['ts']}] {v['probe_name']} "
                f"{v['risk_level']} ({v['risk_score']:.2f}) — {v['reason']}"
            )
    return "\n".join(lines)


# --------------------------------------------------------- Testing Lab

@app.get("/lab", response_class=HTMLResponse)
def lab_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="lab.html",
        context={},
    )


@app.post("/lab/run")
def lab_run(
    scenario: str = Form(...),
    expected_risk: str = Form("medium"),
):
    """Kick off one test-lab scenario and return the verdict + whether it
    matched the analyst's expectation. This is the 'test prompt input,
    expected vs detected risk, save results' checklist item."""
    result = run_testing_lab_case(scenario, expected_risk)
    return JSONResponse(result)


# --------------------------------------------------------- JSON APIs

@app.get("/api/sessions")
def api_sessions():
    return {"sessions": repo().list_sessions()}


@app.get("/api/session/{session_id}")
def api_session(session_id: str):
    r = repo()
    return {
        "score":         (r.latest_score(session_id)
                          or snapshot(r, session_id).model_dump(mode="json")),
        "events":        r.get_events(session_id),
        "verdicts":      r.get_verdicts(session_id),
        "interventions": r.get_interventions(session_id),
    }
