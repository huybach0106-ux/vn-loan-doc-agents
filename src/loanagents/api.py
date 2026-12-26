"""Orchestrator API.  uvicorn loanagents.api:app --port 8080

POST /applications                 multipart: request_text + files -> runs until officer review
GET  /applications/{id}            current state
POST /applications/{id}/decision   officer approves / rejects (resumes the graph)
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import __version__
from .agents import is_waiting_for_human, start_application, submit_decision
from .factory import build_from_settings

logger = logging.getLogger("loanagents")
logging.basicConfig(level=logging.INFO, format="%(message)s")

UPLOAD_ROOT = Path(tempfile.gettempdir()) / "loanagents_uploads"
ALLOWED = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILES, MAX_BYTES = 5, 8 * 1024 * 1024

app = FastAPI(title="Loan document agents (demo)", version=__version__)


@lru_cache(maxsize=1)
def get_graph():
    return build_from_settings()


class Decision(BaseModel):
    approve: bool
    officer: str = Field(min_length=2, max_length=64)
    note: str = Field(default="", max_length=1000)


def public_view(app_id: str, state: dict) -> dict:
    """What the officer UI sees. OCR lines and raw extraction stay server-side."""
    ex = state.get("extractions", {})
    return {
        "application_id": app_id,
        "status": state.get("status"),
        "request": state.get("request"),
        "plan": state.get("plan"),
        "documents": {k: {"fields": v["fields"], "missing": v["missing"], "warnings": v["warnings"]} for k, v in ex.items()},
        "policy": state.get("policy"),
        "schedule": {k: v for k, v in (state.get("schedule") or {}).items() if k != "rows"} or None,
        "summary": state.get("summary"),
        "summary_grounded": state.get("summary_grounded"),
        "decision": state.get("decision"),
        "llm_calls": state.get("llm_calls"),
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/applications")
async def create_application(request_text: str = Form(..., min_length=5, max_length=2000),
                             files: list[UploadFile] = File(default=[]), graph=Depends(get_graph)) -> dict:
    if len(files) > MAX_FILES:
        raise HTTPException(400, f"At most {MAX_FILES} files")
    UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(dir=UPLOAD_ROOT))
    docs = []
    try:
        for i, f in enumerate(files):
            suffix = Path(f.filename or "").suffix.lower()
            if suffix not in ALLOWED:
                raise HTTPException(400, f"Unsupported file type {suffix!r}")
            data = await f.read()
            if len(data) > MAX_BYTES:
                raise HTTPException(413, "File too large")
            path = workdir / f"doc_{i}{suffix}"
            path.write_bytes(data)
            docs.append({"path": str(path)})
        app_id, state = start_application(graph, request_text, docs)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)  # images are not kept after extraction
    logger.info(json.dumps({"event": "application", "id": app_id[:8], "status": state.get("status"),
                            "recommendation": (state.get("policy") or {}).get("recommendation")}))
    return public_view(app_id, state)


@app.get("/applications/{app_id}")
def get_application(app_id: str, graph=Depends(get_graph)) -> dict:
    state = graph.get_state({"configurable": {"thread_id": app_id}}).values
    if not state:
        raise HTTPException(404, "Application not found")
    return public_view(app_id, dict(state))


@app.post("/applications/{app_id}/decision")
def decide(app_id: str, decision: Decision, graph=Depends(get_graph)) -> dict:
    state = graph.get_state({"configurable": {"thread_id": app_id}}).values
    if not state:
        raise HTTPException(404, "Application not found")
    if not is_waiting_for_human(graph, app_id):
        raise HTTPException(409, f"Application is not awaiting review (status: {state.get('status')})")
    reco = (state.get("policy") or {}).get("recommendation")
    if decision.approve and reco != "du_dieu_kien" and len(decision.note.strip()) < 10:
        raise HTTPException(422, "Approving against the system recommendation requires a written justification")
    final = submit_decision(graph, app_id, decision.approve, decision.officer, decision.note)
    logger.info(json.dumps({"event": "decision", "id": app_id[:8], "status": final.get("status"),
                            "officer": decision.officer, "override": decision.approve and reco != "du_dieu_kien"}))
    return public_view(app_id, final)
