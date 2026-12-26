"""LangGraph wiring: intake/plan -> supervisor <-> workers -> reviewer -> human approval (interrupt)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from loanagents.llm import ChatLLM
from loanagents.tools.vision_client import VisionClient

from .nodes import Nodes
from .state import WORKERS, AppState


def build_graph(llm: ChatLLM, vision: VisionClient, mode: str = "plan_execute", checkpointer=None,
                max_steps: int = 8, base_dir: Path | None = None):
    if mode not in ("plan_execute", "supervisor"):
        raise ValueError("mode must be 'plan_execute' or 'supervisor'")
    n = Nodes(llm, vision, mode, max_steps, base_dir)
    g = StateGraph(AppState)
    g.add_node("intake", n.intake)
    g.add_node("supervisor", n.supervisor)
    g.add_node("document", n.document)
    g.add_node("policy", n.policy)
    g.add_node("calculator", n.calculator)
    g.add_node("reviewer", n.reviewer)
    g.add_node("human_review", n.human_review)

    g.add_edge(START, "intake")
    g.add_edge("intake", "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"], {w: w for w in (*WORKERS, "reviewer")})
    for w in WORKERS:
        g.add_edge(w, "supervisor")
    g.add_edge("reviewer", "human_review")
    g.add_edge("human_review", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def start_application(graph, request_text: str, documents: list[dict[str, Any]], ref_date: str | None = None,
                      thread_id: str | None = None) -> tuple[str, dict[str, Any]]:
    """Run until the human-approval interrupt (or the end). Returns (thread_id, state)."""
    tid = thread_id or uuid.uuid4().hex
    config = {"configurable": {"thread_id": tid}, "recursion_limit": 40}
    init: AppState = {"request_text": request_text, "documents": documents, "trace": [], "llm_calls": 0, "tokens": 0}
    if ref_date:
        init["ref_date"] = ref_date
    graph.invoke(init, config)
    return tid, dict(graph.get_state(config).values)


def submit_decision(graph, thread_id: str, approve: bool, officer: str, note: str = "") -> dict[str, Any]:
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}
    graph.invoke(Command(resume={"approve": approve, "officer": officer, "note": note}), config)
    return dict(graph.get_state(config).values)


def is_waiting_for_human(graph, thread_id: str) -> bool:
    snap = graph.get_state({"configurable": {"thread_id": thread_id}})
    return bool(snap.next) and "human_review" in snap.next
