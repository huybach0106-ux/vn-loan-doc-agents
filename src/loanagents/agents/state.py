from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

WORKERS = ("document", "policy", "calculator")


class AppState(TypedDict, total=False):
    # inputs
    request_text: str
    documents: list[dict[str, Any]]  # [{"path": ..., "doc_type": optional hint}]
    ref_date: str  # ISO date used by the policy engine (fixed in evaluation)
    # planning
    request: dict[str, Any]  # LoanRequest
    rate_override: float | None  # rate stated by the user (calculator-only requests)
    plan: list[str]
    plan_repaired: bool
    intake_fallback: bool
    done: list[str]
    next: str
    # results
    extractions: dict[str, dict[str, Any]]  # doc_type -> Extraction
    policy: dict[str, Any] | None
    schedule: dict[str, Any] | None
    summary: str
    summary_grounded: bool
    status: str  # pending_review | completed | approved | rejected
    decision: dict[str, Any] | None
    # telemetry (reducers accumulate across nodes)
    trace: Annotated[list[dict[str, Any]], operator.add]
    llm_calls: Annotated[int, operator.add]
    tokens: Annotated[int, operator.add]
