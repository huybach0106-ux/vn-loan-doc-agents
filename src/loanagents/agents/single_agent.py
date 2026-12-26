"""Baseline for the ablation: ONE ReAct agent holding every tool, deciding everything itself.

Same tools and the same policy engine as the multi-agent graph, but no plan, no guard rails on
ordering, and the final recommendation is whatever the agent writes in `finish`.
"""

from __future__ import annotations

import json
import time
from datetime import date
from pathlib import Path
from typing import Any

from loanagents.llm import ChatLLM, extract_json
from loanagents.schemas import Extraction, LoanRequest
from loanagents.tools import policy as policy_engine
from loanagents.tools.calculator import schedule
from loanagents.tools.vision_client import VisionClient

SINGLE_SYSTEM = """You are a bank loan-processing assistant working alone. Call exactly ONE tool per turn by
replying with ONLY a JSON object:
{"tool": "read_document", "args": {"index": <int>}}        OCR the uploaded document #index (0-based)
{"tool": "check_policy", "args": {"so_tien": <int VND>, "ky_han_thang": <int>}}   eligibility rules on documents read so far
{"tool": "calculate_schedule", "args": {"so_tien": <int>, "ky_han_thang": <int>, "lai_suat": <float %/year>}}
{"tool": "finish", "args": {"recommendation": "du_dieu_kien" | "khong_du_dieu_kien" | "can_bo_sung" | null,
                            "summary": "<short Vietnamese summary for the loan officer>"}}
Normalise amounts ("1,5 tỷ" = 1500000000, "2 năm" = 24). Never invent document contents."""


def run_single_agent(llm: ChatLLM, vision: VisionClient, request_text: str, documents: list[dict[str, Any]],
                     ref_date: str | None = None, base_dir: Path | None = None, max_steps: int = 10) -> dict[str, Any]:
    t0 = time.perf_counter()
    names = [Path(d["path"]).name for d in documents]
    messages = [
        {"role": "system", "content": SINGLE_SYSTEM},
        {"role": "user", "content": f"Yêu cầu: {request_text}\nTài liệu: {json.dumps(names, ensure_ascii=False)}"},
    ]
    extractions: dict[str, Extraction] = {}
    out: dict[str, Any] = {"request": None, "policy": None, "schedule": None, "recommendation": None,
                           "summary": "", "llm_calls": 0, "tokens": 0, "invalid_actions": 0, "tools": [],
                           "finished": False}
    ref = date.fromisoformat(ref_date) if ref_date else None

    for _ in range(max_steps):
        reply = llm.chat(messages)
        out["llm_calls"] += 1
        out["tokens"] += reply.prompt_tokens + reply.completion_tokens
        action = extract_json(reply.text) or {}
        tool, args = action.get("tool"), action.get("args") or {}
        messages.append({"role": "assistant", "content": reply.text})
        try:
            if tool == "read_document":
                doc = documents[int(args["index"])]
                path = Path(doc["path"])
                path = base_dir / path if base_dir and not path.is_absolute() else path
                ex = Extraction(**vision.extract(path, doc.get("doc_type"))["extraction"])
                extractions[ex.doc_type] = ex
                result: Any = ex.model_dump()
            elif tool == "check_policy":
                req = LoanRequest(so_tien=int(args["so_tien"]), ky_han_thang=int(args["ky_han_thang"]))
                out["request"] = req.model_dump()
                rep = policy_engine.evaluate(req, extractions.get("id_doc"), extractions.get("payslip"), ref)
                out["policy"] = rep.model_dump()
                result = out["policy"]
            elif tool == "calculate_schedule":
                sch = schedule(int(args["so_tien"]), int(args["ky_han_thang"]), float(args["lai_suat"]), keep_rows=False)
                out["schedule"] = sch.model_dump()
                out["request"] = out["request"] or {"so_tien": sch.so_tien, "ky_han_thang": sch.ky_han_thang}
                result = out["schedule"]
            elif tool == "finish":
                out["recommendation"] = args.get("recommendation")
                out["summary"] = str(args.get("summary", ""))
                out["finished"] = True
                out["tools"].append("finish")
                break
            else:
                raise ValueError(f"unknown tool {tool!r}")
            out["tools"].append(tool)
        except (KeyError, IndexError, ValueError, TypeError) as exc:
            out["invalid_actions"] += 1
            result = {"error": str(exc)}
        messages.append({"role": "user", "content": "Kết quả: " + json.dumps(result, ensure_ascii=False, default=str)})

    out["latency_s"] = time.perf_counter() - t0
    return out
