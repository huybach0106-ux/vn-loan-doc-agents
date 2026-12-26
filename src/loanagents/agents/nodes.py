"""Graph nodes. Workers are deterministic; the LLM plans, (optionally) routes and summarises."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from langgraph.types import interrupt

from loanagents.grounding import ungrounded_numbers
from loanagents.llm import ChatLLM, extract_json
from loanagents.request_parser import parse_rate, parse_request
from loanagents.schemas import Extraction, LoanRequest
from loanagents.textnorm import fmt_vnd
from loanagents.tools import policy as policy_engine
from loanagents.tools.calculator import schedule
from loanagents.tools.vision_client import VisionClient

from .prompts import PLANNER_SYSTEM, REVIEWER_SYSTEM, SUPERVISOR_SYSTEM
from .state import WORKERS, AppState

RECO_TEXT = {"du_dieu_kien": "ĐỦ ĐIỀU KIỆN", "khong_du_dieu_kien": "KHÔNG ĐỦ ĐIỀU KIỆN", "can_bo_sung": "CẦN BỔ SUNG HỒ SƠ"}


def repair_plan(steps: list[str], has_docs: bool, request: LoanRequest, has_rate: bool) -> list[str]:
    """Enforce ordering and prerequisites on an LLM plan. Policy is never skipped when documents
    are present: that is a compliance requirement, not a choice the model gets to make."""
    plan = [w for w in WORKERS if w in set(steps)]
    if not has_docs:
        plan = [w for w in plan if w not in ("document", "policy")]
    else:
        plan = ["document", "policy"] + (["calculator"] if "calculator" in plan or request.so_tien else [])
    can_calc = bool(request.so_tien and request.ky_han_thang) and (has_docs or has_rate)
    if not can_calc:
        plan = [w for w in plan if w != "calculator"]
    elif not has_docs and "calculator" not in plan:
        plan.append("calculator")
    return plan


def mask_id(number: Any) -> str:
    s = str(number or "")
    return s[:4] + "*" * max(len(s) - 7, 0) + s[-3:] if len(s) >= 8 else s


class Nodes:
    def __init__(self, llm: ChatLLM, vision: VisionClient, mode: str = "plan_execute", max_steps: int = 8,
                 base_dir: Path | None = None):
        self.llm, self.vision, self.mode, self.max_steps = llm, vision, mode, max_steps
        self.base_dir = base_dir

    def _chat(self, system: str, user: str) -> tuple[str, int]:
        out = self.llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])
        return out.text, out.prompt_tokens + out.completion_tokens

    # ------------------------------------------------------------------ intake + plan
    def intake(self, state: AppState) -> dict:
        docs = state.get("documents", [])
        names = ", ".join(Path(d["path"]).name for d in docs) or "không có"
        text, tok = self._chat(PLANNER_SYSTEM, f"Yêu cầu: {state['request_text']}\nTài liệu đính kèm ({len(docs)}): {names}")
        obj = extract_json(text) or {}
        fallback = parse_request(state["request_text"])
        fields = {}
        used_fallback = False
        for key in ("so_tien", "ky_han_thang", "muc_dich"):
            val = obj.get(key)
            try:
                LoanRequest(**{key: val})
            except Exception:  # invalid type from the model
                val = None
            if val in (None, "", 0):
                val, used_fallback = getattr(fallback, key), used_fallback or getattr(fallback, key) is not None
            fields[key] = val
        request = LoanRequest(**fields)
        rate = obj.get("lai_suat") if isinstance(obj.get("lai_suat"), (int, float)) else parse_rate(state["request_text"])
        raw_steps = obj.get("steps") if isinstance(obj.get("steps"), list) else []
        plan = repair_plan(raw_steps, bool(docs), request, rate is not None)
        return {
            "request": request.model_dump(),
            "rate_override": float(rate) if rate and not docs else None,
            "plan": plan,
            "plan_repaired": plan != raw_steps,
            "intake_fallback": used_fallback or not obj,
            "done": [],
            "extractions": {},
            "trace": [{"node": "intake", "request": request.model_dump(), "llm_plan": raw_steps, "plan": plan}],
            "llm_calls": 1,
            "tokens": tok,
        }

    # ------------------------------------------------------------------ routing
    def _deterministic_next(self, state: AppState) -> str:
        remaining = [w for w in state.get("plan", []) if w not in state.get("done", [])]
        return remaining[0] if remaining else "reviewer"

    def supervisor(self, state: AppState) -> dict:
        done = state.get("done", [])
        if self.mode == "plan_execute" or len(done) >= self.max_steps:
            nxt = self._deterministic_next(state)
            return {"next": nxt, "trace": [{"node": "supervisor", "next": nxt, "by": "plan"}]}

        summary = {
            "request": state.get("request"),
            "documents_uploaded": len(state.get("documents", [])),
            "completed": done,
            "extracted_doc_types": list(state.get("extractions", {})),
            "policy_recommendation": (state.get("policy") or {}).get("recommendation"),
            "user_rate": state.get("rate_override"),
        }
        text, tok = self._chat(SUPERVISOR_SYSTEM, json.dumps(summary, ensure_ascii=False))
        choice = (extract_json(text) or {}).get("next")
        allowed = [w for w in WORKERS if w not in done] + ["reviewer"]
        # Compliance guard: with documents uploaded, OCR must precede policy and the policy check
        # can never be skipped, whatever the LLM supervisor prefers.
        required = ["document", "policy"] if state.get("documents") else []
        guarded = (
            choice not in allowed
            or (choice == "policy" and "document" in required and "document" not in done)
            or (choice == "reviewer" and any(r not in done for r in required))
        )
        if guarded:  # invalid or premature choice -> fall back to the safe plan order
            choice = self._deterministic_next(state)
        return {"next": choice, "llm_calls": 1, "tokens": tok,
                "trace": [{"node": "supervisor", "next": choice, "by": "llm", "guarded": bool(guarded)}]}

    # ------------------------------------------------------------------ workers
    def document(self, state: AppState) -> dict:
        extractions: dict[str, dict] = {}
        notes = []
        for i, doc in enumerate(state.get("documents", [])):
            path = Path(doc["path"])
            if self.base_dir and not path.is_absolute():
                path = self.base_dir / path
            res = self.vision.extract(path, doc.get("doc_type"))
            ex = res["extraction"]
            key = ex["doc_type"] if ex["doc_type"] != "unknown" else f"unknown_{i}"
            extractions[key] = ex
            notes.append({"file": path.name, "doc_type": ex["doc_type"], "missing": ex["missing"], "warnings": ex["warnings"]})
        return {"extractions": extractions, "done": [*state.get("done", []), "document"],
                "trace": [{"node": "document", "docs": notes}]}

    def policy(self, state: AppState) -> dict:
        ex = state.get("extractions", {})
        id_doc = Extraction(**ex["id_doc"]) if "id_doc" in ex else None
        payslip = Extraction(**ex["payslip"]) if "payslip" in ex else None
        ref = date.fromisoformat(state["ref_date"]) if state.get("ref_date") else None
        report = policy_engine.evaluate(LoanRequest(**state["request"]), id_doc, payslip, ref)
        return {"policy": report.model_dump(), "done": [*state.get("done", []), "policy"],
                "trace": [{"node": "policy", "recommendation": report.recommendation, "failed": report.failed,
                           "version": policy_engine.POLICY_VERSION}]}

    def calculator(self, state: AppState) -> dict:
        req, pol = state["request"], state.get("policy") or {}
        rate = state.get("rate_override")
        if rate is None and pol.get("recommendation") == "du_dieu_kien":
            rate = pol.get("tier_rate")
        done = [*state.get("done", []), "calculator"]
        if not (rate and req.get("so_tien") and req.get("ky_han_thang")):
            return {"done": done, "trace": [{"node": "calculator", "skipped": "no eligible rate or missing amount/term"}]}
        sch = schedule(req["so_tien"], req["ky_han_thang"], rate)
        return {"schedule": sch.model_dump(), "done": done,
                "trace": [{"node": "calculator", "rate": rate, "first": sch.tra_thang_dau, "total_interest": sch.tong_tien_lai}]}

    # ------------------------------------------------------------------ reviewer + human
    def _facts(self, state: AppState) -> dict:
        ex = state.get("extractions", {})
        idf, ps = ex.get("id_doc", {}).get("fields", {}), ex.get("payslip", {}).get("fields", {})
        pol, sch = state.get("policy"), state.get("schedule")
        facts: dict[str, Any] = {"yeu_cau": state.get("request")}
        if idf or ps:  # personal data is masked before it is sent to the LLM
            facts["khach_hang"] = {"ho_ten": idf.get("ho_ten"), "so_giay_to": mask_id(idf.get("so_giay_to")),
                                   "thu_nhap_thuc_linh": ps.get("thuc_linh"), "ky_luong": ps.get("ky_luong")}
        if pol:
            facts["khuyen_nghi_he_thong"] = RECO_TEXT[pol["recommendation"]]
            facts["quy_tac"] = [{"ten": r["rule"], "dat": r["passed"], "chi_tiet": r["detail"]} for r in pol["rules"]]
            if pol.get("max_amount"):
                facts["han_muc_toi_da"] = pol["max_amount"]
        if sch:
            facts["lich_tra_no"] = {k: sch[k] for k in ("lai_suat_nam", "ky_han_thang", "tra_thang_dau", "tra_thang_cuoi", "tong_tien_lai")}
        return facts

    @staticmethod
    def template_summary(facts: dict) -> str:
        parts = []
        req = facts.get("yeu_cau") or {}
        if req.get("so_tien"):
            parts.append(f"Đề nghị vay {fmt_vnd(req['so_tien'])}" + (f", kỳ hạn {req['ky_han_thang']} tháng." if req.get("ky_han_thang") else "."))
        if "khuyen_nghi_he_thong" in facts:
            parts.append(f"Khuyến nghị của hệ thống: {facts['khuyen_nghi_he_thong']}.")
            failed = [r["chi_tiet"] for r in facts["quy_tac"] if not r["dat"]]
            if failed:
                parts.append("Không đạt: " + "; ".join(failed) + ".")
        if "lich_tra_no" in facts:
            s = facts["lich_tra_no"]
            parts.append(f"Lãi suất {s['lai_suat_nam']}%/năm, kỳ trả đầu {fmt_vnd(s['tra_thang_dau'])}, "
                         f"tổng tiền lãi {fmt_vnd(s['tong_tien_lai'])}.")
        return " ".join(parts) or "Không có đủ thông tin để tóm tắt."

    def reviewer(self, state: AppState) -> dict:
        facts = self._facts(state)
        text, tok = self._chat(REVIEWER_SYSTEM, "FACTS:\n" + json.dumps(facts, ensure_ascii=False, indent=1))
        bad = ungrounded_numbers(text, facts)
        grounded = bool(text.strip()) and not bad
        summary = text.strip() if grounded else self.template_summary(facts)
        status = "pending_review" if state.get("policy") else "completed"
        return {"summary": summary, "summary_grounded": grounded, "status": status, "llm_calls": 1, "tokens": tok,
                "trace": [{"node": "reviewer", "grounded": grounded, "ungrounded_numbers": sorted(bad)}]}

    def human_review(self, state: AppState) -> dict:
        if state.get("status") != "pending_review":
            return {}
        decision = interrupt({"summary": state["summary"], "recommendation": state["policy"]["recommendation"]})
        status = "approved" if decision.get("approve") else "rejected"
        return {"decision": decision, "status": status,
                "trace": [{"node": "human_review", "status": status, "officer": decision.get("officer")}]}
