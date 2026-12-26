import json

import pytest
from fastapi.testclient import TestClient

from conftest import docs_for
from loanagents import api
from loanagents.agents import build_graph, is_waiting_for_human, start_application, submit_decision
from loanagents.agents.nodes import repair_plan
from loanagents.agents.single_agent import run_single_agent
from loanagents.llm import ScriptedLLM, extract_json
from loanagents.schemas import LoanRequest
from loanagents.tools.vision_client import LocalVisionClient

REQUEST = "Tôi muốn vay 100 triệu trong 3 năm để sửa nhà."
PLAN_JSON = json.dumps({"so_tien": 100000000, "ky_han_thang": 36, "muc_dich": "sửa nhà", "lai_suat": None,
                        "steps": ["document", "policy", "calculator"]})


def router(plan_reply=PLAN_JSON, supervisor_reply='{"next": "reviewer"}', summary="Hồ sơ đủ điều kiện."):
    def reply(messages):
        system = messages[0]["content"]
        if system.startswith("You are the intake"):
            return plan_reply
        if system.startswith("You are the supervisor"):
            return supervisor_reply
        return summary
    return reply


@pytest.fixture()
def vision():
    return LocalVisionClient("simulated:clean")


def test_extract_json_handles_fences_and_prose():
    assert extract_json('Sure!\n```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert extract_json('noise {"next": "policy"} trailing') == {"next": "policy"}
    assert extract_json("no json here") is None


def test_repair_plan_enforces_compliance_order():
    req = LoanRequest(so_tien=100_000_000, ky_han_thang=36)
    assert repair_plan(["calculator", "document"], True, req, False) == ["document", "policy", "calculator"]
    assert repair_plan(["policy"], False, req, True) == ["calculator"]
    assert repair_plan([], False, LoanRequest(), False) == []


def test_plan_execute_end_to_end_with_human_approval(doc_dir, vision, ref_date):
    graph = build_graph(ScriptedLLM(router()), vision, mode="plan_execute")
    tid, st = start_application(graph, REQUEST, docs_for(doc_dir), ref_date.isoformat())
    assert st["plan"] == ["document", "policy", "calculator"] and not st["plan_repaired"]
    assert st["policy"]["recommendation"] == "du_dieu_kien"
    assert st["schedule"]["so_tien"] == 100_000_000
    assert st["status"] == "pending_review" and is_waiting_for_human(graph, tid)
    assert st["llm_calls"] == 2  # plan + summary only
    final = submit_decision(graph, tid, approve=True, officer="officer_01", note="ok")
    assert final["status"] == "approved" and final["decision"]["officer"] == "officer_01"


def test_invalid_llm_output_falls_back_to_rules(doc_dir, vision, ref_date):
    graph = build_graph(ScriptedLLM(router(plan_reply="I cannot do JSON, sorry")), vision)
    _, st = start_application(graph, REQUEST, docs_for(doc_dir), ref_date.isoformat())
    assert st["intake_fallback"] and st["plan_repaired"]
    assert st["request"]["so_tien"] == 100_000_000 and st["request"]["ky_han_thang"] == 36
    assert st["plan"] == ["document", "policy", "calculator"]


@pytest.mark.parametrize("choice", ['{"next": "policy"}', '{"next": "reviewer"}', "garbage"])
def test_supervisor_cannot_skip_compliance_steps(doc_dir, vision, ref_date, choice):
    # Whether the LLM supervisor jumps to policy before OCR, skips straight to the reviewer, or
    # returns garbage, the document check and the policy check still run.
    graph = build_graph(ScriptedLLM(router(supervisor_reply=choice)), vision, mode="supervisor")
    _, st = start_application(graph, REQUEST, docs_for(doc_dir), ref_date.isoformat())
    sup = [t for t in st["trace"] if t["node"] == "supervisor"]
    assert sup[0]["guarded"] and sup[0]["next"] == "document"
    assert st["policy"]["recommendation"] == "du_dieu_kien"


def test_ungrounded_summary_is_replaced(doc_dir, vision, ref_date):
    graph = build_graph(ScriptedLLM(router(summary="Khách hàng có thu nhập 999.999.999 VND.")), vision)
    _, st = start_application(graph, REQUEST, docs_for(doc_dir), ref_date.isoformat())
    assert st["summary_grounded"] is False
    assert "999.999.999" not in st["summary"] and "ĐỦ ĐIỀU KIỆN" in st["summary"]


def test_calculator_only_request_needs_no_documents_or_human(vision):
    plan = json.dumps({"so_tien": 200000000, "ky_han_thang": 24, "lai_suat": 14, "steps": ["calculator"]})
    graph = build_graph(ScriptedLLM(router(plan_reply=plan, summary="Kỳ trả đầu 10.666.667 VND.")), vision)
    tid, st = start_application(graph, "Vay 200 triệu 2 năm lãi 14% thì trả bao nhiêu?", [])
    assert st["plan"] == ["calculator"] and st["status"] == "completed" and "policy" not in st
    assert st["schedule"]["tra_thang_dau"] == 10_666_667 and st["summary_grounded"]
    assert not is_waiting_for_human(graph, tid)


def test_single_agent_baseline(doc_dir, vision, ref_date):
    steps = [
        '{"tool": "read_document", "args": {"index": 0}}',
        '{"tool": "read_document", "args": {"index": 1}}',
        '{"tool": "check_policy", "args": {"so_tien": 100000000, "ky_han_thang": 36}}',
        '{"tool": "nonsense", "args": {}}',
        '{"tool": "finish", "args": {"recommendation": "du_dieu_kien", "summary": "Đủ điều kiện."}}',
    ]
    out = run_single_agent(ScriptedLLM(steps), vision, REQUEST, docs_for(doc_dir), ref_date.isoformat())
    assert out["finished"] and out["recommendation"] == "du_dieu_kien"
    assert out["policy"]["recommendation"] == "du_dieu_kien" and out["invalid_actions"] == 1
    assert out["llm_calls"] == 5


class FakeVision:
    """Returns fixed, valid extractions (the API saves uploads under new names)."""

    def __init__(self, applicant):
        person, slip = applicant
        self.by_name = {
            "doc_0.jpg": {"doc_type": "id_doc", "missing": [], "warnings": [], "fields": {
                **person.__dict__, "ngay_sinh": person.ngay_sinh.isoformat(),
                "co_gia_tri_den": person.co_gia_tri_den.isoformat()}},
            "doc_1.jpg": {"doc_type": "payslip", "missing": [], "warnings": [],
                          "fields": {**slip.__dict__, "thuc_linh": slip.thuc_linh}},
        }

    def extract(self, path, doc_type=None):
        return {"extraction": json.loads(json.dumps(self.by_name[path.name], default=str))}


def test_api_application_flow(doc_dir, applicant, monkeypatch):
    from datetime import date

    import loanagents.tools.policy as pol

    monkeypatch.setattr(pol, "date", type("D", (date,), {"today": staticmethod(lambda: date(2026, 12, 15))}))
    graph = build_graph(ScriptedLLM(router()), FakeVision(applicant))
    api.app.dependency_overrides[api.get_graph] = lambda: graph
    try:
        client = TestClient(api.app)
        files = [("files", (n, (doc_dir / n).read_bytes(), "image/jpeg")) for n in ("id_doc.jpg", "payslip.jpg")]
        r = client.post("/applications", data={"request_text": REQUEST}, files=files).json()
        assert r["status"] == "pending_review" and r["policy"]["recommendation"] == "du_dieu_kien"
        app_id = r["application_id"]
        assert client.get(f"/applications/{app_id}").json()["status"] == "pending_review"
        d = client.post(f"/applications/{app_id}/decision", json={"approve": False, "officer": "officer_02"}).json()
        assert d["status"] == "rejected"
        again = client.post(f"/applications/{app_id}/decision", json={"approve": True, "officer": "officer_02"})
        assert again.status_code == 409
        bad = client.post("/applications", data={"request_text": REQUEST}, files=[("files", ("x.pdf", b"%PDF", "application/pdf"))])
        assert bad.status_code == 400
    finally:
        api.app.dependency_overrides.clear()
