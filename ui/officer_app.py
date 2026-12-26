"""Loan-officer console: submit an application, inspect agent results, approve or reject.

    LOAN_API_URL=http://localhost:8080 python ui/officer_app.py
"""

from __future__ import annotations

import os

import gradio as gr
import requests

API = os.getenv("LOAN_API_URL", "http://localhost:8080")
SAMPLES = os.path.join(os.path.dirname(__file__), "..", "data", "samples")


def rules_table(policy: dict | None) -> list[list[str]]:
    if not policy:
        return []
    return [["✅" if r["passed"] else "❌", r["rule"], r["detail"]] for r in policy["rules"]]


def fields_md(docs: dict) -> str:
    out = []
    for dtype, d in (docs or {}).items():
        out.append(f"**{dtype}**")
        out += [f"- {k}: `{v}`" for k, v in d["fields"].items()]
        if d["missing"]:
            out.append(f"- ⚠️ thiếu: {', '.join(d['missing'])}")
        out += [f"- ⚠️ {w}" for w in d["warnings"]]
    return "\n".join(out) or "_Không có giấy tờ_"


def submit(request_text, files):
    upload = [("files", (os.path.basename(f), open(f, "rb"), "image/jpeg")) for f in (files or [])]
    try:
        r = requests.post(f"{API}/applications", data={"request_text": request_text}, files=upload, timeout=300)
        r.raise_for_status()
    except requests.RequestException as exc:
        return "", f"Lỗi API: {exc}", "", [], "", ""
    d = r.json()
    sched = d.get("schedule") or {}
    sched_md = (f"Lãi suất {sched['lai_suat_nam']}%/năm · kỳ đầu {sched['tra_thang_dau']:,} · tổng lãi {sched['tong_tien_lai']:,}"
                if sched else "_Không lập lịch trả nợ_")
    reco = (d.get("policy") or {}).get("recommendation", "—")
    header = f"**Trạng thái:** {d['status']} · **Khuyến nghị:** {reco} · **Kế hoạch:** {' → '.join(d.get('plan') or [])} · LLM calls: {d['llm_calls']}"
    return d["application_id"], header, fields_md(d["documents"]), rules_table(d.get("policy")), sched_md, d.get("summary") or ""


def decide(app_id, approve, officer, note):
    if not app_id:
        return "Chưa có hồ sơ."
    r = requests.post(f"{API}/applications/{app_id}/decision",
                      json={"approve": approve, "officer": officer or "officer", "note": note or ""}, timeout=60)
    return f"{r.status_code}: {r.json().get('status', r.json())}"


with gr.Blocks(title="Loan officer console (demo)") as demo:
    gr.Markdown("## Thẩm định hồ sơ vay – Ngân hàng Demo\nDữ liệu và giấy tờ đều là **mẫu giả lập**.")
    app_id = gr.State("")
    with gr.Row():
        with gr.Column():
            req = gr.Textbox(label="Yêu cầu của khách hàng", value="Tôi muốn vay 100 triệu trong 3 năm để sửa nhà.")
            files = gr.File(label="Giấy tờ (ảnh)", file_count="multiple", type="filepath")
            if os.path.isdir(SAMPLES):
                gr.Examples([[sorted(os.path.join(SAMPLES, f) for f in os.listdir(SAMPLES) if f.endswith(".jpg"))]],
                            inputs=[files], label="Bộ giấy tờ mẫu")
            go = gr.Button("Gửi hồ sơ", variant="primary")
        with gr.Column():
            header = gr.Markdown()
            summary = gr.Textbox(label="Tóm tắt cho cán bộ", lines=5)
            sched = gr.Markdown()
    with gr.Row():
        fields = gr.Markdown()
        rules = gr.Dataframe(headers=["", "Quy tắc", "Chi tiết"], wrap=True)
    with gr.Row():
        officer = gr.Textbox(label="Mã cán bộ", value="officer_01")
        note = gr.Textbox(label="Ghi chú (bắt buộc khi duyệt ngược khuyến nghị)")
        approve_btn = gr.Button("Duyệt", variant="primary")
        reject_btn = gr.Button("Từ chối", variant="stop")
    result = gr.Markdown()

    go.click(submit, [req, files], [app_id, header, fields, rules, sched, summary])
    approve_btn.click(lambda a, o, n: decide(a, True, o, n), [app_id, officer, note], result)
    reject_btn.click(lambda a, o, n: decide(a, False, o, n), [app_id, officer, note], result)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))
