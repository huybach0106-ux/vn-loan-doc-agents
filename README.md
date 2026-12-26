# vn-loan-doc-agents

**Multi-agent consumer-loan intake for a Vietnamese bank, with a human officer making the final call.**
A customer writes a request in free Vietnamese ("vay 120 triệu trong 3 năm") and uploads photos of an ID document and a payslip.
A LangGraph system reads the documents with an OCR microservice, checks them against a written credit policy, builds a repayment
schedule, drafts a grounded summary, then **pauses** until a loan officer approves or rejects.

> All banks, people, companies and documents here are synthetic. "Ngân hàng Demo" is fictional, the policy is invented, and every
> generated document carries a `MẪU – DỮ LIỆU GIẢ LẬP` watermark and has no state emblem or real layout.

![sample](data/samples/id_doc.jpg)

## Why it is built this way

| Decision | Reason |
|---|---|
| **The LLM never decides credit.** Eligibility comes from a deterministic, versioned policy engine (`tools/policy.py`); the final decision is a human's (`interrupt()`). | Credit decisions must be explainable and auditable. The LLM plans, routes and writes. |
| **Two orchestration modes**: plan-and-execute (1 planning call, deterministic execution) and LLM supervisor (routing call after each worker). | Lets me measure cost vs flexibility instead of asserting it. Both share the same worker nodes. |
| **Compliance guard around the planner/supervisor.** If documents are uploaded, OCR runs before policy and policy can never be skipped, whatever the LLM returns. | An LLM routing error should cost tokens, not compliance. Tested with adversarial supervisor replies. |
| **Vision is a separate microservice** (`vision_service/`, FastAPI). The orchestrator talks to it over HTTP. | OCR is CPU-heavy and has different dependencies (Tesseract, OpenCV); it scales separately. |
| **Grounding check on the summary.** Every number in the reviewer's text must appear in the computed facts, otherwise a template summary is used. | Stops hallucinated amounts reaching the officer. |
| **PII minimisation.** The LLM sees a masked ID number; uploads are deleted after processing. | Least privilege for the model and the disk. |
| **Overrides need a reason.** Approving against the policy recommendation requires an officer note (API returns 422 otherwise); every decision is stored with the policy version. | Audit trail. |

## Architecture

```mermaid
flowchart LR
    U[Customer request + photos] --> API[FastAPI orchestrator]
    API --> I[intake: parse amount/term, plan]
    I -->|plan_execute or supervisor| D[document worker]
    D -- HTTP --> V[(vision service<br/>OpenCV + Tesseract vie)]
    D --> P[policy engine<br/>10 rules, demo-2026.12]
    P --> C[calculator<br/>declining balance]
    C --> R[reviewer: grounded summary]
    R --> H{{human_review<br/>interrupt}}
    H -->|approve / reject + note| O[Officer console - Gradio]
```

| Component | Where | Notes |
|---|---|---|
| Request parser | `src/loanagents/request_parser.py` | "1,2 tỷ", "120tr", "3 năm", "18 tháng" → numbers |
| Graph | `src/loanagents/agents/graph.py`, `nodes.py` | `StateGraph`, conditional edges, `InMemorySaver`, `interrupt()` / `Command(resume=…)` |
| Baseline | `src/loanagents/agents/single_agent.py` | One ReAct agent with the same tools, for the ablation |
| Policy | `src/loanagents/tools/policy.py` | age 20–60, ID validity, nationality, name match ≥0.9, payslip ≤3 months old, income ≥7M, term 6–60, limit min(12×income, 500M), DTI ≤50% |
| Vision | `vision_service/preprocess.py`, `ocr.py`, `extract.py` | watermark removal (HSV), upscale, denoise, deskew, CLAHE → Tesseract `vie` → field extraction with diacritic-insensitive labels and cross-field checks |
| Synthetic data | `data_gen/` | 100 cases across 10 scenarios (eligible, low income, age, expired ID, name mismatch, amount too high, DTI, old payslip, missing payslip, calc only), 4 degradation levels |

## Results

### Document extraction (real Tesseract 5, `vie+eng`, 182 synthetic documents, CPU)

Per field, full preprocessing pipeline (`exact` = string match after normalisation; `loose` = ≥0.9 name similarity):

| doc | field | exact | loose |
|---|---|---|---|
| ID | so_giay_to | 1.000 | 1.000 |
| ID | ho_ten | 0.947 | 0.989 |
| ID | ngay_sinh | 1.000 | 1.000 |
| ID | gioi_tinh / quoc_tich | 1.000 | 1.000 |
| ID | co_gia_tri_den | 0.979 | 0.979 |
| payslip | cong_ty | 0.966 | 1.000 |
| payslip | ho_ten | 0.966 | 0.989 |
| payslip | ky_luong / luong_co_ban / phu_cap / khau_tru | 1.000 | 1.000 |
| payslip | thuc_linh | 0.989 | 0.989 |

Document-type classification: 1.000. Throughput ≈ 0.93 s/doc on 2 CPU cores.

**Preprocessing ablation** – share of documents with *all* fields correct, by degradation level:

| pipeline | clean | low | medium | high |
|---|---|---|---|---|
| full (marks, upscale, denoise, deskew, CLAHE) | **1.000** | **1.000** | **1.000** | **0.911** |
| no preprocessing | 1.000 | 0.978 | 0.733 | 0.244 |
| without watermark removal | 0.935 | 0.761 | 0.178 | 0.133 |
| without deskew | 1.000 | 1.000 | 0.733 | 0.533 |

Takeaways: preprocessing matters most on heavily degraded photos (0.24 → 0.91). Watermark removal is the critical step:
without it, contrast enhancement (CLAHE) amplifies the red stamp into the text and the pipeline does *worse* than no preprocessing.
Deskew is worth +0.27 on medium and +0.38 on high (rotated photos). Raw JSON in `results/`.

Reproduce: `make data && make eval-extraction && make eval-ablation`.

### System ablation (fill in with your own runs)

`python -m evaluation.eval_system --archs plan_execute,supervisor,single` against an OpenAI-compatible model:

| arch | model | recommendation acc | rule F1 | request parse acc | first payment correct | LLM calls / case | tokens / case | latency (s) | grounded summaries |
|---|---|---|---|---|---|---|---|---|---|
| plan_execute | | | | | | | | | |
| supervisor | | | | | | | | | |
| single ReAct | | | | | | | | | |

## Run it

```bash
pip install -e ".[dev,vision,serve]"      # + apt install tesseract-ocr tesseract-ocr-vie
cp .env.example .env                      # any OpenAI-compatible endpoint (vLLM, Groq, ...)
make test                                 # 43 tests, no LLM or GPU needed
make data                                 # 100 synthetic cases -> data/generated
make vision & make api & make ui          # or: docker compose up --build
```

API:

```bash
curl -F request_text="Tôi muốn vay 100 triệu trong 3 năm" \
     -F files=@data/samples/id_doc.jpg -F files=@data/samples/payslip.jpg localhost:8080/applications
curl -X POST localhost:8080/applications/<id>/decision \
     -H 'content-type: application/json' -d '{"approve": true, "officer": "officer_01"}'
```

`POST /applications` (≤5 images, jpg/png/webp, ≤8 MB each) · `GET /applications/{id}` · `POST /applications/{id}/decision`
(409 if not awaiting review, 422 if overriding the recommendation without a ≥10-character note).
Vision service: `POST /extract`, optional `POST /vqa` against a VLM (e.g. Qwen2.5-VL) for free-form questions.

## Limitations

- Documents are synthetic and rendered; real phone photos (perspective, glare, real layouts) are harder. The extraction layer is
  label-based, so a new layout needs new patterns or a VLM/layout model (LayoutLMv3, Donut) behind the same `/extract` contract.
- Sessions live in an in-memory checkpointer; production would use a persistent one (Postgres/Redis) and real auth.
- The policy is illustrative, not any bank's actual credit policy.

## License

MIT
