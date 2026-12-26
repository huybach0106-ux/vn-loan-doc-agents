"""Architecture ablation: plan-and-execute vs LLM supervisor vs single ReAct agent.

Each architecture processes the same cases with the same LLM, OCR and policy engine. Metrics:
  reco_acc        – recommendation equals the oracle's (policy on ground-truth fields)
  rule_f1         – failed-rule set vs oracle (micro F1)
  request_acc     – amount and term parsed exactly
  payment_ok      – first instalment matches the oracle (eligible + calculator-only cases)
  completed       – reached a final answer (review / finish) within the step limit
  llm_calls, tokens, latency
  grounded        – share of officer summaries whose numbers all appear in the facts

    python -m evaluation.eval_system --archs plan_execute,supervisor,single --model qwen2.5-7b-instruct
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from loanagents.agents import build_graph, start_application
from loanagents.agents.single_agent import run_single_agent
from loanagents.tools.vision_client import LocalVisionClient

from .common import GENERATED, RESULTS, add_llm_args, make_llm, read_jsonl, slug, table, write_json


def rule_counts(pred: list[str], gold: list[str]) -> tuple[int, int, int]:
    p, g = set(pred), set(gold)
    return len(p & g), len(p - g), len(g - p)


def run_case(arch: str, case: dict, llm, vision, base: Path) -> dict:
    t0 = time.perf_counter()
    if arch == "single":
        out = run_single_agent(llm, vision, case["request_text"], case["documents"], case["ref_date"], base)
        pol = out["policy"] or {}
        return {"reco": out["recommendation"], "failed": [r["rule"] for r in pol.get("rules", []) if not r["passed"]],
                "request": out["request"] or {}, "first": (out["schedule"] or {}).get("tra_thang_dau"),
                "completed": out["finished"], "llm_calls": out["llm_calls"], "tokens": out["tokens"],
                "grounded": None, "latency": time.perf_counter() - t0}
    graph = build_graph(llm, vision, mode=arch, base_dir=base)
    _, st = start_application(graph, case["request_text"], case["documents"], case["ref_date"])
    pol = st.get("policy") or {}
    return {"reco": pol.get("recommendation"), "failed": [r["rule"] for r in pol.get("rules", []) if not r["passed"]],
            "request": st.get("request") or {}, "first": (st.get("schedule") or {}).get("tra_thang_dau"),
            "completed": st.get("status") in ("pending_review", "completed"), "llm_calls": st.get("llm_calls", 0),
            "tokens": st.get("tokens", 0), "grounded": st.get("summary_grounded"),
            "plan_repaired": st.get("plan_repaired"), "latency": time.perf_counter() - t0}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(GENERATED / "cases.jsonl"))
    ap.add_argument("--archs", default="plan_execute,supervisor,single")
    ap.add_argument("--ocr", default="tesseract")
    ap.add_argument("--limit", type=int, default=None)
    add_llm_args(ap)
    a = ap.parse_args()

    cases = read_jsonl(a.cases)[: a.limit]
    base = Path(a.cases).parent
    llm, vision = make_llm(a), LocalVisionClient(a.ocr)
    summary_rows, records = [], []
    for arch in a.archs.split(","):
        tp = fp = fn = 0
        res_all = []
        for c in cases:
            r = run_case(arch, c, llm, vision, base)
            exp = c["expected"]
            t, f_, n_ = rule_counts(r["failed"], exp["failed_rules"])
            tp, fp, fn = tp + t, fp + f_, fn + n_
            r.update(case_id=c["case_id"], scenario=c["scenario"], arch=arch,
                     reco_ok=r["reco"] == exp["recommendation"],
                     request_ok=r["request"].get("so_tien") == c["request_gt"]["so_tien"]
                     and r["request"].get("ky_han_thang") == c["request_gt"]["ky_han_thang"],
                     payment_ok=None if exp["first_payment"] is None else r["first"] == exp["first_payment"])
            res_all.append(r)
            print(f"[{arch}] {c['case_id']} {c['scenario']:<16} reco_ok={r['reco_ok']} calls={r['llm_calls']}")
        n = len(res_all)
        pay = [x["payment_ok"] for x in res_all if x["payment_ok"] is not None]
        grounded = [x["grounded"] for x in res_all if x["grounded"] is not None]
        prec, rec = (tp / (tp + fp) if tp + fp else 1.0), (tp / (tp + fn) if tp + fn else 1.0)
        summary_rows.append({
            "arch": arch, "n": n,
            "reco_acc": sum(x["reco_ok"] for x in res_all) / n,
            "rule_f1": 2 * prec * rec / max(prec + rec, 1e-9),
            "request_acc": sum(x["request_ok"] for x in res_all) / n,
            "payment_ok": sum(pay) / len(pay) if pay else float("nan"),
            "completed": sum(x["completed"] for x in res_all) / n,
            "llm_calls": sum(x["llm_calls"] for x in res_all) / n,
            "tokens": sum(x["tokens"] for x in res_all) / n,
            "latency_s": sum(x["latency"] for x in res_all) / n,
            "grounded": sum(grounded) / len(grounded) if grounded else float("nan"),
        })
        records += res_all
    cols = ["arch", "n", "reco_acc", "rule_f1", "request_acc", "payment_ok", "completed", "llm_calls", "tokens", "latency_s", "grounded"]
    print(table(summary_rows, cols))
    write_json(RESULTS / f"system_{slug(a.name or a.model)}.json", {"summary": summary_rows, "records": records})


if __name__ == "__main__":
    main()
