"""Field-level extraction accuracy by document type and degradation level, with preprocessing ablation.

    python -m evaluation.eval_extraction --backend tesseract
    python -m evaluation.eval_extraction --backend tesseract --steps none      # ablation: no preprocessing
    python -m evaluation.eval_extraction --backend tesseract --steps upscale,denoise,deskew,clahe   # no watermark removal
    python -m evaluation.eval_extraction --backend simulated:high              # extractor stress test, no OCR

Two scores per field: exact, and diacritic-insensitive (what name matching in the policy uses).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from loanagents.textnorm import normalize_name
from vision_service.ocr import make_backend
from vision_service.pipeline import process_image
from vision_service.preprocess import ALL_STEPS

from .common import GENERATED, RESULTS, read_jsonl, slug, table, write_json

FIELDS = {
    "id_doc": ["so_giay_to", "ho_ten", "ngay_sinh", "gioi_tinh", "quoc_tich", "co_gia_tri_den"],
    "payslip": ["cong_ty", "ho_ten", "ky_luong", "luong_co_ban", "phu_cap", "khau_tru", "thuc_linh"],
}


def same(pred, gold, loose: bool) -> bool:
    if pred is None:
        return False
    if isinstance(gold, (int, float)):
        return pred == gold
    p, g = str(pred).strip(), str(gold).strip()
    return normalize_name(p) == normalize_name(g) if loose else p.upper() == g.upper()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(GENERATED / "cases.jsonl"))
    ap.add_argument("--backend", default="tesseract")
    ap.add_argument("--steps", default="all", help="'all', 'none' or a comma list of " + ",".join(ALL_STEPS))
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    steps = ALL_STEPS if a.steps == "all" else () if a.steps == "none" else tuple(a.steps.split(","))
    backend = make_backend(a.backend)
    base = Path(a.cases).parent
    docs = [d for c in read_jsonl(a.cases) for d in c["documents"]][: a.limit]

    stats: dict[tuple, list[float]] = defaultdict(list)
    classified, latencies, doc_ok = 0, [], defaultdict(list)
    for d in docs:
        path = base / d["path"]
        gt = json.loads(path.with_suffix(".gt.json").read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        ex, _, _ = process_image(path.read_bytes(), backend, source=path, steps=steps)
        latencies.append(time.perf_counter() - t0)
        classified += ex.doc_type == d["doc_type"]
        all_ok = True
        for f in FIELDS[d["doc_type"]]:
            exact = same(ex.fields.get(f), gt["fields"][f], loose=False)
            loose = same(ex.fields.get(f), gt["fields"][f], loose=True)
            stats[(d["doc_type"], f, "exact")].append(exact)
            stats[(d["doc_type"], f, "loose")].append(loose)
            stats[(d["doc_type"], "ALL", d["level"])].append(loose)
            all_ok &= loose
        doc_ok[d["level"]].append(all_ok)

    rows = []
    for dtype, fields in FIELDS.items():
        for f in fields:
            ex_v, lo_v = stats[(dtype, f, "exact")], stats[(dtype, f, "loose")]
            if ex_v:
                rows.append({"doc": dtype, "field": f, "n": len(ex_v), "exact": sum(ex_v) / len(ex_v), "loose": sum(lo_v) / len(lo_v)})
    by_level = [{"level": lv, "n_docs": len(v), "all_fields_correct": sum(v) / len(v)} for lv, v in doc_ok.items()]
    print(table(rows, ["doc", "field", "n", "exact", "loose"]))
    print()
    print(table(by_level, ["level", "n_docs", "all_fields_correct"]))
    summary = {
        "backend": a.backend, "steps": list(steps), "n_docs": len(docs),
        "classification_acc": classified / len(docs), "sec_per_doc": sum(latencies) / len(latencies),
        "fields": rows, "by_level": by_level,
    }
    print(f"\nclassification acc: {summary['classification_acc']:.3f} | {summary['sec_per_doc']:.2f} s/doc")
    write_json(RESULTS / f"extraction_{slug(a.backend)}_{slug(a.steps)}.json", summary)


if __name__ == "__main__":
    main()
