"""Generate evaluation cases: a loan request + specimen document images + expected outcome.

Expected outcomes are computed by running the policy engine on the *ground-truth* fields, so the
system evaluation measures the pipeline (OCR, extraction, request parsing, orchestration) against
an oracle that read the documents perfectly.

    python -m data_gen.build --out data/generated --n 120
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from loanagents.config import REPO_ROOT
from loanagents.schemas import Extraction, LoanRequest
from loanagents.tools.calculator import schedule
from loanagents.tools.policy import evaluate

from .documents import (
    EMPLOYERS,
    PayslipData,
    Person,
    augment,
    random_name,
    render_id,
    render_payslip,
    save_document,
)

REF_DATE = date(2026, 12, 15)
LEVELS = ["clean", "low", "medium", "high"]
PURPOSES = ["sửa nhà", "mua xe máy", "đóng học phí cho con", "tổ chức đám cưới", "mua đồ gia dụng", "khám chữa bệnh"]
SCENARIOS = {
    "eligible": 30, "low_income": 10, "age_out": 8, "expired_id": 8, "name_mismatch": 8,
    "amount_too_high": 10, "dti_fail": 8, "old_payslip": 6, "missing_payslip": 6, "calc_only": 6,
}
REQUEST_TEMPLATES = [
    "Tôi muốn vay {amount} trong {term} để {purpose}.",
    "Em cần vay {amount}, kỳ hạn {term}, mục đích {purpose}. Hồ sơ em gửi kèm.",
    "Cho tôi đăng ký vay tiêu dùng {amount} trả trong {term} để {purpose}",
    "Mình xin vay {amount} trong vòng {term} để {purpose}, nhờ ngân hàng thẩm định giúp.",
]
CALC_TEMPLATES = [
    "Tính giúp tôi lịch trả nợ khoản vay {amount} trong {term}, lãi suất {rate}%/năm.",
    "Nếu vay {amount} kỳ hạn {term} với lãi {rate}% thì mỗi tháng trả bao nhiêu?",
]


def amount_text(n: int, rng: random.Random) -> str:
    if n % 1_000_000_000 == 0:
        return f"{n // 1_000_000_000} tỷ"
    if n >= 1_000_000_000 and n % 100_000_000 == 0:
        return f"{n / 1e9:g} tỷ".replace(".", ",")
    return rng.choice([f"{n // 1_000_000} triệu", f"{n // 1_000_000}tr", f"{n:,}".replace(",", ".") + " đồng"])


def term_text(m: int, rng: random.Random) -> str:
    return f"{m // 12} năm" if m % 12 == 0 and rng.random() < 0.5 else f"{m} tháng"


def make_person(rng: random.Random, age: int | None = None) -> Person:
    """A specimen identity whose age on REF_DATE is exactly `age`."""
    age = age if age is not None else rng.randint(24, 55)
    m, d = rng.randint(1, 12), rng.randint(1, 28)
    year = REF_DATE.year - age - (1 if (m, d) > (REF_DATE.month, REF_DATE.day) else 0)
    return Person(
        so_giay_to="0" + "".join(str(rng.randint(0, 9)) for _ in range(11)),
        ho_ten=random_name(rng),
        ngay_sinh=date(year, m, d),
        gioi_tinh=rng.choice(["Nam", "Nữ"]),
        quoc_tich="Việt Nam",
        co_gia_tri_den=REF_DATE + timedelta(days=rng.randint(200, 3_650)),
    )


def make_payslip(rng: random.Random, name: str, net_range=(9_000_000, 40_000_000), period="2026-11") -> PayslipData:
    net_target = rng.randrange(*net_range, 100_000)
    allowance = rng.choice([0, 500_000, 1_000_000, 2_000_000])
    deduction = round(net_target * 0.105 / 1000) * 1000
    base = net_target - allowance + deduction
    return PayslipData(rng.choice(EMPLOYERS), name, period, base, allowance, deduction)


def oracle(req: LoanRequest, person: Person | None, slip: PayslipData | None) -> dict:
    id_ex = None
    if person:
        f = {**person.__dict__, "ngay_sinh": person.ngay_sinh.isoformat(), "co_gia_tri_den": person.co_gia_tri_den.isoformat()}
        id_ex = Extraction(doc_type="id_doc", fields=f)
    ps_ex = Extraction(doc_type="payslip", fields={**slip.__dict__, "thuc_linh": slip.thuc_linh}) if slip else None
    rep = evaluate(req, id_ex, ps_ex, REF_DATE)
    out = {"recommendation": rep.recommendation, "failed_rules": rep.failed,
           "tier_rate": rep.tier_rate, "max_amount": rep.max_amount, "first_payment": None}
    if rep.recommendation == "du_dieu_kien":  # the system only builds a schedule for eligible cases
        out["first_payment"] = schedule(req.so_tien, req.ky_han_thang, rep.tier_rate).tra_thang_dau
    return out


def build_case(scenario: str, rng: random.Random, max_tries: int = 200) -> dict:
    for _ in range(max_tries):
        person, slip = make_person(rng), None
        slip = make_payslip(rng, person.ho_ten)
        net = slip.thuc_linh
        term = rng.choice([12, 18, 24, 36, 48, 60])
        amount = rng.randrange(20, max(21, min(12 * net, 500_000_000) // 1_000_000 // 2)) * 1_000_000

        if scenario == "low_income":
            slip = make_payslip(rng, person.ho_ten, (4_500_000, 6_900_000))
            amount = rng.randrange(10, 40) * 1_000_000
        elif scenario == "age_out":
            person = make_person(rng, age=rng.choice([18, 19, 61, 63]))
            slip = make_payslip(rng, person.ho_ten)
        elif scenario == "expired_id":
            person.co_gia_tri_den = REF_DATE - timedelta(days=rng.randint(10, 400))
        elif scenario == "name_mismatch":
            slip.ho_ten = random_name(rng)
        elif scenario == "amount_too_high":
            amount = (min(12 * net, 500_000_000) // 1_000_000 + rng.randint(20, 300)) * 1_000_000
            term = 60
        elif scenario == "dti_fail":
            term = 6
            amount = int(min(12 * net, 500_000_000) * rng.uniform(0.7, 0.95)) // 1_000_000 * 1_000_000
        elif scenario == "old_payslip":
            slip.ky_luong = "2026-06"
        req = LoanRequest(so_tien=amount, ky_han_thang=term, muc_dich=rng.choice(PURPOSES))

        if scenario == "calc_only":
            rate = rng.choice([10, 12, 14.5, 16])
            text = rng.choice(CALC_TEMPLATES).format(
                amount=amount_text(amount, rng), term=term_text(term, rng), rate=f"{rate:g}".replace(".", ","))
            exp = {"recommendation": None, "failed_rules": [], "tier_rate": None, "max_amount": None,
                   "first_payment": schedule(amount, term, rate).tra_thang_dau, "rate": rate}
            return {"scenario": scenario, "request_text": text, "request_gt": req.model_dump() | {"muc_dich": None},
                    "people": None, "expected": exp}

        text = rng.choice(REQUEST_TEMPLATES).format(
            amount=amount_text(amount, rng), term=term_text(term, rng), purpose=req.muc_dich)
        exp = oracle(req, person, None if scenario == "missing_payslip" else slip)
        wanted = {
            "eligible": lambda e: e["recommendation"] == "du_dieu_kien",
            "missing_payslip": lambda e: e["recommendation"] == "can_bo_sung",
        }.get(scenario, lambda e: e["recommendation"] == "khong_du_dieu_kien" and len(e["failed_rules"]) == 1)
        if wanted(exp):
            return {"scenario": scenario, "request_text": text, "request_gt": req.model_dump(),
                    "people": (person, None if scenario == "missing_payslip" else slip), "expected": exp}
    raise RuntimeError(f"Could not build scenario {scenario}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "generated")
    ap.add_argument("--n", type=int, default=100, help="number of cases (scenario mix is proportional)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    total = sum(SCENARIOS.values())
    plan = [s for s, w in SCENARIOS.items() for _ in range(max(1, round(a.n * w / total)))]
    rows = []
    for i, scenario in enumerate(plan):
        case = build_case(scenario, rng)
        cid = f"case_{i:03d}"
        docs = []
        if case["people"]:
            person, slip = case["people"]
            level = LEVELS[i % len(LEVELS)]
            img, lines, fields = render_id(person)
            docs.append({"path": str(save_document(augment(img, level, rng), lines, fields, "id_doc",
                                                   a.out / "cases" / cid / "id_doc.jpg").relative_to(a.out)),
                         "doc_type": "id_doc", "level": level})
            if slip:
                img, lines, fields = render_payslip(slip)
                docs.append({"path": str(save_document(augment(img, level, rng), lines, fields, "payslip",
                                                       a.out / "cases" / cid / "payslip.jpg").relative_to(a.out)),
                             "doc_type": "payslip", "level": level})
        rows.append({"case_id": cid, "scenario": case["scenario"], "request_text": case["request_text"],
                     "request_gt": case["request_gt"], "documents": docs, "ref_date": REF_DATE.isoformat(),
                     "expected": case["expected"]})
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / "cases.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} cases -> {a.out / 'cases.jsonl'}")
    print(dict(Counter(r["scenario"] for r in rows)))
    print(dict(Counter(str(r["expected"]["recommendation"]) for r in rows)))


if __name__ == "__main__":
    main()
