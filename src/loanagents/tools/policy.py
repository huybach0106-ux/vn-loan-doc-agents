"""Deterministic credit-policy engine for the fictional "Ngân hàng Demo" unsecured consumer loan.

The LLM never decides eligibility. Rules are explicit, versioned and testable; every rule
returns a human-readable reason that the reviewer and the loan officer can audit.
Conditions mirror the bank's product sheet (same fictional bank as the banking-assistant repo).
"""

from __future__ import annotations

from datetime import date

from loanagents.schemas import Extraction, LoanRequest, PolicyReport, RuleResult
from loanagents.textnorm import age_on, fmt_vnd, name_similarity, normalize_name

from .calculator import first_payment, max_amount_for_payment

POLICY_VERSION = "demo-2026.12"
MIN_AGE, MAX_AGE = 20, 60
MIN_INCOME = 7_000_000
INCOME_MULTIPLE = 12
MAX_LOAN = 500_000_000
MIN_TERM, MAX_TERM = 6, 60
MAX_DTI = 0.5  # first instalment / monthly net income
PAYSLIP_MAX_AGE_MONTHS = 3
NAME_MATCH_THRESHOLD = 0.9


def tier_rate(net_income: int) -> float:
    if net_income >= 25_000_000:
        return 12.0
    if net_income >= 15_000_000:
        return 14.0
    return 18.0


def _months_between(period: str, ref: date) -> int:
    y, m = (int(x) for x in period.split("-"))
    return (ref.year - y) * 12 + (ref.month - m)


def evaluate(request: LoanRequest, id_doc: Extraction | None, payslip: Extraction | None,
             ref_date: date | None = None) -> PolicyReport:
    ref = ref_date or date.today()
    rules: list[RuleResult] = []

    def add(rule: str, passed: bool, detail: str) -> None:
        rules.append(RuleResult(rule=rule, passed=passed, detail=detail))

    missing = []
    if id_doc is None or id_doc.missing:
        missing.append("giấy tờ tùy thân" + (f" (thiếu {', '.join(id_doc.missing)})" if id_doc else ""))
    if payslip is None or payslip.missing:
        missing.append("phiếu lương" + (f" (thiếu {', '.join(payslip.missing)})" if payslip else ""))
    if request.so_tien is None or request.ky_han_thang is None:
        missing.append("số tiền và kỳ hạn vay")
    if missing:
        add("ho_so_day_du", False, "Cần bổ sung: " + "; ".join(missing))
        return PolicyReport(rules=rules, recommendation="can_bo_sung")
    add("ho_so_day_du", True, "Đủ giấy tờ tùy thân, phiếu lương và thông tin khoản vay")

    idf, ps = id_doc.fields, payslip.fields
    dob = date.fromisoformat(str(idf["ngay_sinh"]))
    age = age_on(dob, ref)
    add("do_tuoi", MIN_AGE <= age <= MAX_AGE, f"{age} tuổi (yêu cầu {MIN_AGE}–{MAX_AGE})")

    expiry = date.fromisoformat(str(idf["co_gia_tri_den"]))
    add("giay_to_con_han", expiry >= ref, f"Có giá trị đến {expiry.strftime('%d/%m/%Y')}")

    nat = str(idf.get("quoc_tich") or "")
    add("quoc_tich", "VIET NAM" in normalize_name(nat), f"Quốc tịch: {nat or 'không đọc được'}")

    sim = name_similarity(str(idf["ho_ten"]), str(ps["ho_ten"]))
    add("trung_ten", sim >= NAME_MATCH_THRESHOLD,
        f"Tên trên giấy tờ '{idf['ho_ten']}' và phiếu lương '{ps['ho_ten']}' (độ khớp {sim:.2f})")

    age_months = _months_between(str(ps["ky_luong"]), ref)
    add("phieu_luong_moi", 0 <= age_months <= PAYSLIP_MAX_AGE_MONTHS,
        f"Kỳ lương {ps['ky_luong']} (cách {age_months} tháng, tối đa {PAYSLIP_MAX_AGE_MONTHS})")

    income = int(ps["thuc_linh"])
    add("thu_nhap_toi_thieu", income >= MIN_INCOME, f"Thực lĩnh {fmt_vnd(income)} (tối thiểu {fmt_vnd(MIN_INCOME)})")

    term = request.ky_han_thang
    add("ky_han", MIN_TERM <= term <= MAX_TERM, f"{term} tháng (cho phép {MIN_TERM}–{MAX_TERM})")

    rate = tier_rate(income)
    cap_income = min(INCOME_MULTIPLE * income, MAX_LOAN)
    add("han_muc", request.so_tien <= cap_income,
        f"Đề nghị {fmt_vnd(request.so_tien)}, tối đa {fmt_vnd(cap_income)} (12 lần thu nhập, trần {fmt_vnd(MAX_LOAN)})")

    pay = first_payment(request.so_tien, max(term, 1), rate)
    add("ty_le_tra_no", pay <= MAX_DTI * income,
        f"Kỳ trả đầu {fmt_vnd(pay)} = {pay / income:.0%} thu nhập (tối đa {MAX_DTI:.0%}), lãi suất {rate}%/năm")

    max_amt = min(cap_income, max_amount_for_payment(MAX_DTI * income, max(term, MIN_TERM), rate))
    ok = all(r.passed for r in rules)
    return PolicyReport(
        rules=rules,
        tier_rate=rate,
        max_amount=max(0, max_amt),
        recommendation="du_dieu_kien" if ok else "khong_du_dieu_kien",
    )
