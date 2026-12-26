from dataclasses import replace
from datetime import timedelta

import pytest

from data_gen.build import oracle
from loanagents.request_parser import parse_amount, parse_rate, parse_request, parse_term
from loanagents.schemas import LoanRequest
from loanagents.tools.calculator import first_payment, max_amount_for_payment, schedule
from loanagents.tools.policy import tier_rate

REQ = LoanRequest(so_tien=100_000_000, ky_han_thang=36)


def test_eligible_applicant(applicant):
    person, slip = applicant
    out = oracle(REQ, person, slip)
    assert out["recommendation"] == "du_dieu_kien" and out["failed_rules"] == []
    assert out["tier_rate"] == tier_rate(slip.thuc_linh)


@pytest.mark.parametrize(
    "mutate, rule",
    [
        (lambda p, s: (replace(p, ngay_sinh=p.ngay_sinh.replace(year=p.ngay_sinh.year - 30)), s), "do_tuoi"),
        (lambda p, s: (replace(p, co_gia_tri_den=p.co_gia_tri_den.replace(year=2020)), s), "giay_to_con_han"),
        (lambda p, s: (p, replace(s, ho_ten="TRẦN VĂN BÌNH")), "trung_ten"),
        (lambda p, s: (p, replace(s, ky_luong="2026-05")), "phieu_luong_moi"),
        (lambda p, s: (p, replace(s, luong_co_ban=5_000_000, phu_cap=0, khau_tru=0)), "thu_nhap_toi_thieu"),
    ],
)
def test_each_rule_fails_alone(applicant, mutate, rule):
    person, slip = mutate(*applicant)
    req = LoanRequest(so_tien=30_000_000, ky_han_thang=36)
    out = oracle(req, person, slip)
    assert out["recommendation"] == "khong_du_dieu_kien" and out["failed_rules"] == [rule]


def test_amount_and_dti_rules(applicant):
    person, slip = applicant
    too_much = LoanRequest(so_tien=12 * slip.thuc_linh + 50_000_000, ky_han_thang=60)
    assert "han_muc" in oracle(too_much, person, slip)["failed_rules"]
    short = LoanRequest(so_tien=10 * slip.thuc_linh, ky_han_thang=6)
    assert oracle(short, person, slip)["failed_rules"] == ["ty_le_tra_no"]


def test_missing_documents_need_more_info(applicant):
    out = oracle(REQ, applicant[0], None)
    assert out["recommendation"] == "can_bo_sung" and out["failed_rules"] == ["ho_so_day_du"]


def test_max_amount_respects_dti(applicant):
    _, slip = applicant
    out = oracle(LoanRequest(so_tien=50_000_000, ky_han_thang=12), applicant[0], slip)
    assert first_payment(out["max_amount"], 12, out["tier_rate"]) <= 0.5 * slip.thuc_linh + 1


def test_schedule_math():
    s = schedule(120_000_000, 12, 12.0)
    assert s.tra_thang_dau == 11_200_000 and s.tong_tien_lai == 7_800_000
    assert sum(r["goc"] for r in s.rows) == pytest.approx(120_000_000, abs=12)
    assert max_amount_for_payment(first_payment(1e8, 24, 14), 24, 14) == pytest.approx(1e8, rel=1e-6)
    with pytest.raises(ValueError):
        schedule(0, 12, 12)


@pytest.mark.parametrize(
    "text, amount, term",
    [
        ("Tôi muốn vay 150 triệu trong 2 năm để sửa nhà", 150_000_000, 24),
        ("vay 1,5 tỷ 60 tháng", 1_500_000_000, 60),
        ("Em cần 80tr, kỳ hạn 18 tháng", 80_000_000, 18),
        ("vay 1 tỷ 200 triệu trong 5 năm", 1_200_000_000, 60),
        ("Cho tôi vay 75.000.000 đồng trả trong 36 tháng", 75_000_000, 36),
    ],
)
def test_request_parser(text, amount, term):
    assert parse_amount(text) == amount and parse_term(text) == term


def test_request_parser_purpose_and_rate():
    r = parse_request("Tôi muốn vay 50 triệu trong 12 tháng để mua xe máy.")
    assert r.muc_dich == "mua xe máy"
    assert parse_rate("lãi suất 14,5%/năm") == 14.5


def test_ref_date_boundary(applicant, ref_date):
    person, slip = applicant
    expired_today = replace(person, co_gia_tri_den=ref_date - timedelta(days=1))
    assert oracle(REQ, expired_today, slip)["failed_rules"] == ["giay_to_con_han"]
