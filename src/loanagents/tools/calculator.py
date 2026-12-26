"""Repayment schedule on a declining balance (equal principal + interest on the outstanding balance)."""

from __future__ import annotations

from loanagents.schemas import Schedule


def schedule(amount: int, months: int, annual_rate: float, keep_rows: bool = True) -> Schedule:
    if amount <= 0 or months <= 0 or annual_rate <= 0:
        raise ValueError("amount, months and annual_rate must be positive")
    r = annual_rate / 100 / 12
    principal = amount / months
    balance, rows = float(amount), []
    for m in range(1, months + 1):
        interest = balance * r
        rows.append({"thang": m, "goc": round(principal), "lai": round(interest), "tong": round(principal + interest),
                     "du_no_con_lai": round(max(balance - principal, 0))})
        balance -= principal
    return Schedule(
        so_tien=amount,
        ky_han_thang=months,
        lai_suat_nam=annual_rate,
        tra_thang_dau=rows[0]["tong"],
        tra_thang_cuoi=rows[-1]["tong"],
        tong_tien_lai=sum(x["lai"] for x in rows),
        rows=rows if keep_rows else [],
    )


def first_payment(amount: float, months: int, annual_rate: float) -> float:
    return amount / months + amount * annual_rate / 100 / 12


def max_amount_for_payment(payment_cap: float, months: int, annual_rate: float) -> int:
    """Largest amount whose first (highest) instalment fits under payment_cap."""
    return int(payment_cap / (1 / months + annual_rate / 100 / 12))
