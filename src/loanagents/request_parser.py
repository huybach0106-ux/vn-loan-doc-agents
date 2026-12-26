"""Rule-based parser for Vietnamese loan requests: the fallback when the LLM output is invalid,
and the baseline the LLM intake step is compared against."""

from __future__ import annotations

import re

from .schemas import LoanRequest
from .textnorm import unaccent

_AMOUNT = re.compile(
    r"(\d+(?:[.,]\d+)?)\s*(ty|ti|trieu|tr|cu)\b(?:\s*(\d+)\s*(?:trieu|tr)\b)?"  # 1,5 tỷ / 1 tỷ 200 triệu / 80tr
    r"|(\d{1,3}(?:\.\d{3}){2,})"  # 150.000.000
)
_TERM = re.compile(r"(\d+)\s*(thang|nam)\b")
_RATE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|phan tram)")
_PURPOSE = re.compile(r"\bde\s+(.+?)(?:[.?!]|$)")


def parse_amount(text: str) -> int | None:
    m = _AMOUNT.search(unaccent(text).lower())
    if not m:
        return None
    if m.group(4):
        return int(m.group(4).replace(".", ""))
    value = float(m.group(1).replace(",", "."))
    unit = m.group(2)
    amount = value * (1_000_000_000 if unit in ("ty", "ti") else 1_000_000)
    if m.group(3):
        amount += int(m.group(3)) * 1_000_000
    return int(round(amount))


def parse_term(text: str) -> int | None:
    m = _TERM.search(unaccent(text).lower())
    if not m:
        return None
    n = int(m.group(1))
    return n * 12 if m.group(2) == "nam" else n


def parse_rate(text: str) -> float | None:
    m = _RATE.search(unaccent(text).lower())
    return float(m.group(1).replace(",", ".")) if m else None


def parse_request(text: str) -> LoanRequest:
    purpose = None
    m = _PURPOSE.search(unaccent(text).lower())
    if m:  # map back to the original (accented) text using the same span
        start, end = m.span(1)
        purpose = text[start:end].strip()
    return LoanRequest(so_tien=parse_amount(text), ky_han_thang=parse_term(text), muc_dich=purpose)
