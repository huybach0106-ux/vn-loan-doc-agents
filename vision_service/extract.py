"""Document classification and field extraction from OCR lines.

Labels are matched on a diacritic-free copy of the text (OCR often drops or garbles diacritics),
while values are read from the original string, which keeps the diacritics of names.
Extracted fields go through validation and a cross-field consistency check on payslips.
"""

from __future__ import annotations

import re
from datetime import date

from loanagents.schemas import Extraction
from loanagents.textnorm import fix_digits, parse_date, parse_vnd, unaccent

_NUM = r"([\dOolISBZ](?:[\dOolISBZ.,\s]*[\dOolISBZ])?)"
_DATE = r"([\dOolI]{1,2}\s*[/\-.]\s*[\dOolI]{1,2}\s*[/\-.]\s*[\dOolI]{4})"

ID_PATTERNS: dict[str, str] = {
    "so_giay_to": r"\bso\s*(?:giay\s*to)?\s*[:.]?\s*([\dOolI\s]{12,18})",
    "ho_ten": r"ho\s*(?:va)?\s*ten\s*[:.]?\s*([^\n]+)",
    "ngay_sinh": r"ngay\s*sinh\s*[:.]?\s*" + _DATE,
    "gioi_tinh": r"gi\w{1,2}\s*tinh\s*[:.]?\s*(nam|nu)\b",  # OCR often reads "Giới" as "Gidi"
    "quoc_tich": r"qu[oe]c\s*t[iy]ch\s*[:.]?\s*([^\n]+)",
    "co_gia_tri_den": r"(?:co\s*)?gia\s*tri\s*den\s*[:.]?\s*" + _DATE,
}
PAYSLIP_PATTERNS: dict[str, str] = {
    "cong_ty": r"cong\s*ty\s*[:.]?\s*([^\n]+)",
    "ho_ten": r"(?:ho\s*(?:va)?\s*ten|nhan\s*vien)\s*[:.]?\s*([^\n]+)",
    "ky_luong": r"ky\s*luong\s*[:.]?\s*(?:thang\s*)?([\dOolI]{1,2}\s*[/\-.]\s*[\dOolI]{4})",
    "luong_co_ban": r"luong\s*co\s*ban\s*[:.]?\s*" + _NUM,
    "phu_cap": r"phu\s*cap\s*[:.]?\s*" + _NUM,
    "khau_tru": r"khau\s*tru[^:\n\d]*[:.]?\s*" + _NUM,
    "thuc_linh": r"thuc\s*linh\s*[:.]?\s*" + _NUM,
}
REQUIRED = {
    "id_doc": ["so_giay_to", "ho_ten", "ngay_sinh", "co_gia_tri_den"],
    "payslip": ["ho_ten", "ky_luong", "thuc_linh"],
}
KEYWORDS = {
    "payslip": ["phieu luong", "thuc linh", "luong co ban", "ky luong"],
    "id_doc": ["giay to tuy than", "ngay sinh", "quoc tich", "gia tri den"],
}


def classify(text: str) -> str:
    t = unaccent(text).lower()
    scores = {k: sum(kw in t for kw in kws) for k, kws in KEYWORDS.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] >= 2 else "unknown"


def _search(pattern: str, text: str) -> str | None:
    """Match on the unaccented copy, return the span from the original text."""
    m = re.search(pattern, unaccent(text), flags=re.IGNORECASE)
    if not m:
        return None
    start, end = m.span(m.lastindex or 0)
    return text[start:end].strip(" :.-|")


def _upper_tokens(raw: str) -> str:
    """Keep the leading run of capitalised words (names, company names); OCR junk that trails
    a value is almost always lower-case or punctuation. Output is upper-cased."""
    kept = []
    for tok in raw.split():
        tok = tok.strip(".,:;|")
        if tok and tok.isalpha() and tok[0].isupper():
            kept.append(tok.upper())
        elif kept:
            break
    return " ".join(kept)


_AMOUNT = re.compile(r"^\d{1,3}(?:[.,]\d{3})+$|^\d+$")


def _parse_amount(raw: str) -> int | None:
    """First token shaped like an amount ('18.500.000'); stray OCR tokens after it are ignored."""
    tokens = [fix_digits(t.strip(".,")) for t in raw.split()]
    for i, tok in enumerate(tokens):
        for cand in (tok, tok + (tokens[i + 1] if i + 1 < len(tokens) else "")):
            if _AMOUNT.match(cand):
                return parse_vnd(cand)
    return None


def extract(lines: list[str], doc_type: str | None = None, today: date | None = None) -> Extraction:
    text = "\n".join(lines)
    dtype = doc_type or classify(text)
    if dtype not in REQUIRED:
        return Extraction(doc_type="unknown", warnings=["Không nhận diện được loại giấy tờ"])

    patterns = ID_PATTERNS if dtype == "id_doc" else PAYSLIP_PATTERNS
    raw = {k: _search(p, text) for k, p in patterns.items()}
    fields: dict[str, str | int | None] = {}
    warnings: list[str] = []

    for key, val in raw.items():
        if val is None:
            fields[key] = None
            continue
        if key in ("ngay_sinh", "co_gia_tri_den"):
            d = parse_date(val)
            fields[key] = d.isoformat() if d else None
            if d is None:
                warnings.append(f"{key}: ngày không hợp lệ '{val}'")
        elif key == "so_giay_to":
            digits = re.sub(r"\D", "", fix_digits(val.replace(" ", "")))
            fields[key] = digits if len(digits) == 12 else None
            if len(digits) != 12:
                warnings.append(f"so_giay_to: cần 12 chữ số, đọc được '{digits}'")
        elif key == "ky_luong":
            m = re.match(r"(\d{1,2})\s*[/\-.]\s*(\d{4})", fix_digits(val))
            fields[key] = f"{int(m.group(2)):04d}-{int(m.group(1)):02d}" if m else None
        elif key in ("luong_co_ban", "phu_cap", "khau_tru", "thuc_linh"):
            fields[key] = _parse_amount(val)
        elif key in ("ho_ten", "cong_ty"):
            fields[key] = _upper_tokens(val) or None
        elif key == "gioi_tinh":
            fields[key] = "Nữ" if unaccent(val).lower().startswith("nu") else "Nam"
        elif key == "quoc_tich":
            fields[key] = "Việt Nam" if "VIET NAM" in unaccent(val).upper() else val.split("  ")[0]
        else:
            fields[key] = val

    if dtype == "payslip" and all(isinstance(fields.get(k), int) for k in ("luong_co_ban", "phu_cap", "khau_tru", "thuc_linh")):
        expected = fields["luong_co_ban"] + fields["phu_cap"] - fields["khau_tru"]
        if abs(expected - fields["thuc_linh"]) > 1_000:
            warnings.append("Thực lĩnh không khớp lương cơ bản + phụ cấp - khấu trừ (có thể đọc sai số)")

    missing = [k for k in REQUIRED[dtype] if not fields.get(k)]
    return Extraction(doc_type=dtype, fields=fields, missing=missing, warnings=warnings)
