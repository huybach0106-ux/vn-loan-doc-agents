"""Vietnamese text helpers shared by the vision service and the agents."""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from difflib import SequenceMatcher


def strip_char(ch: str) -> str:
    if ch in "đĐ":
        return "d" if ch == "đ" else "D"
    base = unicodedata.normalize("NFD", ch)[0]
    return base


def unaccent(text: str) -> str:
    """Length-preserving diacritic removal (one output char per NFC input char).

    Keeping the length lets a regex match on the unaccented copy be mapped back to the
    original string, so labels match even when OCR drops diacritics, while values keep them.
    """
    return "".join(strip_char(c) for c in unicodedata.normalize("NFC", text))


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", " ", unaccent(name)).strip().upper()


def name_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_name(a), normalize_name(b)).ratio()


_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "l": "1", "I": "1", "|": "1", "S": "5", "B": "8", "Z": "2"})


def fix_digits(token: str) -> str:
    """Repair common OCR confusions inside a token that should be numeric."""
    return token.translate(_DIGIT_FIX)


def parse_vnd(text: str) -> int | None:
    """'12.500.000 đ' -> 12500000. Returns None if no number is found."""
    cleaned = fix_digits(re.sub(r"[^\dOolISBZ.,\s]", "", text))
    digits = re.sub(r"\D", "", cleaned)
    return int(digits) if digits else None


def parse_date(text: str) -> date | None:
    m = re.search(r"(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4})", fix_digits(text))
    if not m:
        return None
    d, mth, y = (int(x) for x in m.groups())
    try:
        return date(y, mth, d)
    except ValueError:
        return None


def age_on(dob: date, ref: date) -> int:
    return ref.year - dob.year - ((ref.month, ref.day) < (dob.month, dob.day))


def fmt_vnd(n: float) -> str:
    return f"{round(n):,}".replace(",", ".") + " VND"
