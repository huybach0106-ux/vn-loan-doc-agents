"""Check that every number in a generated text exists in the structured facts it was given."""

from __future__ import annotations

import json
import re
from typing import Any

_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def norm_numbers(text: str, min_digits: int = 2) -> set[str]:
    out = set()
    for tok in _NUM.findall(text):
        if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", tok):  # 1.500.000
            tok = tok.replace(".", "")
        tok = tok.replace(",", ".")
        try:
            val = float(tok)
        except ValueError:
            continue
        s = f"{val:.6f}".rstrip("0").rstrip(".")
        if len(s.replace(".", "")) >= min_digits:
            out.add(s)
    return out


def facts_numbers(facts: Any) -> set[str]:
    text = json.dumps(facts, ensure_ascii=False, default=str)
    nums = norm_numbers(text)
    for d in re.findall(r"\d{4}-\d{2}(?:-\d{2})?", text):  # ISO dates -> allow their parts
        nums |= norm_numbers(d.replace("-", " "))
    # percentages may be written as 0.5 -> 50%
    nums |= {f"{float(n) * 100:g}" for n in list(nums) if "." in n and float(n) < 1}
    return nums


def ungrounded_numbers(text: str, facts: Any) -> set[str]:
    return norm_numbers(text) - facts_numbers(facts)
