"""OCR-like text corruption, used to stress-test field extraction without running OCR.

Noise levels model common OCR failure modes: lost diacritics, digit/letter confusion,
dropped colons and merged spaces. Results from this simulation are a development aid only.
"""

from __future__ import annotations

import unicodedata

import numpy as np

LEVELS = {
    "clean": dict(diacritics=0.0, confuse=0.0, colon=0.0, space=0.0),
    "low": dict(diacritics=0.15, confuse=0.02, colon=0.1, space=0.02),
    "medium": dict(diacritics=0.4, confuse=0.05, colon=0.3, space=0.05),
    "high": dict(diacritics=0.8, confuse=0.1, colon=0.5, space=0.1),
}
CONFUSIONS = {"0": "O", "1": "l", "5": "S", "8": "B", "2": "Z", "O": "0"}


def _strip(word: str) -> str:
    word = word.replace("đ", "d").replace("Đ", "D")
    return "".join(c for c in unicodedata.normalize("NFD", word) if unicodedata.category(c) != "Mn")


def corrupt_line(line: str, level: str, rng: np.random.Generator) -> str:
    p = LEVELS[level]
    words = []
    for w in line.split(" "):
        if rng.random() < p["diacritics"]:
            w = _strip(w)
        w = "".join(CONFUSIONS[c] if c in CONFUSIONS and rng.random() < p["confuse"] else c for c in w)
        if ":" in w and rng.random() < p["colon"]:
            w = w.replace(":", "")
        words.append(w)
    out = []
    for i, w in enumerate(words):
        out.append(w)
        if i < len(words) - 1 and rng.random() >= p["space"]:
            out.append(" ")
    return "".join(out)
