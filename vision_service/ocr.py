"""OCR backends returning words with boxes, then grouped into reading-order lines.

- tesseract  (default; `apt install tesseract-ocr tesseract-ocr-vie`) – light, CPU only
- easyocr    (`pip install .[easyocr]`) – heavier, often better on photos
- simulated  – reads the generator's ground-truth lines and injects OCR-like noise.
               For development and CI only; never use it for reported accuracy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


@dataclass
class Word:
    text: str
    x: float
    y: float
    w: float
    h: float
    conf: float


class OCRBackend(Protocol):
    name: str

    def read(self, gray: np.ndarray, source: Path | None = None) -> list[Word]: ...


class TesseractBackend:
    name = "tesseract"

    def __init__(self, lang: str = "vie+eng"):
        import pytesseract

        self._tess = pytesseract
        self.lang = lang

    def read(self, gray: np.ndarray, source: Path | None = None) -> list[Word]:
        d = self._tess.image_to_data(gray, lang=self.lang, config="--psm 6", output_type=self._tess.Output.DICT)
        words = []
        for i, text in enumerate(d["text"]):
            conf = float(d["conf"][i])
            if text.strip() and conf >= 0:
                words.append(Word(text, d["left"][i], d["top"][i], d["width"][i], d["height"][i], conf / 100))
        return words


class EasyOCRBackend:
    name = "easyocr"

    def __init__(self) -> None:
        import easyocr

        self.reader = easyocr.Reader(["vi", "en"], gpu=False)

    def read(self, gray: np.ndarray, source: Path | None = None) -> list[Word]:
        words = []
        for box, text, conf in self.reader.readtext(gray, detail=1, paragraph=False):
            xs, ys = [p[0] for p in box], [p[1] for p in box]
            words.append(Word(text, min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), float(conf)))
        return words


class SimulatedBackend:
    name = "simulated"

    def __init__(self, noise: str = "low", seed: int = 0):
        from data_gen.noise import corrupt_line  # dev-only dependency

        self._corrupt = corrupt_line
        self.noise = noise
        self.seed = seed

    def read(self, gray: np.ndarray, source: Path | None = None) -> list[Word]:
        if source is None:
            raise ValueError("SimulatedBackend needs the image path to find its .gt.json sidecar")
        gt = json.loads(Path(source).with_suffix(".gt.json").read_text(encoding="utf-8"))
        rng = np.random.default_rng(self.seed + sum(map(ord, Path(source).name)))
        return [
            Word(self._corrupt(line, self.noise, rng), 0, i * 40, 1000, 30, 0.9)
            for i, line in enumerate(gt["lines"])
        ]


def make_backend(name: str) -> OCRBackend:
    if name == "tesseract":
        return TesseractBackend()
    if name == "easyocr":
        return EasyOCRBackend()
    if name.startswith("simulated"):
        _, _, noise = name.partition(":")
        return SimulatedBackend(noise or "low")
    raise ValueError(f"Unknown OCR backend {name!r}")


def group_lines(words: list[Word]) -> list[str]:
    """Group words into lines by vertical overlap, then order left-to-right."""
    lines: list[list[Word]] = []
    for w in sorted(words, key=lambda w: (w.y + w.h / 2, w.x)):
        cy = w.y + w.h / 2
        for line in lines:
            ref = line[0]
            if abs((ref.y + ref.h / 2) - cy) <= max(ref.h, w.h) * 0.6:
                line.append(w)
                break
        else:
            lines.append([w])
    return [" ".join(w.text for w in sorted(line, key=lambda w: w.x)) for line in lines]


def mean_conf(words: list[Word]) -> float | None:
    return round(float(np.mean([w.conf for w in words])), 3) if words else None
