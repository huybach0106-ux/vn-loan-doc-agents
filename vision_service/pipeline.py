"""image bytes -> preprocess -> OCR -> lines -> classify -> extract."""

from __future__ import annotations

from pathlib import Path

from loanagents.schemas import Extraction

from .extract import extract
from .ocr import OCRBackend, group_lines, mean_conf
from .preprocess import ALL_STEPS, load_image, preprocess


def process_image(data: bytes, backend: OCRBackend, doc_type: str | None = None,
                  source: Path | None = None, steps: tuple[str, ...] = ALL_STEPS) -> tuple[Extraction, list[str], dict]:
    img = load_image(data)
    gray, info = preprocess(img, steps=steps)
    words = backend.read(gray, source=source)
    lines = group_lines(words)
    result = extract(lines, doc_type)
    result.ocr_confidence = mean_conf(words)
    info["ocr_backend"] = backend.name
    return result, lines, info
