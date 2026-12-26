"""How agents reach the vision service: over HTTP (microservice) or in-process (dev/tests)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import httpx


class VisionClient(Protocol):
    def extract(self, path: Path, doc_type: str | None = None) -> dict: ...


class HttpVisionClient:
    def __init__(self, base_url: str, timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def extract(self, path: Path, doc_type: str | None = None) -> dict:
        path = Path(path)
        with path.open("rb") as f:
            files = {"file": (path.name, f, "image/jpeg")}
            data = {"doc_type": doc_type} if doc_type else {}
            r = httpx.post(f"{self.base_url}/extract", files=files, data=data, timeout=self.timeout)
        r.raise_for_status()
        return r.json()


class LocalVisionClient:
    """Runs the same pipeline in-process; `backend` = tesseract | easyocr | simulated[:level]."""

    def __init__(self, backend: str = "tesseract"):
        from vision_service.ocr import make_backend

        self.backend = make_backend(backend)

    def extract(self, path: Path, doc_type: str | None = None) -> dict:
        from vision_service.pipeline import process_image

        path = Path(path)
        result, lines, info = process_image(path.read_bytes(), self.backend, doc_type, source=path)
        return {"extraction": result.model_dump(), "lines": lines, "preprocess": info}


def make_vision_client(url: str, backend: str) -> VisionClient:
    return LocalVisionClient(backend) if url == "local" else HttpVisionClient(url)
