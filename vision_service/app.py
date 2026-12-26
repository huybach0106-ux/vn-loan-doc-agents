"""Vision microservice.  uvicorn vision_service.app:app --port 8001"""

from __future__ import annotations

import os
import time
from functools import lru_cache

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from .ocr import OCRBackend, make_backend
from .pipeline import process_image

MAX_BYTES = 8 * 1024 * 1024
app = FastAPI(title="Vision service – document OCR & extraction", version="0.1.0")


@lru_cache(maxsize=1)
def backend() -> OCRBackend:
    return make_backend(os.getenv("OCR_BACKEND", "tesseract"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "ocr_backend": os.getenv("OCR_BACKEND", "tesseract")}


@app.post("/extract")
async def extract_endpoint(file: UploadFile = File(...), doc_type: str | None = Form(None)) -> dict:
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image too large")
    t0 = time.perf_counter()
    try:
        result, lines, info = process_image(data, backend(), doc_type)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {
        "extraction": result.model_dump(),
        "lines": lines,
        "preprocess": info,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.post("/vqa")
async def vqa_endpoint(file: UploadFile = File(...), question: str = Form(...)) -> dict:
    from .vqa import ask_vlm

    try:
        return {"answer": ask_vlm(await file.read(), question)}
    except Exception as exc:  # VLM endpoint not configured / unreachable
        raise HTTPException(502, f"VLM unavailable: {exc}") from exc
