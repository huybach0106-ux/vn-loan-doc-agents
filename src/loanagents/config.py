from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LOAN_", env_file=".env", extra="ignore")

    llm_base_url: str = "http://localhost:8000/v1"
    llm_api_key: str = "EMPTY"
    llm_model: str = "qwen2.5-7b-instruct"
    temperature: float = 0.0

    # "http://vision:8001" to use the microservice, "local" to run OCR in-process
    vision_url: str = "local"
    ocr_backend: str = "tesseract"  # tesseract | easyocr | simulated

    mode: str = "plan_execute"  # plan_execute | supervisor
    max_steps: int = 8


def get_settings() -> Settings:
    return Settings()
