from __future__ import annotations

from .agents import build_graph
from .config import Settings, get_settings
from .llm import ChatLLM, OpenAICompatibleLLM
from .tools.vision_client import make_vision_client


def build_from_settings(settings: Settings | None = None, llm: ChatLLM | None = None):
    s = settings or get_settings()
    llm = llm or OpenAICompatibleLLM(s.llm_base_url, s.llm_api_key, s.llm_model, s.temperature)
    vision = make_vision_client(s.vision_url, s.ocr_backend)
    return build_graph(llm, vision, mode=s.mode, max_steps=s.max_steps)
