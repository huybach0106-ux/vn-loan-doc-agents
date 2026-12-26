"""LLM clients (OpenAI-compatible + scripted test double) and robust JSON extraction."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class LLMOutput:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatLLM(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> LLMOutput: ...


class OpenAICompatibleLLM:
    def __init__(self, base_url: str, api_key: str, model: str, temperature: float = 0.0, max_tokens: int = 700):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def chat(self, messages: list[dict[str, str]]) -> LLMOutput:
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=self.temperature, max_tokens=self.max_tokens
        )
        u = r.usage
        return LLMOutput(r.choices[0].message.content or "", getattr(u, "prompt_tokens", 0) or 0,
                         getattr(u, "completion_tokens", 0) or 0)


class ScriptedLLM:
    """Replays fixed replies, or computes them from the messages. For tests and offline demos."""

    def __init__(self, replies: list[str] | Callable[[list[dict[str, str]]], str]):
        self._replies = replies
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages: list[dict[str, str]]) -> LLMOutput:
        self.calls.append(messages)
        if callable(self._replies):
            return LLMOutput(self._replies(messages))
        if not self._replies:
            raise RuntimeError("ScriptedLLM ran out of replies")
        return LLMOutput(self._replies.pop(0))


_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


def extract_json(text: str) -> dict[str, Any] | None:
    """First JSON object in a model reply (handles ```json fences and surrounding prose)."""
    candidates = _FENCE.findall(text) + [text]
    for cand in candidates:
        start = cand.find("{")
        while start != -1:
            depth = 0
            for i in range(start, len(cand)):
                depth += {"{": 1, "}": -1}.get(cand[i], 0)
                if depth == 0:
                    try:
                        obj = json.loads(cand[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
            start = cand.find("{", start + 1)
    return None
