"""Optional visual question answering through any OpenAI-compatible VLM (e.g. Qwen2.5-VL on vLLM).

Used for free-form questions about a document ("Phiếu lương này của tháng nào?"), not for the
fields that drive the credit decision: those come from OCR + validated extraction.
"""

from __future__ import annotations

import base64
import os


def ask_vlm(image_bytes: bytes, question: str) -> str:
    from openai import OpenAI

    client = OpenAI(
        base_url=os.getenv("VLM_BASE_URL", "http://localhost:8002/v1"),
        api_key=os.getenv("VLM_API_KEY", "EMPTY"),
    )
    b64 = base64.b64encode(image_bytes).decode()
    resp = client.chat.completions.create(
        model=os.getenv("VLM_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct"),
        temperature=0,
        max_tokens=300,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": f"Trả lời ngắn gọn bằng tiếng Việt: {question}"},
                ],
            }
        ],
    )
    return resp.choices[0].message.content or ""
