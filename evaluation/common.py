from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from loanagents.config import REPO_ROOT, get_settings
from loanagents.llm import OpenAICompatibleLLM

GENERATED = REPO_ROOT / "data" / "generated"
RESULTS = REPO_ROOT / "results"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"saved -> {path}")


def add_llm_args(ap: argparse.ArgumentParser) -> None:
    s = get_settings()
    ap.add_argument("--base_url", default=s.llm_base_url)
    ap.add_argument("--api_key", default=s.llm_api_key)
    ap.add_argument("--model", default=s.llm_model)
    ap.add_argument("--name", default=None)


def make_llm(a: argparse.Namespace) -> OpenAICompatibleLLM:
    return OpenAICompatibleLLM(a.base_url, a.api_key, a.model, temperature=0.0)


def slug(text: str) -> str:
    return re.sub(r"[^\w.-]+", "_", text)


def table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join(
        "| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |" for r in rows
    )
