from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

MODEL_NAME = "gpt-5.1"  # or "gpt-4.1", "gpt-4o", etc.


def _load_env_key_from_file() -> str | None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return None

    for line in env_path.read_text().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("METADATA_LABELER_API_KEY="):
            value = stripped.split("=", 1)[1]
            value = value.split("#", 1)[0].strip().strip("'").strip('"')
            return value or None
    return None


def resolve_api_key() -> str:
    api_key = os.getenv("METADATA_LABELER_API_KEY")
    if not api_key:
        api_key = _load_env_key_from_file()
        if api_key:
            os.environ.setdefault("METADATA_LABELER_API_KEY", api_key)
    if not api_key:
        raise RuntimeError(
            "METADATA_LABELER_API_KEY is required (set in environment or .env)."
        )
    return api_key


@lru_cache(maxsize=1)
def get_llm() -> ChatOpenAI:
    # Using kwargs + type ignore to remain compatible across langchain_openai versions
    llm_kwargs: Dict[str, Any] = {
        "model": MODEL_NAME,
        "api_key": SecretStr(resolve_api_key()),
        "temperature": 0.0,
    }
    return ChatOpenAI(**llm_kwargs)  # type: ignore[call-arg]


__all__ = ["MODEL_NAME", "get_llm", "resolve_api_key"]
