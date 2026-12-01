"""Released reader/summary entrypoints with injected project-owned providers.

Ported from tools/gen_jina_browse_impl.py, Apache-2.0, pinned e5078d31859bafee6b6b610f0cd40095cc72e2a4.
Changes: no independent OpenAI client, env mutation or silent None fallback; Responses
and Jina transport/error bounds remain owned by the existing project adapters.
"""
from __future__ import annotations

from typing import Callable


def jina_readpage(url: str, max_retry: int = 1, *, reader: Callable) -> str:
    if max_retry != 1:
        raise ValueError("Retries belong to the project's bounded reader")
    text = reader(url)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Jina read returned no source text")
    return text


def get_browse_summary(prompt: str, generate_engine: str = "configured-responses-backend",
                       max_retry: int = 1, *, summarizer: Callable) -> str:
    if max_retry != 1:
        raise ValueError("Retries belong to the project's bounded inference backend")
    text = summarizer(prompt, generate_engine=generate_engine)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Gen-Searcher goal summary is empty")
    return text
