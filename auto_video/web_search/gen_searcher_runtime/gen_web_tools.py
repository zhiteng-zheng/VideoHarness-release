# Adapted from Gen-Searcher e5078d31859bafee6b6b610f0cd40095cc72e2a4.
# Apache-2.0; full upstream source and enclosing licenses retained in ../vendor/gen_searcher.
# Changes: relative lightweight Tool base; injected bounded transports/Responses summarizer;
# fail closed on missing summaries; make image search opt-in; remove raw logging.
"""
Open-source friendly web tools for Vision-DeepResearch.

Provides three DeepResearchTool instances:
- search: text search
- image_search: image search + local download
- visit: web page fetch + summarization

This layer only defines tool interfaces and delegates heavy logic to
`gen_universal_image_search_impl` and `gen_jina_browse_impl`.
"""

from __future__ import annotations

import os
import random
import re
import time
from typing import List, Optional, Union

try:
    import requests
except ImportError:
    requests = None  # type: ignore

from .shared import DeepResearchTool
from .gen_jina_browse_impl import jina_readpage, get_browse_summary


def _clean_html_b(text: str) -> str:
    return re.sub(r"</?b>", "", text or "")


def _text_search_sync(queries: List[str], topk: int = 10, max_retry: int = 1, *, search_backend=None) -> str:
    """Adaptation: injected bounded Serper transport; retain upstream tool formatting."""
    if search_backend is None:
        raise RuntimeError("Gen-Searcher requires an injected search transport")
    results: List[str] = []
    for query in queries:
        pages = search_backend(query, topk=min(10, max(1, topk)))
        snippets = [
            f"[{_clean_html_b(page.get('title', ''))}]({page.get('url', '')}) {_clean_html_b(page.get('snippet', ''))}"
            for page in pages
        ]
        results.append("\n\n".join(snippets) if snippets else f"No results for '{query}'.")
    return "\n\n".join(
        f"--- search result for [{q}] ---\n{r}\n--- end of search result ---"
        for q, r in zip(queries, results)
    )



def _browse_sync(
    url: str,
    query: str,
    read_engine: str = "jina",
    generate_engine: str = "deepseekchat",
    max_retry: int = 1,
    *,
    reader=None,
    summarizer=None,
) -> str:
    """Upstream browse/chunk/goal prompts; injected local read and Responses summary."""
    if reader is None or summarizer is None:
        raise RuntimeError("Gen-Searcher browse requires injected reader and summarizer")
    if read_engine != "jina":
        raise ValueError("Only the released Jina reader is supported")
    source_text = jina_readpage(url, max_retry=1, reader=reader)
    if not isinstance(source_text, str) or not source_text.strip():
        raise ValueError("Gen-Searcher browse returned no body")
    browse_query = query or "Detailed summary of the page."
    def _single_summary(prompt: str) -> Optional[str]:
        return get_browse_summary(prompt, generate_engine=generate_engine,
                                  max_retry=1, summarizer=summarizer)

    output: Optional[str] = None
    try:
        import tiktoken

        encoding = tiktoken.get_encoding("cl100k_base")
        tokenized = encoding.encode(source_text)
        if len(tokenized) > 95000 and get_browse_summary is not None:
            output = (
                "Since the content is too long, the result is split and answered separately. "
                "Please combine the results to get the complete answer.\n"
            )
            num_split = max(2, len(tokenized) // 95000 + 1)
            chunk_len = len(tokenized) // num_split
            outputs: List[str] = []
            for i in range(num_split):
                start_idx = i * chunk_len
                end_idx = min(start_idx + chunk_len + 1024, len(tokenized))
                source_text_i = encoding.decode(tokenized[start_idx:end_idx])
                prompt_i = (
                    "Please read the source content and answer a following question:\n"
                    f"--- begin of source content ---\n{source_text_i}\n--- end of source content ---\n\n"
                    "If there is no relevant information, please clearly refuse to answer. "
                    f"Now answer the question based on the above content:\n{browse_query}"
                )
                out_i = _single_summary(prompt_i)
                outputs.append(out_i or "")
            for i in range(num_split):
                output += (
                    f"--- begin of result part {i + 1} ---\n{outputs[i]}\n"
                    f"--- end of result part {i + 1} ---\n\n"
                )
        else:
            prompt = (
                "Please read the source content and answer a following question:\n"
                f"---begin of source content---\n{source_text}\n---end of source content---\n\n"
                "If there is no relevant information, please clearly refuse to answer. "
                f"Now answer the question based on the above content:\n{browse_query}"
            )
            output = _single_summary(prompt)
    except ImportError:
        prompt = (
            "Please read the source content and answer a following question:\n"
            f"---begin of source content---\n{source_text}\n---end of source content---\n\n"
            "If there is no relevant information, please clearly refuse to answer. "
            f"Now answer the question based on the above content:\n{browse_query}"
        )
        output = _single_summary(prompt)

    if not isinstance(output, str) or not output.strip():
        raise ValueError("Gen-Searcher goal summary is empty")
    return output.strip()


class WebTextSearchTool(DeepResearchTool):
    """Text search tool (Serper Google web search API)."""

    def __init__(self, *, search_backend):
        self._search_backend = search_backend
        super().__init__(
            name="search",
            description="Perform web (text) searches. Supply an array 'query' of search strings; returns top results for each.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of search queries.",
                    },
                    "top_k": {"type": "integer", "description": "Max results per query (default 10)."},
                },
                "required": ["query"],
            },
        )

    async def call(self, query: Union[str, List[str]] = None, top_k: int = 10, **kwargs) -> str:
        raw = kwargs.get("queries") if "queries" in kwargs else query
        queries = [raw] if isinstance(raw, str) else (raw or [])
        if not queries:
            return "[Search] 'query' or 'queries' is required (string or array of strings)."
        return await self._run_blocking(lambda: _text_search_sync(queries, topk=top_k, search_backend=self._search_backend))


def _image_search_sync(query: str, top_k: int = 10, save_dir: str = "saved_img",
                       sample_id=None, max_retry: int = 1, *, image_backend=None) -> str:
    """Released optional reference-image interface; never silently enable downloads."""
    if image_backend is None:
        raise RuntimeError("Image search is not enabled in factual narration research")
    results = image_backend(query=query.strip(), topk=min(max(1, top_k), 20),
                            save_dir=save_dir, sample_id=sample_id)
    if not results:
        return f"[ImageSearch] No image results found for '{query}'."
    lines: List[str] = [f"--- image search result for [{query}] ---"]
    for i, r in enumerate(results, start=1):
        lines.append(f"{i}. title: {r.get('title', 'image')}")
        lines.append(f"   url: {r.get('url', '')}")
        lines.append(f"   local_path: {r.get('local_path', '')}")
        if r.get("page_url"):
            lines.append(f"   page_url: {r['page_url']}")
    lines.append("--- end of image search result ---")
    return "\n".join(lines)


class UniversalImageSearchTool(DeepResearchTool):
    """Image search tool (text-to-image search for reference images)."""

    def __init__(self, *, image_backend=None):
        self._image_backend = image_backend
        super().__init__(
            name="image_search",
            description="Text-to-image search. Given a text query, returns image results (title, url, local_path).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Descriptive text query for image search."},
                    "top_k": {"type": "integer", "description": "Number of images to return (default 10)."},
                    "save_dir": {"type": "string", "description": "Directory to save images (default: saved_img)."},
                    "sample_id": {"type": "string", "description": "Optional sample id prefix for filenames."},
                },
                "required": ["query"],
            },
        )
        self._save_dir = (os.environ.get("IMAGE_SEARCH_SAVE_DIR") or "").strip() or "saved_img"
        self._max_retry = 1

    async def call(
        self,
        query: str = "",
        top_k: int = 10,
        save_dir: Optional[str] = None,
        sample_id: Optional[str] = None,
        **kwargs,
    ) -> str:
        return await self._run_blocking(
            lambda: _image_search_sync(
                query=query,
                top_k=top_k,
                save_dir=save_dir or self._save_dir,
                sample_id=sample_id,
                max_retry=self._max_retry,
                image_backend=self._image_backend,
            )
        )

class JinaBrowseTool(DeepResearchTool):
    """Web browsing tool (read-proxy + LLM summarization)."""

    def __init__(self, *, reader, summarizer):
        self._reader = reader
        self._summarizer = summarizer
        super().__init__(
            name="visit",
            description="Visit webpage(s) and return content/summary. Provide url and goal (query for the page).",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "array", "items": {"type": "string"}, "description": "URL(s) to visit."},
                    "goal": {"type": "string", "description": "What information to extract from the page(s)."},
                },
                "required": ["url", "goal"],
            },
        )
        self._read_engine = "jina"
        self._generate_engine = "configured-responses-backend"
        self._max_retry = 1

    async def call(
        self,
        url: Union[str, List[str]] = None,
        goal: str = "",
        query: str = "",
        **kwargs,
    ) -> str:
        urls = [url] if isinstance(url, str) else (url or [])
        if not urls:
            return "[Visit] 'url' is required."
        # Gen-image agent passes "query"; other callers may use "goal"
        effective_goal = (goal or query or kwargs.get("query") or "").strip()
        goal = effective_goal or "Detailed summary of the page."
        results: List[str] = []
        for u in urls[:5]:
            r = await self._run_blocking(
                lambda uu=u: _browse_sync(
                    url=uu,
                    query=goal,
                    read_engine=self._read_engine,
                    generate_engine=self._generate_engine,
                    max_retry=self._max_retry,
                    reader=self._reader,
                    summarizer=self._summarizer,
                )
            )
            results.append(r)
        return "\n\n=======\n\n".join(results)


__all__ = [
    "WebTextSearchTool",
    "UniversalImageSearchTool",
    "JinaBrowseTool",
    "DeepResearchTool",
]
