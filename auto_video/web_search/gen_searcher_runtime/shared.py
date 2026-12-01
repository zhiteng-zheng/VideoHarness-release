"""Minimal port of upstream shared.DeepResearchTool, without RL/SQLite imports.

Apache-2.0, Gen-Searcher e5078d31859bafee6b6b610f0cd40095cc72e2a4.
Original class/source and licenses are preserved in ../vendor/gen_searcher.
The project-owned run checkpoints replace the upstream global 30-day URL cache.
"""
from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, TypeVar

T = TypeVar("T")


@dataclass(frozen=True)
class ToolOutput:
    name: str
    output: str | None = None
    error: str | None = None


class DeepResearchTool(ABC):
    def __init__(self, name: str, description: str, parameters: dict | None = None):
        self.name = name
        self.description = description
        self._json = {
            "type": "function",
            "function": {"name": name, "description": description,
                         "parameters": parameters or {"type": "object", "properties": {}, "required": []}},
        }
        self.executor: ThreadPoolExecutor | None = None

    @property
    def json(self) -> dict:
        return self._json

    @abstractmethod
    async def call(self, **kwargs) -> str:
        pass

    def set_executor(self, executor: ThreadPoolExecutor | None) -> None:
        self.executor = executor

    def _get_requests_proxies(self) -> dict | None:
        proxy_value = os.getenv("TOOL_HTTPS_PROXY")
        if proxy_value is None:
            return None
        proxy_value = proxy_value.strip()
        if not proxy_value or proxy_value.lower() == "none":
            return {"http": None, "https": None}
        return {"http": proxy_value, "https": proxy_value}

    async def _run_blocking(self, func: Callable[[], T]) -> T:
        return await asyncio.get_running_loop().run_in_executor(self.executor, func)

    async def async_forward(self, **kwargs) -> ToolOutput:
        try:
            return ToolOutput(name=self.name, output=await self.call(**kwargs))
        except Exception as exc:
            return ToolOutput(name=self.name, error=type(exc).__name__)
