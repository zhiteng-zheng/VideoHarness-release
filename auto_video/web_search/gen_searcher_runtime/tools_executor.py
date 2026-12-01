"""Adapted create_gen_image_tools: released search/browse bindings for narration.

Image generation/search, RL rollout and forced-incomplete-answer paths are excluded.
"""
import asyncio
import time

from .gen_web_tools import JinaBrowseTool, WebTextSearchTool, UniversalImageSearchTool


class ResearchToolExecutor:
    """Port of GenImageDeepResearchAgent.custom_call_tool's released dispatcher.

    Changes: no raw argument/result logging, propagate bounded errors, private per-call
    tool registry; do not turn error strings into evidence.
    """
    def __init__(self, tools):
        self.tools = tools
        self.tool_call_durations = []
        self.total_tool_time = 0.0

    async def custom_call_tool(self, tool_name: str, tool_args: dict) -> str:
        if tool_name not in self.tools:
            raise ValueError("Unregistered Gen-Searcher tool")
        tool_call_start = time.perf_counter()
        try:
            tool = self.tools[tool_name]
            if hasattr(tool, "call"):
                if asyncio.iscoroutinefunction(tool.call):
                    result = await tool.call(**tool_args)
                else:
                    result = tool.call(**tool_args)
            elif callable(tool):
                result = tool(**tool_args)
            else:
                raise ValueError("Gen-Searcher tool is not callable")
            return str(result)
        finally:
            elapsed = time.perf_counter() - tool_call_start
            self.tool_call_durations.append(elapsed)
            self.total_tool_time += elapsed


def create_research_tools(*, search_backend, reader, summarizer, image_backend=None) -> dict:
    # Retain the released executor's browse alias for JinaBrowseTool(name="visit").
    tools = {
        "search": WebTextSearchTool(search_backend=search_backend),
        "browse": JinaBrowseTool(reader=reader, summarizer=summarizer),
    }
    if image_backend is not None:
        tools["image_search"] = UniversalImageSearchTool(image_backend=image_backend)
    return tools
