from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from .timeline_schema import Timeline


class RendererAdapter:
    """Stable renderer boundary for FFmpeg and future NLE adapters."""

    name = "renderer-not-implemented"

    def render(
        self,
        timeline: Timeline,
        output_path: Path | str | None = None,
        render_config: Mapping[str, Any] | Any | None = None,
    ) -> Any:
        raise NotImplementedError(
            "RendererAdapter is a contract; use an explicit implementation such as FFmpegRenderer"
        )
