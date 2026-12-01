from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from auto_video.audio_intelligence.subtitle_schema import SubtitleCue, SubtitleDocument
from auto_video.shot_intelligence.render_tools import write_json_atomic


DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE = 22
DEFAULT_SUBTITLE_MAX_LINES = 2


@dataclass(frozen=True)
class SubtitleRenderConfig:
    width: int = 1280
    height: int = 720
    font_name: str = "Microsoft YaHei"
    font_size: int = 32
    outline: int = 2
    margin_v: int = 36
    max_chars_per_line: int = DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE
    max_lines: int = DEFAULT_SUBTITLE_MAX_LINES

    @classmethod
    def from_dict(cls, data: Any) -> "SubtitleRenderConfig":
        if data is None:
            return cls()
        if isinstance(data, cls):
            return data
        if not isinstance(data, Mapping):
            raise ValueError("subtitle render config must be an object")
        result = cls(
            width=int(data.get("width", 1280)),
            height=int(data.get("height", 720)),
            font_name=str(data.get("font_name") or "Microsoft YaHei"),
            font_size=int(data.get("font_size", 32)),
            outline=int(data.get("outline", 2)),
            margin_v=int(data.get("margin_v", 36)),
            max_chars_per_line=int(
                data.get(
                    "max_chars_per_line",
                    DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE,
                )
            ),
            max_lines=int(data.get("max_lines", DEFAULT_SUBTITLE_MAX_LINES)),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.width <= 0 or self.height <= 0 or not self.font_name:
            raise ValueError("subtitle dimensions and font are required")
        if self.font_size <= 0 or self.outline < 0 or self.margin_v < 0:
            raise ValueError("subtitle style values are invalid")
        if self.max_chars_per_line < 8:
            raise ValueError("max_chars_per_line must be at least 8")
        if not 1 <= self.max_lines <= DEFAULT_SUBTITLE_MAX_LINES:
            raise ValueError("subtitle max_lines must be one or two")

    @property
    def deterministic_id(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SubtitleRenderer:
    name = "ass-srt-subtitle-renderer-v3-word-safe-two-line-cues"

    def render(
        self,
        subtitles: Mapping[str, Any] | SubtitleDocument,
        output_dir: Path | str,
        config: Mapping[str, Any] | SubtitleRenderConfig | None = None,
    ) -> dict[str, Any]:
        document = subtitles if isinstance(subtitles, SubtitleDocument) else SubtitleDocument.from_dict(subtitles)
        style = SubtitleRenderConfig.from_dict(config)
        document = _fit_subtitle_document(document, style)
        output = Path(output_dir).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)
        srt_path = output / "subtitles.srt"
        ass_path = output / "subtitles.ass"
        drawtext_path = output / "subtitle_drawtext.filter"
        text_dir = output / "subtitle_text"
        config_path = output / "subtitle_render_config.json"
        text_dir.mkdir(parents=True, exist_ok=True)
        _atomic_text(srt_path, _srt(document, style))
        _atomic_text(ass_path, _ass(document, style))
        _atomic_text(drawtext_path, _drawtext(document, style, text_dir))
        write_json_atomic(config_path, style.to_dict())
        return {
            "renderer": self.name,
            "subtitle_count": len(document.subtitles),
            "srt_path": str(srt_path),
            "ass_path": str(ass_path),
            "drawtext_filter_path": str(drawtext_path),
            "drawtext_text_dir": str(text_dir),
            "config_path": str(config_path),
            "config_id": style.deterministic_id,
        }


def _srt(document: SubtitleDocument, config: SubtitleRenderConfig) -> str:
    rows = []
    for index, cue in enumerate(document.subtitles, 1):
        rows.extend(
            [
                str(index),
                f"{_srt_time(cue.start)} --> {_srt_time(cue.end)}",
                wrap_subtitle_text(cue.text, config.max_chars_per_line, "\n"),
                "",
            ]
        )
    return "\n".join(rows)


def _ass(document: SubtitleDocument, config: SubtitleRenderConfig) -> str:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {config.width}
PlayResY: {config.height}
ScaledBorderAndShadow: yes
WrapStyle: 0

[V4+ Styles]
Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding
Style: Default,{config.font_name},{config.font_size},&H00FFFFFF,&H000000FF,&H00101010,&H80000000,0,0,0,0,100,100,0,0,1,{config.outline},0,2,40,40,{config.margin_v},1

[Events]
Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text
"""
    events = []
    for cue in document.subtitles:
        text = wrap_subtitle_text(cue.text, config.max_chars_per_line, r"\N")
        text = text.replace("{", r"\{").replace("}", r"\}")
        events.append(
            f"Dialogue: 0,{_ass_time(cue.start)},{_ass_time(cue.end)},Default,,0,0,0,,{text}"
        )
    return header + "\n".join(events) + "\n"


def _drawtext(
    document: SubtitleDocument,
    config: SubtitleRenderConfig,
    text_dir: Path,
) -> str:
    filters = []
    previous = "0:v"
    for index, cue in enumerate(document.subtitles, 1):
        text_name = f"cue_{index:04d}.txt"
        _atomic_text(
            text_dir / text_name,
            wrap_subtitle_text(cue.text, config.max_chars_per_line, "\n") + "\n",
        )
        output = "v_subtitled" if index == len(document.subtitles) else f"v_sub_{index:04d}"
        font = config.font_name.replace("'", r"\'").replace(":", r"\:")
        filters.append(
            f"[{previous}]drawtext=font='{font}':textfile='subtitle_text/{text_name}':"
            f"fontcolor=white:fontsize={config.font_size}:borderw={config.outline}:"
            "bordercolor=black:box=1:boxcolor=black@0.20:boxborderw=6:"
            "x=(w-text_w)/2:"
            f"y=h-text_h-{config.margin_v}:line_spacing=4:fix_bounds=1:"
            f"enable='between(t\,{cue.start:.6f}\,{cue.end:.6f})'[{output}]"
        )
        previous = output
    return ";\n".join(filters) + "\n"


def split_subtitle_text(
    text: str,
    max_chars_per_line: int = DEFAULT_SUBTITLE_MAX_CHARS_PER_LINE,
    max_lines: int = DEFAULT_SUBTITLE_MAX_LINES,
) -> tuple[str, ...]:
    """Split display text into sequential cues that each fit the line budget."""

    value = " ".join(text.strip().split())
    if not value:
        raise ValueError("subtitle text must not be empty")
    if max_chars_per_line < 1 or max_lines < 1:
        raise ValueError("subtitle line limits must be positive")
    capacity = max_chars_per_line * max_lines
    chunks: list[str] = []
    while len(value) > capacity:
        window = value[: capacity + 1]
        preferred = [
            index + 1
            for index, character in enumerate(window)
            if character in "，。！？；、：,.!?;: "
            and index + 1 >= max_chars_per_line
            and index + 1 <= capacity
            and _is_safe_text_break(value, index + 1)
        ]
        safe = [
            index
            for index in range(1, capacity + 1)
            if _is_safe_text_break(value, index)
        ]
        split_at = max(preferred or safe, default=0)
        if not split_at:
            split_at = _first_safe_break_after(value, capacity) or len(value)
        chunk = value[:split_at].strip()
        if not chunk:
            split_at = capacity
            chunk = value[:split_at].strip()
        chunks.append(chunk)
        value = value[split_at:].strip()
    if value:
        chunks.append(value)
    return tuple(chunks)


def wrap_subtitle_text(text: str, limit: int, separator: str) -> str:
    value = " ".join(text.strip().split())
    if not value:
        raise ValueError("subtitle text must not be empty")
    lines: list[str] = []
    while len(value) > limit:
        if len(value) <= limit * 2:
            target = len(value) / 2.0
            candidates = [
                index
                for index in range(1, len(value))
                if _is_safe_text_break(value, index)
            ]
            split_at = min(
                candidates,
                key=lambda index: (
                    max(0, len(value[:index].strip()) - limit)
                    + max(0, len(value[index:].strip()) - limit),
                    abs(index - target),
                    0 if value[index - 1].isspace() else 1,
                    -index,
                ),
            ) if candidates else limit
            lines.append(value[:split_at].strip())
            remainder = value[split_at:].strip()
            if remainder:
                lines.append(remainder)
            value = ""
            break
        else:
            window = value[: limit + 1]
            candidates = [
                index + 1
                for index, character in enumerate(window)
                if character in "，。！？；、：,.!?;: "
                and index + 1 >= limit // 2
                and _is_safe_text_break(value, index + 1)
            ]
            safe = [
                index
                for index in range(1, limit + 1)
                if _is_safe_text_break(value, index)
            ]
            split_at = max(candidates or safe, default=0)
            if not split_at:
                split_at = _first_safe_break_after(value, limit) or len(value)
        lines.append(value[:split_at].strip())
        value = value[split_at:].strip()
    if value:
        lines.append(value)
    return separator.join(lines)


def _is_safe_text_break(value: str, index: int) -> bool:
    """Return false only when a boundary would split a Latin-script word."""

    if index <= 0 or index >= len(value):
        return False
    left = value[index - 1]
    right = value[index]
    if right in ",.;:!?，。！？；、：)]}”’":
        return False
    if _latin_word_character(left) and _latin_word_character(right):
        return False
    if left in "-'’" and index >= 2:
        if _latin_word_character(value[index - 2]) and _latin_word_character(right):
            return False
    if right in "-'’" and index + 1 < len(value):
        if _latin_word_character(left) and _latin_word_character(value[index + 1]):
            return False
    return True


def _latin_word_character(character: str) -> bool:
    return character.isascii() and character.isalnum()


def _first_safe_break_after(value: str, index: int) -> int | None:
    for candidate in range(index + 1, len(value)):
        if _is_safe_text_break(value, candidate):
            return candidate
    return None


def _fit_subtitle_document(
    document: SubtitleDocument,
    config: SubtitleRenderConfig,
) -> SubtitleDocument:
    cues = []
    for cue in document.subtitles:
        segments = split_subtitle_text(
            cue.text,
            config.max_chars_per_line,
            config.max_lines,
        )
        if len(segments) == 1:
            cues.append(cue)
            continue
        weights = [max(1, len("".join(value.split()))) for value in segments]
        total_weight = sum(weights)
        consumed = 0
        for index, (segment, weight) in enumerate(
            zip(segments, weights, strict=True),
            start=1,
        ):
            start = cue.start + (cue.end - cue.start) * consumed / total_weight
            consumed += weight
            end = (
                cue.end
                if index == len(segments)
                else cue.start + (cue.end - cue.start) * consumed / total_weight
            )
            cues.append(
                SubtitleCue(
                    subtitle_id=f"{cue.subtitle_id}_part_{index:02d}",
                    start=round(start, 6),
                    end=round(end, 6),
                    text=segment,
                )
            )
    result = SubtitleDocument(
        transcript_id=document.transcript_id,
        subtitles=tuple(cues),
    )
    result.validate()
    return result


def _srt_time(value: float) -> str:
    milliseconds = round(value * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d},{milliseconds:03d}"


def _ass_time(value: float) -> str:
    centiseconds = round(value * 100)
    hours, remainder = divmod(centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6_000)
    seconds, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{seconds:02d}.{centiseconds:02d}"


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)
