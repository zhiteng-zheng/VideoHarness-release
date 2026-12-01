from __future__ import annotations

import math
import re
from typing import Sequence


_ZH_VISUAL_METADISCOURSE = re.compile(
    r"画面|镜头|图中|片中|屏幕上|页面|可见|显示|出现|叠加|面对镜头|我们(?:可以)?看到"
)
_EN_VISUAL_METADISCOURSE = re.compile(
    r"\b(?:the (?:footage|image|shot|screen)|on[ -]screen|we (?:can )?see|"
    r"shows?|depicts?|visible|appears?)\b",
    re.IGNORECASE,
)

_ZH_REASONING_MARKERS = (
    "不是", "而是", "不只是", "不仅", "真正", "关键", "核心", "本质",
    "因为", "因此", "所以", "由此", "从而", "于是", "这意味着", "这说明",
    "相反", "反过来", "相比", "与之不同", "不同的是", "但", "然而", "却",
    "一方面", "另一方面", "结果", "代价", "最终", "归根结底", "决定",
)
_EN_REASONING_MARKERS = (
    "not just", "rather than", "the real", "the key", "the core", "because",
    "therefore", "as a result", "which means", "this means", "by contrast",
    "in contrast", "instead", "however", "but", "yet", "whereas", "while",
    "on the one hand", "on the other hand", "the result", "the cost",
    "ultimately", "in the end", "determines",
)

_ZH_OPENING_MARKERS = (
    "不是", "而是", "真正", "关键", "核心", "问题", "为什么", "如何", "看似",
    "表面", "竞争", "分水岭", "两条路径", "目标", "变化", "冲突", "主线",
    "起点", "要回答",
)
_EN_OPENING_MARKERS = (
    "not just", "rather than", "the real", "the key", "the question", "why",
    "how", "seems", "appears", "competition", "two paths", "the goal",
    "the change", "the conflict", "the story", "begins", "we need to answer",
)

_ZH_SYNTHESIS_MARKERS = (
    "因此", "所以", "这意味着", "最终", "归根结底", "本质", "关键", "核心",
    "决定", "结论", "并非", "而是",
)
_EN_SYNTHESIS_MARKERS = (
    "therefore", "so ", "this means", "ultimately", "in the end", "the key",
    "the core", "determines", "the conclusion", "not just", "rather than",
)

_OPENING_WINDOW_BEATS = 3
_CLOSING_WINDOW_BEATS = 2


def audit_narrative_logic(
    beat_rows: Sequence[tuple[str, str]],
    *,
    language: str,
) -> dict[str, object]:
    """Measure whether narration explains a story instead of inventorying pixels.

    This narrow deterministic critic does not decide whether a claim is true. The
    existing evidence and routing gates remain authoritative for that. It detects
    visual metadiscourse ("the image shows...") and the absence of causal,
    contrastive, or synthesizing language across the complete script.
    """

    rows = tuple((str(beat_id), str(text).strip()) for beat_id, text in beat_rows)
    is_zh = language.casefold().startswith("zh")
    visual_pattern = _ZH_VISUAL_METADISCOURSE if is_zh else _EN_VISUAL_METADISCOURSE
    reasoning_markers = _ZH_REASONING_MARKERS if is_zh else _EN_REASONING_MARKERS
    opening_markers = _ZH_OPENING_MARKERS if is_zh else _EN_OPENING_MARKERS
    synthesis_markers = _ZH_SYNTHESIS_MARKERS if is_zh else _EN_SYNTHESIS_MARKERS

    descriptive_ids = tuple(
        beat_id for beat_id, text in rows if visual_pattern.search(text)
    )
    reasoning_ids = tuple(
        beat_id
        for beat_id, text in rows
        if _has_reasoning_marker(
            text,
            markers=reasoning_markers,
            is_zh=is_zh,
        )
    )
    beat_count = len(rows)
    # Keep lexical and surface-form counts as editorial diagnostics only.  Natural
    # narration does not require a fixed vocabulary, and ordinary words such as
    # “显示” or “出现” are too context-dependent to authorize rejection.
    required_reasoning_count = (
        min(beat_count, max(1, math.ceil(beat_count * 0.20)))
        if beat_count
        else 0
    )
    maximum_descriptive_count = math.floor(beat_count * 0.25)
    opening_window = rows[:_OPENING_WINDOW_BEATS]
    closing_window = rows[-_CLOSING_WINDOW_BEATS:]
    opening_has_argument = bool(
        opening_window
        and any(
            _has_reasoning_marker(
                text,
                markers=(*opening_markers, *reasoning_markers),
                is_zh=is_zh,
            )
            or "?" in text
            or "？" in text
            for _, text in opening_window
        )
    )
    closing_has_synthesis = bool(
        closing_window
        and any(
            marker.casefold() in text.casefold()
            for _, text in closing_window
            for marker in synthesis_markers
        )
    )
    return {
        "beat_count": beat_count,
        "descriptive_beat_ids": descriptive_ids,
        "descriptive_beat_count": len(descriptive_ids),
        "maximum_descriptive_beat_count": maximum_descriptive_count,
        "reasoning_beat_ids": reasoning_ids,
        "reasoning_beat_count": len(reasoning_ids),
        "required_reasoning_beat_count": required_reasoning_count,
        "reasoning_beat_ratio": (
            round(len(reasoning_ids) / beat_count, 6) if beat_count else 0.0
        ),
        "opening_window_beat_ids": tuple(value[0] for value in opening_window),
        "closing_window_beat_ids": tuple(value[0] for value in closing_window),
        "opening_has_argument": opening_has_argument,
        "closing_has_synthesis": closing_has_synthesis,
    }


def _has_reasoning_marker(
    text: str,
    *,
    markers: Sequence[str],
    is_zh: bool,
) -> bool:
    normalized = text.casefold()
    if is_zh:
        # “非核心城市” is a location category, not an argumentative use of 核心.
        normalized = normalized.replace("非核心", "")
    return any(marker.casefold() in normalized for marker in markers)


def narrative_logic_issues(audit: dict[str, object]) -> tuple[str, ...]:
    """Keep all keyword/ratio narrative heuristics advisory.

    Subject-route structure, evidence, identity, duration, and spoken readability
    are enforced elsewhere with deterministic contracts.  These surface metrics
    are retained for diagnosis only and never reject a draft.
    """

    del audit
    return ()
