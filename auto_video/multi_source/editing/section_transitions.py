from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Mapping

from auto_video.audio_intelligence.subtitle_schema import SubtitleDocument
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument

from .assignment_schema import MultiSourceTimeline
from .common import fingerprint


_DESIGN_STRING_FIELDS = {
    "creative_direction",
    "title_color",
    "secondary_text_color",
    "accent_color",
    "backdrop_color",
    "text_alignment",
}
_DESIGN_NUMBER_RANGES = {
    "backdrop_opacity": (0.0, 0.75),
    "anchor_x": (0.05, 0.95),
    "anchor_y": (0.15, 0.85),
    "title_size_ratio": (0.05, 0.16),
    "letter_spacing": (-2.0, 12.0),
    "outline_width": (0.0, 6.0),
    "shadow_depth": (0.0, 12.0),
    "accent_line_width": (0.0, 0.35),
    "accent_line_thickness": (1.0, 8.0),
    "duration_seconds": (0.6, 2.4),
    "fade_in_seconds": (0.0, 0.8),
    "fade_out_seconds": (0.0, 0.8),
    "entry_offset_x": (-0.15, 0.15),
    "entry_offset_y": (-0.15, 0.15),
    "entry_scale": (0.8, 1.2),
}
_DESIGN_FIELDS = _DESIGN_STRING_FIELDS | set(_DESIGN_NUMBER_RANGES)


class SectionTransitionResolutionError(ValueError):
    """A render-time title-card plan cannot be placed on the final Timeline."""


def resolve_section_transition_cards(
    plan: Mapping[str, Any] | None,
    beats: NarrativeBeatDocument,
    timeline: MultiSourceTimeline,
    *,
    subtitles: SubtitleDocument | None = None,
) -> dict[str, Any] | None:
    """Project Sol's spoken title anchors onto an immutable Timeline."""

    if plan is None:
        return None
    if not isinstance(plan, Mapping):
        raise ValueError("section transition plan must be an object")
    declared = str(plan.get("fingerprint") or "")
    if declared != fingerprint(
        {key: value for key, value in plan.items() if key != "fingerprint"}
    ):
        raise ValueError("section transition plan fingerprint mismatch")
    selection = plan.get("selection")
    if not isinstance(selection, Mapping) or not isinstance(
        selection.get("transitions"), list
    ):
        raise ValueError("section transition plan selection is malformed")

    ranges = timeline.beat_ranges()
    visual_by_parent: dict[str, list[str]] = {}
    visual_text_by_id: dict[str, str] = {}
    for beat in beats.beats:
        parent_id = str(beat.narration_unit_id or beat.beat_id)
        visual_by_parent.setdefault(parent_id, []).append(beat.beat_id)
        visual_text_by_id[beat.beat_id] = beat.text
    if subtitles is not None:
        subtitles.validate()

    cards: list[dict[str, Any]] = []
    for row in selection["transitions"]:
        if not isinstance(row, Mapping):
            raise ValueError("section transition row must be an object")
        incoming = str(row.get("incoming_beat_id") or "")
        incoming_visual = str(row.get("incoming_visual_beat_id") or "")
        visual_ranges = [
            ranges[visual_id]
            for visual_id in visual_by_parent.get(incoming, [])
            if visual_id in ranges
        ]
        if not visual_ranges:
            raise ValueError(
                "section transition cannot resolve incoming narration beat: "
                + incoming
            )
        if incoming_visual not in visual_by_parent.get(incoming, []):
            raise ValueError(
                "section transition visual beat does not belong to incoming narration beat: "
                + incoming_visual
            )
        if incoming_visual not in ranges:
            raise ValueError(
                "section transition cannot resolve incoming visual beat: "
                + incoming_visual
            )
        design = normalize_section_transition_design(row.get("design"))
        visual_start, visual_end = ranges[incoming_visual]
        title_anchor = str(row.get("title_anchor") or "").strip()
        if not title_anchor or title_anchor.casefold() not in visual_text_by_id[
            incoming_visual
        ].casefold():
            raise ValueError(
                "section transition title_anchor is not present in selected visual "
                "beat narration: "
                + incoming_visual
            )
        start = (
            visual_start
            if subtitles is None
            else _resolve_spoken_anchor_start(
                subtitles,
                title_anchor,
                lower=visual_start,
                upper=visual_end,
                visual_text=visual_text_by_id[incoming_visual],
            )
        )
        parent_end = max(value[1] for value in visual_ranges)
        end = min(
            start + design["duration_seconds"],
            parent_end,
            float(timeline.duration),
        )
        if end - start < 0.6:
            raise ValueError(
                "section transition has insufficient incoming visual duration: "
                + incoming
            )
        cards.append(
            {
                "incoming_beat_id": incoming,
                "incoming_visual_beat_id": incoming_visual,
                "start": round(start, 6),
                "end": round(end, 6),
                "eyebrow": str(row.get("eyebrow") or ""),
                "title": str(row.get("title") or ""),
                "subtitle": str(row.get("subtitle") or ""),
                "design": design,
            }
        )
    return {"plan_fingerprint": declared, "cards": cards}


def _resolve_spoken_anchor_start(
    subtitles: SubtitleDocument,
    anchor: str,
    *,
    lower: float,
    upper: float,
    visual_text: str,
) -> float:
    """Locate an exact title phrase on the narration-aligned subtitle clock."""

    folded_anchor = _fold_timing_text(anchor)
    if not folded_anchor:
        raise ValueError("section transition title_anchor must not be empty")

    timed_characters: list[tuple[str, float]] = []
    for cue in subtitles.subtitles:
        if cue.end <= lower + 1e-6 or cue.start >= upper - 1e-6:
            continue
        characters = [value for value in cue.text if not value.isspace()]
        if not characters:
            continue
        duration = cue.end - cue.start
        for index, character in enumerate(characters):
            character_time = cue.start + duration * index / len(characters)
            for folded in character.casefold():
                timed_characters.append((folded, character_time))

    folded_text = "".join(value for value, _ in timed_characters)
    offset = folded_text.find(folded_anchor)
    while offset >= 0:
        candidate = timed_characters[offset][1]
        if lower - 0.02 <= candidate < upper + 0.02:
            return round(min(max(candidate, lower), upper), 6)
        offset = folded_text.find(folded_anchor, offset + 1)

    # Subtitle cues are presentation units and may span adjacent visual beats.
    # Uniform character timing across such a cue can place a boundary phrase
    # slightly before its ASR-aligned visual beat.  The visual beat range is the
    # authoritative narration projection, so fall back to the anchor's position
    # within that text while never placing the card before the selected shot.
    folded_visual_text = _fold_timing_text(visual_text)
    visual_offset = folded_visual_text.find(folded_anchor)
    if visual_offset >= 0 and folded_visual_text:
        projected = lower + (upper - lower) * visual_offset / len(
            folded_visual_text
        )
        return round(min(max(projected, lower), upper), 6)
    raise ValueError(
        "section transition title_anchor has no narration-aligned timing inside "
        f"the selected visual beat: {anchor}"
    )


def _fold_timing_text(value: str) -> str:
    return "".join(character.casefold() for character in value if not character.isspace())


def validate_resolved_section_transition_cards(
    value: Mapping[str, Any],
    *,
    timeline_duration: float,
) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != {
        "plan_fingerprint",
        "cards",
    }:
        raise ValueError("resolved section transition card fields mismatch")
    plan_fingerprint = str(value.get("plan_fingerprint") or "")
    if not re.fullmatch(r"[0-9a-f]{64}", plan_fingerprint):
        raise ValueError("section transition plan fingerprint is invalid")
    raw_cards = value.get("cards")
    if not isinstance(raw_cards, list):
        raise ValueError("resolved section transition cards must be an array")

    cards: list[dict[str, Any]] = []
    prior_start = -1.0
    for raw in raw_cards:
        if not isinstance(raw, Mapping) or set(raw) != {
            "incoming_beat_id",
            "incoming_visual_beat_id",
            "start",
            "end",
            "eyebrow",
            "title",
            "subtitle",
            "design",
        }:
            raise ValueError("resolved section transition card row fields mismatch")
        start = float(raw["start"])
        end = float(raw["end"])
        if not 0.0 <= start < end <= float(timeline_duration) + 1e-6:
            raise ValueError("section transition card timing is outside Timeline")
        if start <= prior_start:
            raise ValueError("section transition cards must follow Timeline order")
        text_fields = {
            name: str(raw[name]) for name in ("eyebrow", "title", "subtitle")
        }
        if not text_fields["title"].strip():
            raise ValueError("section transition card title must not be empty")
        design = normalize_section_transition_design(raw.get("design"))
        cards.append(
            {
                "incoming_beat_id": str(raw["incoming_beat_id"]),
                "incoming_visual_beat_id": str(raw["incoming_visual_beat_id"]),
                "start": start,
                "end": end,
                **text_fields,
                "design": design,
            }
        )
        prior_start = start
    return {"plan_fingerprint": plan_fingerprint, "cards": cards}


def write_section_transition_ass(
    path: Path,
    cards: list[Mapping[str, Any]],
    *,
    width: int,
    height: int,
) -> None:
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding",
        "Style: CardText,Microsoft YaHei,48,&H00FFFFFF,&H000000FF,"
        "&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1",
        "Style: CardShape,Arial,16,&H00FFFFFF,&H000000FF,"
        "&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, "
        "Effect, Text",
    ]
    for card in cards:
        design = normalize_section_transition_design(card.get("design"))
        start = _ass_timestamp(float(card["start"]))
        end = _ass_timestamp(float(card["end"]))
        title_size = max(18.0, height * design["title_size_ratio"])
        eyebrow_size = max(14.0, title_size * 0.35)
        subtitle_size = max(16.0, title_size * 0.44)
        x = width * design["anchor_x"]
        title_y = height * design["anchor_y"]
        eyebrow_y = title_y - title_size * 0.86
        subtitle_y = title_y + title_size * 0.78
        if str(card["eyebrow"]).strip():
            lines.append(
                f"Dialogue: 1,{start},{end},CardText,,0,0,0,,"
                + _text_override(
                    design,
                    width=width,
                    height=height,
                    x=x,
                    y=eyebrow_y,
                    font_size=eyebrow_size,
                    color=design["secondary_text_color"],
                    bold=True,
                )
                + _ass_text(str(card["eyebrow"]))
            )
        accent_width = width * design["accent_line_width"]
        if accent_width > 0.0:
            accent_x = x
            if design["text_alignment"] == "center":
                accent_x -= accent_width / 2.0
            elif design["text_alignment"] == "right":
                accent_x -= accent_width
            accent_y = title_y - title_size * 0.52
            accent_height = max(
                1.0,
                design["accent_line_thickness"] * height / 720.0,
            )
            lines.append(
                f"Dialogue: 0,{start},{end},CardShape,,0,0,0,,"
                + _shape_override(
                    design,
                    width=width,
                    height=height,
                    x=accent_x,
                    y=accent_y,
                )
                + "m 0 0 l "
                + f"{_ass_num(accent_width)} 0 "
                + f"{_ass_num(accent_width)} {_ass_num(accent_height)} "
                + f"0 {_ass_num(accent_height)} 0 0"
            )
        lines.append(
            f"Dialogue: 2,{start},{end},CardText,,0,0,0,,"
            + _text_override(
                design,
                width=width,
                height=height,
                x=x,
                y=title_y,
                font_size=title_size,
                color=design["title_color"],
                bold=True,
            )
            + _ass_text(str(card["title"]))
        )
        if str(card["subtitle"]).strip():
            lines.append(
                f"Dialogue: 1,{start},{end},CardText,,0,0,0,,"
                + _text_override(
                    design,
                    width=width,
                    height=height,
                    x=x,
                    y=subtitle_y,
                    font_size=subtitle_size,
                    color=design["secondary_text_color"],
                    bold=False,
                )
                + _ass_text(str(card["subtitle"]))
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig", newline="\n")


def normalize_section_transition_design(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping) or set(value) != _DESIGN_FIELDS:
        raise ValueError("section transition design fields mismatch")
    creative_direction = str(value["creative_direction"]).strip()
    if not 1 <= len(creative_direction) <= 240:
        raise ValueError("section transition creative direction is invalid")
    result: dict[str, Any] = {"creative_direction": creative_direction}
    for field in (
        "title_color",
        "secondary_text_color",
        "accent_color",
        "backdrop_color",
    ):
        color = str(value[field]).upper()
        if not re.fullmatch(r"#[0-9A-F]{6}", color):
            raise ValueError(f"section transition {field} is invalid")
        result[field] = color
    alignment = str(value["text_alignment"])
    if alignment not in {"left", "center", "right"}:
        raise ValueError("section transition text alignment is invalid")
    result["text_alignment"] = alignment
    for field, (minimum, maximum) in _DESIGN_NUMBER_RANGES.items():
        raw = value[field]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"section transition {field} must be numeric")
        number = float(raw)
        if not math.isfinite(number) or not minimum <= number <= maximum:
            raise ValueError(f"section transition {field} is outside renderer range")
        result[field] = number
    return result


def _text_override(
    design: Mapping[str, Any],
    *,
    width: int,
    height: int,
    x: float,
    y: float,
    font_size: float,
    color: str,
    bold: bool,
) -> str:
    alignment = {"left": 4, "center": 5, "right": 6}[
        str(design["text_alignment"])
    ]
    fade_in_ms = round(float(design["fade_in_seconds"]) * 1000.0)
    fade_out_ms = round(float(design["fade_out_seconds"]) * 1000.0)
    start_x = x + width * float(design["entry_offset_x"])
    start_y = y + height * float(design["entry_offset_y"])
    scale = float(design["entry_scale"]) * 100.0
    outline = float(design["outline_width"]) * height / 720.0
    shadow = float(design["shadow_depth"]) * height / 720.0
    movement = (
        f"\\move({_ass_num(start_x)},{_ass_num(start_y)},"
        f"{_ass_num(x)},{_ass_num(y)},0,{fade_in_ms})"
    )
    return (
        "{"
        f"\\an{alignment}{movement}\\fs{_ass_num(font_size)}"
        f"\\fsp{_ass_num(float(design['letter_spacing']))}"
        f"\\bord{_ass_num(outline)}\\shad{_ass_num(shadow)}"
        f"\\b{1 if bold else 0}"
        f"\\1c{_ass_color(color)}"
        f"\\3c{_ass_color(str(design['backdrop_color']))}"
        f"\\4c{_ass_color(str(design['backdrop_color']))}"
        f"\\fscx{_ass_num(scale)}\\fscy{_ass_num(scale)}"
        f"\\t(0,{fade_in_ms},\\fscx100\\fscy100)"
        f"\\fad({fade_in_ms},{fade_out_ms})"
        "}"
    )


def _shape_override(
    design: Mapping[str, Any],
    *,
    width: int,
    height: int,
    x: float,
    y: float,
) -> str:
    fade_in_ms = round(float(design["fade_in_seconds"]) * 1000.0)
    fade_out_ms = round(float(design["fade_out_seconds"]) * 1000.0)
    start_x = x + width * float(design["entry_offset_x"])
    start_y = y + height * float(design["entry_offset_y"])
    return (
        "{"
        f"\\an7\\move({_ass_num(start_x)},{_ass_num(start_y)},"
        f"{_ass_num(x)},{_ass_num(y)},0,{fade_in_ms})"
        f"\\1c{_ass_color(str(design['accent_color']))}"
        f"\\bord0\\shad0\\fad({fade_in_ms},{fade_out_ms})\\p1"
        "}"
    )


def _ass_color(value: str) -> str:
    color = str(value).lstrip("#")
    return f"&H{color[4:6]}{color[2:4]}{color[0:2]}&"


def _ass_num(value: float) -> str:
    return f"{float(value):.3f}".rstrip("0").rstrip(".") or "0"


def _ass_text(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("{", "\\{")
        .replace("}", "\\}")
        .replace("\r", " ")
        .replace("\n", " ")
    )


def _ass_timestamp(seconds: float) -> str:
    centiseconds = max(0, round(float(seconds) * 100))
    hours, remainder = divmod(centiseconds, 360000)
    minutes, remainder = divmod(remainder, 6000)
    whole_seconds, fraction = divmod(remainder, 100)
    return f"{hours}:{minutes:02d}:{whole_seconds:02d}.{fraction:02d}"
