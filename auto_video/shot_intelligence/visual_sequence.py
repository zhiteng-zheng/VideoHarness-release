from __future__ import annotations

from pathlib import PurePath
from typing import Any, Mapping, Sequence


_STATIC_IMAGE_SUFFIXES = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)


def visual_source_repeats(
    left: Any,
    right: Any,
    *,
    tolerance: float = 1e-6,
) -> bool:
    """Return whether two clips replay any of the same visible source material."""

    left_source = _source_identity(left)
    if not left_source or left_source != _source_identity(right):
        return False
    if _is_static_visual(left) or _is_static_visual(right):
        return True
    left_start, left_end = _source_bounds(left)
    right_start, right_end = _source_bounds(right)
    return min(left_end, right_end) - max(left_start, right_start) > tolerance


def repeated_visual_pairs(rows: Sequence[Any]) -> list[tuple[int, int]]:
    """Return one prior/current pair for every replayed visual occurrence."""

    repeated: list[tuple[int, int]] = []
    for current_index, current in enumerate(rows):
        for prior_index in range(current_index - 1, -1, -1):
            if visual_source_repeats(rows[prior_index], current):
                repeated.append((prior_index, current_index))
                break
    return repeated


def contiguous_visual_runs(
    rows: Sequence[Any],
    *,
    tolerance: float = 1e-3,
) -> list[list[Any]]:
    """Group logical clips that render as one uninterrupted source sequence."""

    ordered = sorted(rows, key=lambda row: _timeline_bounds(row)[0])
    runs: list[list[Any]] = []
    for row in ordered:
        if not runs or not _continues_visual(runs[-1][-1], row, tolerance=tolerance):
            runs.append([row])
        else:
            runs[-1].append(row)
    return runs


def visual_run_duration(run: Sequence[Any]) -> float:
    return sum(max(0.0, end - start) for start, end in map(_timeline_bounds, run))


def _continues_visual(left: Any, right: Any, *, tolerance: float) -> bool:
    left_source = _source_identity(left)
    if not left_source or left_source != _source_identity(right):
        return False
    _, left_timeline_end = _timeline_bounds(left)
    right_timeline_start, _ = _timeline_bounds(right)
    if abs(right_timeline_start - left_timeline_end) > tolerance:
        return False
    if _is_static_visual(left) and _is_static_visual(right):
        return True
    left_source_start, left_source_end = _source_bounds(left)
    right_source_start, right_source_end = _source_bounds(right)
    if left_source_end <= left_source_start or right_source_end <= right_source_start:
        return False
    return abs(right_source_start - left_source_end) <= tolerance


def _source_identity(row: Any) -> str:
    value = str(_value(row, "source_path", "source", default="") or "")
    return value.replace("\\", "/").casefold()


def _source_bounds(row: Any) -> tuple[float, float]:
    return (
        float(_value(row, "source_in", "source_start", default=0.0) or 0.0),
        float(_value(row, "source_out", "source_end", default=0.0) or 0.0),
    )


def _timeline_bounds(row: Any) -> tuple[float, float]:
    return (
        float(_value(row, "timeline_start", default=0.0) or 0.0),
        float(_value(row, "timeline_end", default=0.0) or 0.0),
    )


def _is_static_visual(row: Any) -> bool:
    media_kind = str(_value(row, "media_kind", default="") or "").casefold()
    if media_kind:
        return media_kind == "image"
    source = str(_value(row, "source_path", "source", default="") or "")
    return PurePath(source).suffix.casefold() in _STATIC_IMAGE_SUFFIXES


def _value(row: Any, *names: str, default: Any) -> Any:
    for name in names:
        if isinstance(row, Mapping):
            if name in row and row[name] is not None:
                return row[name]
        else:
            value = getattr(row, name, None)
            if value is not None:
                return value
    return default
