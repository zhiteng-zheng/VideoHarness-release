from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


_FREEZE_START = re.compile(r"freeze_start:\s*([0-9.]+)")
_FREEZE_END = re.compile(r"freeze_end:\s*([0-9.]+)")
_FREEZE_DURATION = re.compile(r"freeze_duration:\s*([0-9.]+)")


@dataclass(frozen=True)
class MotionQualityPolicy:
    noise_tolerance: float = 0.003
    minimum_freeze_duration: float = 0.35
    maximum_freeze_ratio: float = 0.12
    maximum_single_freeze: float = 0.75

    def validate(self) -> None:
        if not 0.0 < self.noise_tolerance < 1.0:
            raise ValueError("motion noise tolerance must be in (0, 1)")
        if self.minimum_freeze_duration <= 0.0:
            raise ValueError("minimum freeze duration must be positive")
        if not 0.0 <= self.maximum_freeze_ratio < 1.0:
            raise ValueError("maximum freeze ratio must be in [0, 1)")
        if self.maximum_single_freeze < self.minimum_freeze_duration:
            raise ValueError("maximum single freeze is below detection duration")

    def to_dict(self) -> dict[str, float]:
        return {
            "noise_tolerance": self.noise_tolerance,
            "minimum_freeze_duration": self.minimum_freeze_duration,
            "maximum_freeze_ratio": self.maximum_freeze_ratio,
            "maximum_single_freeze": self.maximum_single_freeze,
        }


@dataclass(frozen=True)
class MotionQualityResult:
    duration: float
    freeze_ranges: tuple[tuple[float, float], ...]
    freeze_seconds: float
    freeze_ratio: float
    longest_freeze: float
    gate_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration": round(self.duration, 6),
            "freeze_ranges": [
                {"start": round(start, 6), "end": round(end, 6)}
                for start, end in self.freeze_ranges
            ],
            "freeze_event_count": len(self.freeze_ranges),
            "freeze_seconds": round(self.freeze_seconds, 6),
            "freeze_ratio": round(self.freeze_ratio, 6),
            "longest_freeze": round(self.longest_freeze, 6),
            "gate_passed": self.gate_passed,
        }

    def longest_motion_range(self) -> tuple[float, float]:
        """Return the longest non-frozen interval in assessment-relative time."""
        cursor = 0.0
        best = (0.0, 0.0)
        for start, end in self.freeze_ranges:
            if start - cursor > best[1] - best[0]:
                best = (cursor, start)
            cursor = max(cursor, end)
        if self.duration - cursor > best[1] - best[0]:
            best = (cursor, self.duration)
        return best


def assess_motion_quality(
    ffmpeg: Path | str,
    media: Path | str,
    *,
    start: float = 0.0,
    duration: float,
    policy: MotionQualityPolicy | None = None,
) -> MotionQualityResult:
    active = policy or MotionQualityPolicy()
    active.validate()
    source = Path(media).expanduser().resolve()
    executable = Path(ffmpeg).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(executable)
    if not source.is_file():
        raise FileNotFoundError(source)
    if not math.isfinite(start) or start < 0.0:
        raise ValueError("motion assessment start must be finite and non-negative")
    if not math.isfinite(duration) or duration <= 0.0:
        raise ValueError("motion assessment duration must be finite and positive")
    command = [
        str(executable), "-hide_banner", "-nostats", "-loglevel", "info",
        "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(source),
        "-vf", (
            "scale=160:-2," 
            f"freezedetect=n={active.noise_tolerance}:d={active.minimum_freeze_duration}"
        ),
        "-an", "-f", "null", "NUL",
    ]
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if completed.returncode != 0:
        raise ValueError(
            f"motion assessment failed for {source.name}: {completed.stderr[-800:]}"
        )
    return motion_result_from_log(
        completed.stderr + "\n" + completed.stdout,
        duration=duration,
        policy=active,
    )


def motion_result_from_log(
    output: str,
    *,
    duration: float,
    policy: MotionQualityPolicy | None = None,
) -> MotionQualityResult:
    active = policy or MotionQualityPolicy()
    active.validate()
    starts = [float(value) for value in _FREEZE_START.findall(output)]
    ends = [float(value) for value in _FREEZE_END.findall(output)]
    reported = [float(value) for value in _FREEZE_DURATION.findall(output)]
    ranges: list[tuple[float, float]] = []
    for index, start in enumerate(starts):
        if index < len(ends):
            end = ends[index]
        elif index < len(reported):
            end = start + reported[index]
        else:
            end = duration
        clipped_start = min(duration, max(0.0, start))
        clipped_end = min(duration, max(clipped_start, end))
        if clipped_end - clipped_start >= active.minimum_freeze_duration - 1e-3:
            ranges.append((clipped_start, clipped_end))
    merged = _merge_ranges(ranges)
    freeze_seconds = sum(end - start for start, end in merged)
    freeze_ratio = min(1.0, freeze_seconds / duration)
    longest = max((end - start for start, end in merged), default=0.0)
    passed = (
        freeze_ratio <= active.maximum_freeze_ratio + 1e-9
        and longest <= active.maximum_single_freeze + 1e-9
    )
    return MotionQualityResult(
        duration=duration,
        freeze_ranges=tuple(merged),
        freeze_seconds=freeze_seconds,
        freeze_ratio=freeze_ratio,
        longest_freeze=longest,
        gate_passed=passed,
    )


def _merge_ranges(
    ranges: Iterable[tuple[float, float]],
) -> list[tuple[float, float]]:
    merged: list[list[float]] = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        # Adjacent freeze events can straddle a hard cut.  They contribute to
        # total freeze time, but must remain separate for the longest-event
        # gate because the visual cut itself resets perceived motion.
        if not merged or start >= merged[-1][1] - 1e-6:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]
