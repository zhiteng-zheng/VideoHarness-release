from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

from .schema import FrameSample, QualityDescriptor


def analyze_frame_quality(frame_path: Path) -> QualityDescriptor:
    with Image.open(frame_path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.float32)
    brightness = float(gray.mean())
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        sharpness = 0.0
    else:
        center = gray[1:-1, 1:-1]
        laplacian = (
            gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
            - 4.0 * center
        )
        sharpness = float(laplacian.var())
    # Bounded engineering score: 0 means sharp, 1 means heavily blurred.
    blur_score = 1.0 / (1.0 + sharpness / 100.0)
    return QualityDescriptor(
        sharpness=round(sharpness, 3),
        brightness=round(brightness, 3),
        blur_score=round(blur_score, 4),
    )


def aggregate_shot_quality(frames: Sequence[FrameSample]) -> QualityDescriptor:
    metrics = [analyze_frame_quality(Path(frame.path)) for frame in frames]
    return QualityDescriptor(
        sharpness=round(_mean(item.sharpness for item in metrics), 3),
        brightness=round(_mean(item.brightness for item in metrics), 3),
        blur_score=round(_mean(item.blur_score for item in metrics), 4),
    )


def _mean(values) -> float:
    numbers = [float(value) for value in values if value is not None]
    return sum(numbers) / len(numbers) if numbers else 0.0
