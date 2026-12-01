from __future__ import annotations

from typing import Any

from .schema import CameraDescriptor, Entities, VisualAnalysis


VISUAL_ANALYSIS_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "visual_description",
        "entities",
        "actions",
        "scene_type",
        "camera",
        "ocr_text",
        "time_period",
        "confidence",
    ],
    "properties": {
        "visual_description": {"type": "string"},
        "entities": {
            "type": "object",
            "additionalProperties": False,
            "required": ["people", "objects", "locations"],
            "properties": {
                "people": {"type": "array", "items": {"type": "string"}},
                "objects": {"type": "array", "items": {"type": "string"}},
                "locations": {"type": "array", "items": {"type": "string"}},
            },
        },
        "actions": {"type": "array", "items": {"type": "string"}},
        "scene_type": {"type": "string"},
        "camera": {
            "type": "object",
            "additionalProperties": False,
            "required": ["shot_scale", "camera_motion", "composition"],
            "properties": {
                "shot_scale": {"type": "string"},
                "camera_motion": {"type": "string"},
                "composition": {"type": "string"},
            },
        },
        "ocr_text": {"type": "string"},
        "time_period": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}


def visual_analysis_from_dict(data: dict[str, Any]) -> VisualAnalysis:
    entities = _mapping(data.get("entities"))
    camera = _mapping(data.get("camera"))
    confidence = data.get("confidence", 0.0)
    if isinstance(confidence, bool):
        raise ValueError("confidence must be numeric")
    confidence = float(confidence)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("confidence must be between 0 and 1")
    result = VisualAnalysis(
        visual_description=_text(data.get("visual_description"), "unknown"),
        entities=Entities(
            people=_string_list(entities.get("people")),
            objects=_string_list(entities.get("objects")),
            locations=_string_list(entities.get("locations")),
        ),
        actions=_string_list(data.get("actions")),
        scene_type=_text(data.get("scene_type"), "unknown"),
        camera=CameraDescriptor(
            shot_scale=_text(camera.get("shot_scale"), "unknown"),
            camera_motion=_text(camera.get("camera_motion"), "unknown"),
            composition=_text(camera.get("composition"), "unknown"),
        ),
        ocr_text=_text(data.get("ocr_text"), "unknown"),
        time_period=_text(data.get("time_period"), "unknown"),
        confidence=confidence,
    )
    result.validate()
    return result


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text(value: Any, default: str) -> str:
    text = str(value).strip() if value is not None else ""
    return text or default


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    output: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = str(item).strip()
        key = text.casefold()
        if text and key not in seen:
            output.append(text)
            seen.add(key)
    return output
