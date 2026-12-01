from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Mapping

from jsonschema import Draft202012Validator

from auto_video.multi_source.editing.common import resolve_project_path, write_json_atomic
from auto_video.multi_source.editing.media import validate_external_narration
from auto_video.multi_source.editing.routing_schema import (
    BeatSourceRoutingPlan,
    narrative_beats_fingerprint,
)
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument

from .project_schema import RealMultiSourceProjectSpec


ROOT = Path(__file__).resolve().parent
PROJECT_SCHEMA = ROOT / "real_multi_source_project.schema.json"
TARGET_AUDIO_TOLERANCE_SECONDS = 0.05


def load_real_project_spec(path: Path | str) -> RealMultiSourceProjectSpec:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"real project spec is not readable JSON: {exc}") from exc
    _validate_schema(payload, PROJECT_SCHEMA, "real project spec")
    return RealMultiSourceProjectSpec.from_dict(payload)


def write_real_project_spec(
    path: Path | str, spec: RealMultiSourceProjectSpec
) -> Path:
    if not isinstance(spec, RealMultiSourceProjectSpec):
        raise ValueError("project spec must be RealMultiSourceProjectSpec")
    payload = spec.to_dict()
    _validate_schema(payload, PROJECT_SCHEMA, "real project spec")
    RealMultiSourceProjectSpec.from_dict(payload)
    return write_json_atomic(path, payload)


def validate_real_project_inputs(
    spec: RealMultiSourceProjectSpec,
    *,
    project_root: Path | str,
    ffprobe_path: Path | str | None,
) -> dict[str, Any]:
    if not isinstance(spec, RealMultiSourceProjectSpec):
        raise ValueError("input validation requires RealMultiSourceProjectSpec")
    root = Path(project_root).expanduser().resolve()
    source_paths: dict[str, str] = {}
    for source in spec.sources:
        path = resolve_project_path(root, source.video_path)
        if not path.is_file():
            raise FileNotFoundError(f"source {source.source_id} video is missing: {path}")
        source_paths[source.source_id] = str(path)
    script_path = _require_file(root, spec.narration_script_path, "narration script")
    narration_path = _require_file(root, spec.narration_audio_path, "narration audio")
    beats_path = _require_file(root, spec.beats_path, "narrative beats")
    routing_path = _require_file(root, spec.routing_plan_path, "beat source routing plan")
    script = script_path.read_text(encoding="utf-8-sig").strip()
    if not script:
        raise ValueError("narration script must not be empty")
    beats = NarrativeBeatDocument.from_dict(_read_json(beats_path, "narrative beats"))
    routing = BeatSourceRoutingPlan.from_dict(_read_json(routing_path, "routing plan"))
    if routing.project_id != spec.project_id:
        raise ValueError("routing plan project_id does not match real project spec")
    if routing.narrative_beats_fingerprint != narrative_beats_fingerprint(beats):
        raise ValueError("routing plan narrative beats fingerprint mismatch")
    beat_ids = [beat.beat_id for beat in beats.beats]
    route_ids = [route.beat_id for route in routing.routes]
    missing_routes = sorted(set(beat_ids) - set(route_ids))
    extra_routes = sorted(set(route_ids) - set(beat_ids))
    if missing_routes or extra_routes or len(route_ids) != len(beat_ids):
        raise ValueError(
            "routing plan must contain exactly one route for every Narrative Beat; "
            f"missing={missing_routes}, extra={extra_routes}"
        )
    _validate_script_coverage(script, beats)
    configured = {source.source_id for source in spec.sources}
    routed: set[str] = set()
    for route in routing.routes:
        routed.update(route.allowed_source_ids)
        routed.update(route.forbidden_source_ids)
    unknown = sorted(routed - configured)
    if unknown:
        raise ValueError(f"routing plan references sources outside project spec: {unknown}")
    narration = validate_external_narration(
        narration_path, ffprobe_path=ffprobe_path
    )
    delta = abs(float(narration["duration"]) - spec.target_duration)
    if delta > TARGET_AUDIO_TOLERANCE_SECONDS + 1e-6:
        raise ValueError(
            "narration duration differs from target_duration beyond the existing "
            f"technical tolerance ({delta:.6f}s > {TARGET_AUDIO_TOLERANCE_SECONDS:.6f}s)"
        )
    return {
        "project_id": spec.project_id,
        "project_fingerprint": spec.fingerprint,
        "project_root": str(root),
        "source_paths": dict(sorted(source_paths.items())),
        "source_count": len(spec.sources),
        "script_path": str(script_path),
        "script_fingerprint": canonical_text_fingerprint(script),
        "beats_path": str(beats_path),
        "narrative_beats_fingerprint": narrative_beats_fingerprint(beats),
        "routing_path": str(routing_path),
        "routing_plan_fingerprint": routing.fingerprint,
        "narration": narration,
    }


def _validate_script_coverage(script: str, beats: NarrativeBeatDocument) -> None:
    visual_projection = bool(
        str(beats.planner.get("visual_decomposition_version") or "").strip()
    )
    if visual_projection:
        _validate_visual_projection_script_ownership(script, beats)
        return

    if any(beat.visual_only and not beat.text for beat in beats.beats):
        raise ValueError(
            "ordered Narrative Beat text does not cover narration script: "
            "empty visual-only children require an audited visual projection "
            "and parent narration ownership"
        )
    combined = " ".join(beat.text for beat in beats.beats)
    if _normalized_script(script) != _normalized_script(combined):
        raise ValueError(
            "ordered Narrative Beat text does not cover narration script after "
            "punctuation/whitespace normalization"
        )


def _validate_visual_projection_script_ownership(
    script: str,
    beats: NarrativeBeatDocument,
) -> None:
    """Validate spoken ownership separately from visual child text.

    ``source_script`` remains the authoritative spoken contract.  Ordinary
    visual children must reconstruct each parent unit exactly through ordered,
    non-overlapping child spans.  A collective visual-only group owns one real
    parent interval but deliberately carries no copied narration text.
    """

    source_script = beats.source_script
    if not source_script or script != source_script:
        raise ValueError(
            "visual projection source_script does not cover narration script "
            "exactly"
        )

    groups: list[tuple[str, list[Any]]] = []
    closed_parent_ids: set[str] = set()
    for beat in beats.beats:
        parent_id = beat.narration_unit_id
        if groups and groups[-1][0] == parent_id:
            groups[-1][1].append(beat)
            continue
        if parent_id in closed_parent_ids:
            raise ValueError(
                "visual projection has duplicate non-contiguous spoken ownership "
                f"for narration_unit_id={parent_id}"
            )
        if groups:
            closed_parent_ids.add(groups[-1][0])
        groups.append((parent_id, [beat]))

    source_cursor = 0
    for parent_id, children in groups:
        expected_sequence = list(range(1, len(children) + 1))
        actual_sequence = [child.sequence_order for child in children]
        if actual_sequence != expected_sequence:
            raise ValueError(
                "visual projection child sequence does not cover parent in order: "
                f"narration_unit_id={parent_id}"
            )
        parent_starts = {
            child.shared_narration_span["parent_start"] for child in children
        }
        parent_ends = {
            child.shared_narration_span["parent_end"] for child in children
        }
        if parent_starts != {0} or len(parent_ends) != 1:
            raise ValueError(
                "visual projection children disagree on parent narration span: "
                f"narration_unit_id={parent_id}"
            )
        parent_length = next(iter(parent_ends))
        if parent_length <= 0 or source_cursor + parent_length > len(source_script):
            raise ValueError(
                "visual projection references an unknown or empty narration parent: "
                f"narration_unit_id={parent_id}"
            )
        parent_text = source_script[source_cursor : source_cursor + parent_length]
        collective_visual_only = all(
            child.visual_only and child.text == "" for child in children
        )
        if collective_visual_only:
            expected_span = {
                "parent_start": 0,
                "parent_end": parent_length,
                "child_start": 0,
                "child_end": parent_length,
            }
            if not parent_text.strip() or any(
                child.shared_narration_span != expected_span
                for child in children
            ):
                raise ValueError(
                    "collective visual-only children do not share the complete "
                    "parent narration span: "
                    f"narration_unit_id={parent_id}"
                )
        else:
            if any(child.visual_only or not child.text for child in children):
                raise ValueError(
                    "ordinary visual projection cannot mix empty/visual-only and "
                    "spoken child ownership: "
                    f"narration_unit_id={parent_id}"
                )
            child_cursor = 0
            for child in children:
                span = child.shared_narration_span
                if (
                    span["child_start"] != child_cursor
                    or span["child_end"] - span["child_start"] != len(child.text)
                    or parent_text[span["child_start"] : span["child_end"]]
                    != child.text
                ):
                    raise ValueError(
                        "ordinary visual child text/span does not cover parent "
                        "narration exactly: "
                        f"narration_unit_id={parent_id}, beat_id={child.beat_id}"
                    )
                child_cursor = span["child_end"]
            if child_cursor != parent_length:
                raise ValueError(
                    "ordinary visual children leave parent narration uncovered: "
                    f"narration_unit_id={parent_id}"
                )
        source_cursor += parent_length

    if source_cursor != len(source_script):
        raise ValueError(
            "visual projection parent ownership does not cover narration script "
            "exactly; source_script contains unowned characters"
        )


def _normalized_script(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in normalized if character.isalnum())


def canonical_text_fingerprint(value: str) -> str:
    from auto_video.pipeline.pipeline_state import fingerprint

    return fingerprint({"normalized_narration_script": _normalized_script(value)})


def _require_file(root: Path, portable: str, label: str) -> Path:
    path = resolve_project_path(root, portable)
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    return path


def _read_json(path: Path, label: str) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not readable JSON: {exc}") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must contain a JSON object")
    return value


def _validate_schema(payload: Any, schema_path: Path, label: str) -> None:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(payload),
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    if errors:
        where = ".".join(str(item) for item in errors[0].absolute_path) or "<root>"
        raise ValueError(f"{label} schema validation failed at {where}: {errors[0].message}")
