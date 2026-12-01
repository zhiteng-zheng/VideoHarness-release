from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Mapping, Sequence

from auto_video.source_identity import (
    SourceRegistry,
    make_namespaced_id,
    validate_source_id,
)


SCHEMA_VERSION = "1.4.0"
ACQUIRED_MEDIA_SCHEMA_VERSION = "1.3.0"
LEGACY_SCHEMA_VERSIONS = frozenset({"1.2.0", "1.3.0"})
SUPPORTED_SCHEMA_VERSIONS = frozenset({SCHEMA_VERSION, *LEGACY_SCHEMA_VERSIONS})


def shot_catalog_source_identity_contract(source_id: str) -> dict[str, str]:
    return {
        "source_id": validate_source_id(source_id),
        "schema_version": SCHEMA_VERSION,
    }


@dataclass(frozen=True)
class FrameSample:
    timestamp: float
    path: str
    position: str


@dataclass
class Entities:
    people: list[str] = field(default_factory=list)
    objects: list[str] = field(default_factory=list)
    locations: list[str] = field(default_factory=list)


@dataclass
class CameraDescriptor:
    shot_scale: str = "unknown"
    camera_motion: str = "unknown"
    composition: str = "unknown"


@dataclass
class QualityDescriptor:
    sharpness: float | None = None
    brightness: float | None = None
    blur_score: float | None = None


@dataclass(frozen=True)
class SourceAssetDescriptor:
    provider: str
    asset_id: str
    source_type: str
    source_path: str
    media_type: str
    license: str
    license_url: str
    attribution: str
    page_url: str
    download_url: str
    sha256: str
    byte_size: int
    acquired_at: str
    verified_at: str
    provenance: str

    def validate(self) -> None:
        required = (
            self.provider,
            self.asset_id,
            self.source_type,
            self.source_path,
            self.media_type,
            self.license,
            self.sha256,
            self.acquired_at,
            self.verified_at,
            self.provenance,
        )
        if not all(required):
            raise ValueError("source asset identity, verification, and provenance are required")
        if self.source_type not in {"external_image", "external_video"}:
            raise ValueError(f"unsupported source asset type: {self.source_type}")
        if self.byte_size <= 0:
            raise ValueError("source asset byte_size must be positive")


@dataclass
class EmbeddingDescriptor:
    model: str
    dimension: int
    vector: list[float]
    generated_at: str
    source_catalog_version: str
    canonical_text_hash: str

    def validate(self) -> None:
        if not self.model:
            raise ValueError("embedding model must not be empty")
        if self.dimension <= 0 or len(self.vector) != self.dimension:
            raise ValueError("embedding dimension must match vector length")
        if not self.generated_at or not self.source_catalog_version:
            raise ValueError("embedding provenance must not be empty")
        if not self.canonical_text_hash:
            raise ValueError("embedding canonical_text_hash must not be empty")


@dataclass
class VisualAnalysis:
    """Model-independent visual fields returned by a VLM adapter."""

    visual_description: str = ""
    entities: Entities = field(default_factory=Entities)
    actions: list[str] = field(default_factory=list)
    scene_type: str = "unknown"
    camera: CameraDescriptor = field(default_factory=CameraDescriptor)
    ocr_text: str = ""
    time_period: str = "unknown"
    confidence: float = 0.0
    embedding: EmbeddingDescriptor | None = None

    def validate(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("VisualAnalysis confidence must be between 0 and 1")


@dataclass
class ShotDescriptor:
    shot_id: str
    source_id: str | None
    start_time: float
    end_time: float
    duration: float
    frames: list[FrameSample]
    visual_description: str
    entities: Entities
    actions: list[str]
    scene_type: str
    camera: CameraDescriptor
    ocr_text: str
    time_period: str
    confidence: float
    quality: QualityDescriptor
    embedding: EmbeddingDescriptor | None = None
    source_asset: SourceAssetDescriptor | None = None

    @classmethod
    def from_dict(
        cls,
        data: Any,
        *,
        inherited_source_id: str | None = None,
        allow_legacy_unresolved: bool = False,
        require_explicit_source: bool = True,
    ) -> "ShotDescriptor":
        row = _mapping(data, "shot")
        _reject_unknown(
            row,
            {
                "shot_id", "source_id", "start_time", "end_time", "duration",
                "frames", "visual_description", "entities", "actions", "scene_type",
                "camera", "ocr_text", "time_period", "confidence", "quality",
                "embedding", "source_asset",
            },
            "shot",
        )
        if require_explicit_source and "source_id" not in row:
            raise ValueError("current shot requires source_id")
        source_id = _source_id(row.get("source_id"), "shot.source_id")
        if source_id is None:
            source_id = inherited_source_id
        elif inherited_source_id is not None and source_id != inherited_source_id:
            raise ValueError("shot source_id does not match ShotCatalog source_id")
        raw_frames = row.get("frames")
        if not isinstance(raw_frames, list):
            raise ValueError("shot frames must be an array")
        raw_actions = row.get("actions")
        if not isinstance(raw_actions, list) or not all(
            isinstance(item, str) for item in raw_actions
        ):
            raise ValueError("shot actions must be an array of strings")
        result = cls(
            shot_id=_required_text(row.get("shot_id"), "shot_id"),
            source_id=source_id,
            start_time=_number(row.get("start_time"), "shot.start_time"),
            end_time=_number(row.get("end_time"), "shot.end_time"),
            duration=_number(row.get("duration"), "shot.duration"),
            frames=[_frame_from_dict(item) for item in raw_frames],
            visual_description=_text(row.get("visual_description"), "visual_description"),
            entities=_entities_from_dict(row.get("entities")),
            actions=list(raw_actions),
            scene_type=_text(row.get("scene_type"), "scene_type"),
            camera=_camera_from_dict(row.get("camera")),
            ocr_text=_text(row.get("ocr_text"), "ocr_text"),
            time_period=_text(row.get("time_period"), "time_period"),
            confidence=_number(row.get("confidence"), "shot.confidence"),
            quality=_quality_from_dict(row.get("quality")),
            embedding=_embedding_from_dict(row.get("embedding")),
            source_asset=_source_asset_from_dict(row.get("source_asset")),
        )
        result.validate(allow_unresolved=allow_legacy_unresolved)
        return result

    def validate(self, *, allow_unresolved: bool = False) -> None:
        if not self.shot_id:
            raise ValueError("shot_id must not be empty")
        if self.source_id is None:
            if not allow_unresolved:
                raise ValueError("shot requires a resolved source_id")
        else:
            validate_source_id(self.source_id)
        if self.start_time < 0 or self.end_time <= self.start_time:
            raise ValueError(f"invalid shot window for {self.shot_id}")
        if abs(self.duration - (self.end_time - self.start_time)) > 0.002:
            raise ValueError(f"duration does not match shot window for {self.shot_id}")
        if len(self.frames) != 3:
            raise ValueError(f"{self.shot_id} must contain beginning, middle, ending frames")
        expected = ["beginning", "middle", "ending"]
        if [frame.position for frame in self.frames] != expected:
            raise ValueError(f"invalid frame positions for {self.shot_id}")
        for frame in self.frames:
            if not (self.start_time <= frame.timestamp <= self.end_time):
                raise ValueError(f"frame outside shot window for {self.shot_id}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"invalid confidence for {self.shot_id}")
        if self.embedding is not None:
            self.embedding.validate()
        if self.source_asset is not None:
            self.source_asset.validate()

    @property
    def qualified_shot_id(self) -> str:
        if self.source_id is None:
            raise ValueError("legacy unresolved shot has no qualified ID")
        return make_namespaced_id(self.source_id, self.shot_id)

    def with_source_id(self, source_id: str) -> "ShotDescriptor":
        resolved = validate_source_id(source_id)
        if self.source_id is not None and self.source_id != resolved:
            raise ValueError("shot source_id does not match ShotCatalog source_id")
        result = self if self.source_id == resolved else replace(self, source_id=resolved)
        result.validate()
        return result


@dataclass
class ShotCatalog:
    source_id: str | None
    source_video: str
    source_duration: float
    detection: dict[str, Any]
    analysis: dict[str, Any]
    shots: list[ShotDescriptor]
    schema_version: str = SCHEMA_VERSION

    @classmethod
    def from_dict(cls, data: Any) -> "ShotCatalog":
        row = _mapping(data, "shot catalog")
        _reject_unknown(
            row,
            {
                "schema_version", "source_id", "source_video", "source_duration",
                "detection", "analysis", "shots",
            },
            "shot catalog",
        )
        schema_version = _required_text(
            row.get("schema_version"), "shot catalog schema_version"
        )
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"unsupported shot catalog schema: {schema_version}")
        is_legacy = schema_version in LEGACY_SCHEMA_VERSIONS
        if not is_legacy and "source_id" not in row:
            raise ValueError("ShotCatalog 1.4.0 requires source_id")
        source_id = _source_id(row.get("source_id"), "shot catalog source_id")
        raw_shots = row.get("shots")
        if not isinstance(raw_shots, list):
            raise ValueError("shot catalog shots must be an array")
        if source_id is None and any(
            isinstance(item, Mapping) and "source_id" in item for item in raw_shots
        ):
            raise ValueError(
                "shots cannot declare source_id when ShotCatalog source_id is unresolved"
            )
        detection = row.get("detection")
        analysis = row.get("analysis")
        if not isinstance(detection, Mapping) or not isinstance(analysis, Mapping):
            raise ValueError("shot catalog detection and analysis must be objects")
        result = cls(
            schema_version=schema_version,
            source_id=source_id,
            source_video=_required_text(row.get("source_video"), "source_video"),
            source_duration=_number(row.get("source_duration"), "source_duration"),
            detection=dict(detection),
            analysis=dict(analysis),
            shots=[
                ShotDescriptor.from_dict(
                    item,
                    inherited_source_id=source_id,
                    allow_legacy_unresolved=is_legacy and source_id is None,
                    require_explicit_source=not is_legacy,
                )
                for item in raw_shots
            ],
        )
        result.validate()
        return result

    def validate(self) -> None:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"unsupported shot catalog schema: {self.schema_version}")
        if not self.source_video:
            raise ValueError("source_video must not be empty")
        is_legacy = self.schema_version in LEGACY_SCHEMA_VERSIONS
        if self.source_id is None:
            if not is_legacy:
                raise ValueError("current ShotCatalog requires a resolved source_id")
            if any(shot.source_id is not None for shot in self.shots):
                raise ValueError(
                    "legacy unresolved ShotCatalog requires unresolved shot source_id values"
                )
        else:
            validate_source_id(self.source_id)
        if self.source_duration <= 0:
            raise ValueError("source_duration must be positive")
        previous_end_by_source: dict[str, float] = {}
        for shot in self.shots:
            shot.validate(allow_unresolved=is_legacy and self.source_id is None)
            if self.source_id is not None and shot.source_id != self.source_id:
                raise ValueError("shot source_id does not match ShotCatalog source_id")
            source_key = (
                shot.source_asset.asset_id if shot.source_asset is not None else "__source_video__"
            )
            previous_end = previous_end_by_source.get(source_key)
            if previous_end is not None and shot.start_time < previous_end - 0.002:
                raise ValueError(f"overlapping shots around {shot.shot_id}")
            previous_end_by_source[source_key] = shot.end_time

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        data = asdict(self)
        if self.source_id is None:
            data.pop("source_id")
            for shot in data["shots"]:
                shot.pop("source_id")
        return data

    @property
    def has_resolved_source_identity(self) -> bool:
        return self.source_id is not None

    def validate_source_registry(self, registry: SourceRegistry) -> None:
        self.validate()
        if self.source_id is None:
            raise ValueError("legacy unresolved ShotCatalog cannot be validated by SourceRegistry")
        source = registry.require(self.source_id)
        if source.duration is not None:
            if self.source_duration > source.duration:
                raise ValueError(
                    f"ShotCatalog duration {self.source_duration} exceeds "
                    f"{self.source_id} duration {source.duration}"
                )
            for shot in self.shots:
                if shot.end_time > source.duration:
                    raise ValueError(
                        f"shot {shot.shot_id} ends beyond {self.source_id} duration "
                        f"{source.duration}"
                    )

    def with_source_id(
        self,
        source_id: str,
        *,
        source_video: str | None = None,
    ) -> "ShotCatalog":
        resolved = validate_source_id(source_id)
        if self.source_id is not None and self.source_id != resolved:
            raise ValueError("ShotCatalog source_id does not match requested source_id")
        result = replace(
            self,
            source_id=resolved,
            source_video=source_video if source_video is not None else self.source_video,
            shots=[shot.with_source_id(resolved) for shot in self.shots],
            schema_version=SCHEMA_VERSION,
        )
        result.validate()
        return result


def merge_analysis(
    *,
    shot_id: str,
    source_id: str,
    start_time: float,
    end_time: float,
    frames: Sequence[FrameSample],
    visual: VisualAnalysis,
    quality: QualityDescriptor,
    source_asset: SourceAssetDescriptor | None = None,
) -> ShotDescriptor:
    return ShotDescriptor(
        shot_id=shot_id,
        source_id=validate_source_id(source_id),
        start_time=round(start_time, 3),
        end_time=round(end_time, 3),
        duration=round(end_time - start_time, 3),
        frames=list(frames),
        visual_description=visual.visual_description,
        entities=visual.entities,
        actions=visual.actions,
        scene_type=visual.scene_type,
        camera=visual.camera,
        ocr_text=visual.ocr_text,
        time_period=visual.time_period,
        confidence=visual.confidence,
        quality=quality,
        embedding=visual.embedding,
        source_asset=source_asset,
    )


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    return value


def _reject_unknown(row: Mapping[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(row) - allowed)
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {unknown}")


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _required_text(value: Any, label: str) -> str:
    result = _text(value, label)
    if not result:
        raise ValueError(f"{label} must not be empty")
    return result


def _source_id(value: Any, label: str) -> str | None:
    if value is None:
        return None
    return validate_source_id(value, label=label)


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _string_list(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{label} must be an array of strings")
    return list(value)


def _frame_from_dict(value: Any) -> FrameSample:
    row = _mapping(value, "frame sample")
    _reject_unknown(row, {"timestamp", "path", "position"}, "frame sample")
    return FrameSample(
        timestamp=_number(row.get("timestamp"), "frame.timestamp"),
        path=_required_text(row.get("path"), "frame.path"),
        position=_required_text(row.get("position"), "frame.position"),
    )


def _entities_from_dict(value: Any) -> Entities:
    row = _mapping(value, "entities")
    _reject_unknown(row, {"people", "objects", "locations"}, "entities")
    return Entities(
        people=_string_list(row.get("people"), "entities.people"),
        objects=_string_list(row.get("objects"), "entities.objects"),
        locations=_string_list(row.get("locations"), "entities.locations"),
    )


def _camera_from_dict(value: Any) -> CameraDescriptor:
    row = _mapping(value, "camera")
    _reject_unknown(
        row,
        {"shot_scale", "camera_motion", "composition"},
        "camera",
    )
    return CameraDescriptor(
        shot_scale=_text(row.get("shot_scale"), "camera.shot_scale"),
        camera_motion=_text(row.get("camera_motion"), "camera.camera_motion"),
        composition=_text(row.get("composition"), "camera.composition"),
    )


def _quality_from_dict(value: Any) -> QualityDescriptor:
    row = _mapping(value, "quality")
    _reject_unknown(row, {"sharpness", "brightness", "blur_score"}, "quality")
    return QualityDescriptor(
        sharpness=_optional_number(row.get("sharpness"), "quality.sharpness"),
        brightness=_optional_number(row.get("brightness"), "quality.brightness"),
        blur_score=_optional_number(row.get("blur_score"), "quality.blur_score"),
    )


def _optional_number(value: Any, label: str) -> float | None:
    return None if value is None else _number(value, label)


def _embedding_from_dict(value: Any) -> EmbeddingDescriptor | None:
    if value is None:
        return None
    row = _mapping(value, "embedding")
    _reject_unknown(
        row,
        {
            "model", "dimension", "vector", "generated_at",
            "source_catalog_version", "canonical_text_hash",
        },
        "embedding",
    )
    dimension = row.get("dimension")
    if isinstance(dimension, bool) or not isinstance(dimension, int):
        raise ValueError("embedding.dimension must be an integer")
    vector = row.get("vector")
    if not isinstance(vector, list):
        raise ValueError("embedding.vector must be an array")
    result = EmbeddingDescriptor(
        model=_required_text(row.get("model"), "embedding.model"),
        dimension=dimension,
        vector=[_number(item, "embedding.vector item") for item in vector],
        generated_at=_required_text(row.get("generated_at"), "embedding.generated_at"),
        source_catalog_version=_required_text(
            row.get("source_catalog_version"), "embedding.source_catalog_version"
        ),
        canonical_text_hash=_required_text(
            row.get("canonical_text_hash"), "embedding.canonical_text_hash"
        ),
    )
    result.validate()
    return result


def _source_asset_from_dict(value: Any) -> SourceAssetDescriptor | None:
    if value is None:
        return None
    row = _mapping(value, "source asset descriptor")
    fields = {
        "provider", "asset_id", "source_type", "source_path", "media_type",
        "license", "license_url", "attribution", "page_url", "download_url",
        "sha256", "byte_size", "acquired_at", "verified_at", "provenance",
    }
    _reject_unknown(row, fields, "source asset descriptor")
    missing = sorted(fields - set(row))
    if missing:
        raise ValueError(f"source asset descriptor missing fields: {missing}")
    byte_size = row["byte_size"]
    if isinstance(byte_size, bool) or not isinstance(byte_size, int):
        raise ValueError("source asset byte_size must be an integer")
    result = SourceAssetDescriptor(
        provider=_text(row["provider"], "source asset provider"),
        asset_id=_text(row["asset_id"], "source asset asset_id"),
        source_type=_text(row["source_type"], "source asset source_type"),
        source_path=_text(row["source_path"], "source asset source_path"),
        media_type=_text(row["media_type"], "source asset media_type"),
        license=_text(row["license"], "source asset license"),
        license_url=_text(row["license_url"], "source asset license_url"),
        attribution=_text(row["attribution"], "source asset attribution"),
        page_url=_text(row["page_url"], "source asset page_url"),
        download_url=_text(row["download_url"], "source asset download_url"),
        sha256=_text(row["sha256"], "source asset sha256"),
        byte_size=byte_size,
        acquired_at=_text(row["acquired_at"], "source asset acquired_at"),
        verified_at=_text(row["verified_at"], "source asset verified_at"),
        provenance=_text(row["provenance"], "source asset provenance"),
    )
    result.validate()
    return result
