from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from auto_video.audio_intelligence.transcript_schema import Transcript, TranscriptSegment
from auto_video.pipeline.pipeline_state import fingerprint as canonical_fingerprint
from auto_video.shot_intelligence.schema import ShotCatalog, ShotDescriptor
from auto_video.shot_intelligence.source_consistency import (
    validate_transcript_shot_catalog_sources,
)
from auto_video.source_identity import (
    SourceRegistry,
    make_namespaced_id,
    parse_namespaced_id,
    validate_source_id,
)
from auto_video.source_identity.paths import (
    normalize_portable_source_path,
    portable_source_path_key,
)


MULTI_SOURCE_MANIFEST_VERSION = "1.0.0"


@dataclass(frozen=True)
class SourceDocumentBundle:
    source_id: str
    transcript: Transcript
    shot_catalog: ShotCatalog
    registry: SourceRegistry = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        source_id = validate_source_id(self.source_id)
        object.__setattr__(self, "source_id", source_id)
        if not isinstance(self.transcript, Transcript):
            raise ValueError("bundle transcript must be a Transcript")
        if not isinstance(self.shot_catalog, ShotCatalog):
            raise ValueError("bundle shot_catalog must be a ShotCatalog")
        if not isinstance(self.registry, SourceRegistry):
            raise ValueError("bundle registry must be a SourceRegistry")
        if self.transcript.source_id is None:
            raise ValueError(
                f"source {source_id} has a legacy unresolved Transcript"
            )
        if self.shot_catalog.source_id is None:
            raise ValueError(
                f"source {source_id} has a legacy unresolved ShotCatalog"
            )
        if self.transcript.source_id != source_id:
            raise ValueError(
                f"bundle source_id {source_id!r} does not match Transcript source_id "
                f"{self.transcript.source_id!r}"
            )
        if self.shot_catalog.source_id != source_id:
            raise ValueError(
                f"bundle source_id {source_id!r} does not match ShotCatalog source_id "
                f"{self.shot_catalog.source_id!r}"
            )
        try:
            validate_transcript_shot_catalog_sources(
                self.transcript,
                self.shot_catalog,
                require_resolved=True,
            )
            self.transcript.validate_source_registry(self.registry)
            self.shot_catalog.validate_source_registry(self.registry)
        except Exception as exc:
            raise ValueError(f"source {source_id} document validation failed: {exc}") from exc
        if len(self.qualified_segment_ids) != len(set(self.qualified_segment_ids)):
            raise ValueError(f"source {source_id} has duplicate qualified segment IDs")
        if len(self.qualified_shot_ids) != len(set(self.qualified_shot_ids)):
            raise ValueError(f"source {source_id} has duplicate qualified shot IDs")

    def validate(self, registry: SourceRegistry | None = None) -> None:
        expected_registry = registry if registry is not None else self.registry
        if not isinstance(expected_registry, SourceRegistry):
            raise ValueError("bundle registry must be a SourceRegistry")
        if expected_registry.fingerprint != self.registry.fingerprint:
            raise ValueError(
                f"source {self.source_id} was validated against a different SourceRegistry"
            )
        if self.transcript.source_id is None or self.shot_catalog.source_id is None:
            raise ValueError(f"source {self.source_id} contains unresolved legacy identity")
        if (
            self.transcript.source_id != self.source_id
            or self.shot_catalog.source_id != self.source_id
        ):
            raise ValueError(f"source {self.source_id} bundle/document identity mismatch")
        validate_transcript_shot_catalog_sources(
            self.transcript,
            self.shot_catalog,
            require_resolved=True,
        )
        self.transcript.validate_source_registry(expected_registry)
        self.shot_catalog.validate_source_registry(expected_registry)
        if len(self.qualified_segment_ids) != len(set(self.qualified_segment_ids)):
            raise ValueError(f"source {self.source_id} has duplicate qualified segment IDs")
        if len(self.qualified_shot_ids) != len(set(self.qualified_shot_ids)):
            raise ValueError(f"source {self.source_id} has duplicate qualified shot IDs")

    @property
    def qualified_segment_ids(self) -> tuple[str, ...]:
        return tuple(segment.qualified_segment_id for segment in self.transcript.segments)

    @property
    def qualified_shot_ids(self) -> tuple[str, ...]:
        return tuple(shot.qualified_shot_id for shot in self.shot_catalog.shots)

    @property
    def segment_count(self) -> int:
        return len(self.transcript.segments)

    @property
    def shot_count(self) -> int:
        return len(self.shot_catalog.shots)

    @property
    def duration_summary(self) -> Mapping[str, float]:
        return MappingProxyType(
            {
                "transcript_end": self.transcript.duration,
                "source_duration": self.shot_catalog.source_duration,
            }
        )

    @property
    def transcript_fingerprint(self) -> str:
        return canonical_fingerprint(self.transcript.to_dict())

    @property
    def shot_catalog_fingerprint(self) -> str:
        return canonical_fingerprint(self.shot_catalog.to_dict())

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self._identity_payload())

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "registry_fingerprint": self.registry.fingerprint,
            "transcript_fingerprint": self.transcript_fingerprint,
            "shot_catalog_fingerprint": self.shot_catalog_fingerprint,
            "segment_count": self.segment_count,
            "shot_count": self.shot_count,
        }


@dataclass(frozen=True)
class MultiSourceCorpus:
    project_id: str
    registry: SourceRegistry
    bundles: tuple[SourceDocumentBundle, ...]
    _segment_index: Mapping[str, TranscriptSegment] = field(
        init=False,
        repr=False,
        compare=False,
    )
    _shot_index: Mapping[str, ShotDescriptor] = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        project_id = validate_source_id(self.project_id, label="project_id")
        if not isinstance(self.registry, SourceRegistry):
            raise ValueError("corpus registry must be a SourceRegistry")
        if project_id != self.registry.project_id:
            raise ValueError("corpus project_id does not match SourceRegistry project_id")
        if not isinstance(self.bundles, (tuple, list)):
            raise ValueError("corpus bundles must be an array")
        bundles = tuple(self.bundles)
        if not bundles:
            raise ValueError("MultiSourceCorpus requires at least one source bundle")
        if not all(isinstance(bundle, SourceDocumentBundle) for bundle in bundles):
            raise ValueError("corpus bundles must contain SourceDocumentBundle values")
        source_ids = [bundle.source_id for bundle in bundles]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("duplicate bundle source_id values are not allowed")
        ordered = tuple(sorted(bundles, key=lambda bundle: bundle.source_id))
        registry_ids = {source.source_id for source in self.registry.sources}
        bundle_ids = set(source_ids)
        missing = sorted(registry_ids - bundle_ids)
        extra = sorted(bundle_ids - registry_ids)
        if missing:
            raise ValueError(f"SourceRegistry sources are missing bundles: {missing}")
        if extra:
            raise ValueError(f"corpus contains sources outside SourceRegistry: {extra}")

        segment_index: dict[str, TranscriptSegment] = {}
        shot_index: dict[str, ShotDescriptor] = {}
        for bundle in ordered:
            bundle.validate(self.registry)
            for segment in bundle.transcript.segments:
                qualified = segment.qualified_segment_id
                _validate_qualified_id(
                    qualified,
                    expected_source_id=bundle.source_id,
                    expected_local_id=segment.segment_id,
                    label="segment",
                )
                if qualified in segment_index:
                    raise ValueError(f"duplicate qualified segment ID: {qualified}")
                segment_index[qualified] = segment
            for shot in bundle.shot_catalog.shots:
                qualified = shot.qualified_shot_id
                _validate_qualified_id(
                    qualified,
                    expected_source_id=bundle.source_id,
                    expected_local_id=shot.shot_id,
                    label="shot",
                )
                if qualified in shot_index:
                    raise ValueError(f"duplicate qualified shot ID: {qualified}")
                shot_index[qualified] = shot

        object.__setattr__(self, "project_id", project_id)
        object.__setattr__(self, "bundles", ordered)
        object.__setattr__(self, "_segment_index", MappingProxyType(segment_index))
        object.__setattr__(self, "_shot_index", MappingProxyType(shot_index))

    @property
    def segment_index(self) -> Mapping[str, TranscriptSegment]:
        return self._segment_index

    @property
    def shot_index(self) -> Mapping[str, ShotDescriptor]:
        return self._shot_index

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(
            {
                "schema_version": MULTI_SOURCE_MANIFEST_VERSION,
                "project_id": self.project_id,
                "registry_fingerprint": self.registry.fingerprint,
                "bundles": [
                    {
                        "source_id": bundle.source_id,
                        "bundle_fingerprint": bundle.fingerprint,
                    }
                    for bundle in self.bundles
                ],
            }
        )

    def require_segment(self, qualified_id: str) -> TranscriptSegment:
        canonical = _require_qualified_query(qualified_id, "segment")
        segment = self._segment_index.get(canonical)
        if segment is None:
            raise ValueError(f"corpus does not contain qualified segment ID: {canonical}")
        return segment

    def require_shot(self, qualified_id: str) -> ShotDescriptor:
        canonical = _require_qualified_query(qualified_id, "shot")
        shot = self._shot_index.get(canonical)
        if shot is None:
            raise ValueError(f"corpus does not contain qualified shot ID: {canonical}")
        return shot

    def summary(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "source_count": len(self.bundles),
            "sources": [
                {
                    "source_id": bundle.source_id,
                    "segment_count": bundle.segment_count,
                    "shot_count": bundle.shot_count,
                }
                for bundle in self.bundles
            ],
            "qualified_segment_count": len(self._segment_index),
            "qualified_shot_count": len(self._shot_index),
            "registry_fingerprint": self.registry.fingerprint,
            "corpus_fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class MultiSourceManifestEntry:
    source_id: str
    transcript_path: str
    shot_catalog_path: str
    transcript_fingerprint: str
    shot_catalog_fingerprint: str
    bundle_fingerprint: str
    segment_count: int
    shot_count: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_id", validate_source_id(self.source_id))
        object.__setattr__(
            self,
            "transcript_path",
            normalize_portable_source_path(self.transcript_path),
        )
        object.__setattr__(
            self,
            "shot_catalog_path",
            normalize_portable_source_path(self.shot_catalog_path),
        )
        for label in (
            "transcript_fingerprint",
            "shot_catalog_fingerprint",
            "bundle_fingerprint",
        ):
            object.__setattr__(self, label, _sha256(getattr(self, label), label))
        if isinstance(self.segment_count, bool) or not isinstance(self.segment_count, int):
            raise ValueError("segment_count must be an integer")
        if isinstance(self.shot_count, bool) or not isinstance(self.shot_count, int):
            raise ValueError("shot_count must be an integer")
        if self.segment_count < 0:
            raise ValueError("segment_count must not be negative")
        if self.shot_count < 0:
            raise ValueError("shot_count must not be negative")

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceManifestEntry":
        row = _strict_mapping(data, "multi-source manifest source")
        required = {
            "source_id",
            "transcript_path",
            "shot_catalog_path",
            "transcript_fingerprint",
            "shot_catalog_fingerprint",
            "bundle_fingerprint",
            "segment_count",
            "shot_count",
        }
        _require_exact_fields(row, required, "multi-source manifest source")
        for field_name in ("transcript_path", "shot_catalog_path"):
            raw_path = row[field_name]
            normalized = normalize_portable_source_path(raw_path)
            if normalized != raw_path:
                raise ValueError(f"{field_name} must use canonical '/' separators")
        return cls(
            source_id=row["source_id"],
            transcript_path=row["transcript_path"],
            shot_catalog_path=row["shot_catalog_path"],
            transcript_fingerprint=row["transcript_fingerprint"],
            shot_catalog_fingerprint=row["shot_catalog_fingerprint"],
            bundle_fingerprint=row["bundle_fingerprint"],
            segment_count=row["segment_count"],
            shot_count=row["shot_count"],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "transcript_path": self.transcript_path,
            "shot_catalog_path": self.shot_catalog_path,
            "transcript_fingerprint": self.transcript_fingerprint,
            "shot_catalog_fingerprint": self.shot_catalog_fingerprint,
            "bundle_fingerprint": self.bundle_fingerprint,
            "segment_count": self.segment_count,
            "shot_count": self.shot_count,
        }


@dataclass(frozen=True)
class MultiSourceManifest:
    project_id: str
    registry_fingerprint: str
    corpus_fingerprint: str
    sources: tuple[MultiSourceManifestEntry, ...]
    schema_version: str = MULTI_SOURCE_MANIFEST_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != MULTI_SOURCE_MANIFEST_VERSION:
            raise ValueError("unsupported multi-source manifest schema_version")
        object.__setattr__(
            self,
            "project_id",
            validate_source_id(self.project_id, label="project_id"),
        )
        object.__setattr__(
            self,
            "registry_fingerprint",
            _sha256(self.registry_fingerprint, "registry_fingerprint"),
        )
        object.__setattr__(
            self,
            "corpus_fingerprint",
            _sha256(self.corpus_fingerprint, "corpus_fingerprint"),
        )
        if not isinstance(self.sources, (tuple, list)):
            raise ValueError("multi-source manifest sources must be an array")
        sources = tuple(self.sources)
        if not sources:
            raise ValueError("multi-source manifest requires at least one source")
        if not all(isinstance(item, MultiSourceManifestEntry) for item in sources):
            raise ValueError(
                "multi-source manifest sources must contain MultiSourceManifestEntry values"
            )
        source_ids = [item.source_id for item in sources]
        if len(source_ids) != len(set(source_ids)):
            raise ValueError("duplicate source_id values in multi-source manifest")
        ordered = tuple(sorted(sources, key=lambda item: item.source_id))
        path_keys: set[str] = set()
        for item in ordered:
            for artifact_path in (item.transcript_path, item.shot_catalog_path):
                key = portable_source_path_key(artifact_path)
                if key in path_keys:
                    raise ValueError(
                        "duplicate normalized artifact path in multi-source manifest"
                    )
                path_keys.add(key)
        object.__setattr__(self, "sources", ordered)

    @classmethod
    def from_dict(cls, data: Any) -> "MultiSourceManifest":
        row = _strict_mapping(data, "multi-source manifest")
        required = {
            "schema_version",
            "project_id",
            "registry_fingerprint",
            "corpus_fingerprint",
            "sources",
            "fingerprint",
        }
        _require_exact_fields(row, required, "multi-source manifest")
        if row["schema_version"] != MULTI_SOURCE_MANIFEST_VERSION:
            raise ValueError("unsupported multi-source manifest schema_version")
        raw_sources = row["sources"]
        if not isinstance(raw_sources, list):
            raise ValueError("multi-source manifest sources must be an array")
        raw_source_ids = [
            item.get("source_id") if isinstance(item, Mapping) else None
            for item in raw_sources
        ]
        if not all(isinstance(source_id, str) for source_id in raw_source_ids):
            raise ValueError("multi-source manifest source_id values must be strings")
        if raw_source_ids != sorted(raw_source_ids):
            raise ValueError("multi-source manifest sources must be sorted by source_id")
        result = cls(
            schema_version=row["schema_version"],
            project_id=row["project_id"],
            registry_fingerprint=row["registry_fingerprint"],
            corpus_fingerprint=row["corpus_fingerprint"],
            sources=tuple(MultiSourceManifestEntry.from_dict(item) for item in raw_sources),
        )
        declared = _sha256(row["fingerprint"], "fingerprint")
        if declared != result.fingerprint:
            raise ValueError(
                "multi-source manifest fingerprint does not match canonical content"
            )
        return result

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self._identity_payload())

    def to_dict(self) -> dict[str, Any]:
        data = self._identity_payload()
        data["fingerprint"] = self.fingerprint
        return data

    def _identity_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "registry_fingerprint": self.registry_fingerprint,
            "corpus_fingerprint": self.corpus_fingerprint,
            "sources": [item.to_dict() for item in self.sources],
        }


def build_multi_source_corpus(
    registry: SourceRegistry,
    bundles: tuple[SourceDocumentBundle, ...] | list[SourceDocumentBundle],
) -> MultiSourceCorpus:
    if not isinstance(registry, SourceRegistry):
        raise ValueError("registry must be a SourceRegistry")
    return MultiSourceCorpus(
        project_id=registry.project_id,
        registry=registry,
        bundles=tuple(bundles),
    )


def _validate_qualified_id(
    qualified_id: str,
    *,
    expected_source_id: str,
    expected_local_id: str,
    label: str,
) -> None:
    source_id, local_id = parse_namespaced_id(qualified_id)
    if source_id != expected_source_id or local_id != expected_local_id:
        raise ValueError(
            f"qualified {label} ID {qualified_id!r} does not match its source/local identity"
        )
    if make_namespaced_id(source_id, local_id) != qualified_id:
        raise ValueError(f"qualified {label} ID is not canonical: {qualified_id}")


def _require_qualified_query(value: str, label: str) -> str:
    try:
        source_id, local_id = parse_namespaced_id(value)
    except ValueError as exc:
        raise ValueError(f"corpus {label} queries require a qualified namespaced ID") from exc
    return make_namespaced_id(source_id, local_id)


def _strict_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    if not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} keys must be strings")
    return value


def _require_exact_fields(
    row: Mapping[str, Any],
    required: set[str],
    label: str,
) -> None:
    missing = sorted(required - set(row))
    unknown = sorted(set(row) - required)
    if missing:
        raise ValueError(f"{label} is missing required fields: {missing}")
    if unknown:
        raise ValueError(f"{label} contains unsupported fields: {unknown}")


def _sha256(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    digest = value.casefold()
    if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
        raise ValueError(f"{label} must be a 64-character SHA-256 digest")
    return digest
