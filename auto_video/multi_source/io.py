from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator

from auto_video.audio_intelligence.transcript_schema import Transcript
from auto_video.shot_intelligence.schema import ShotCatalog
from auto_video.source_identity import SourceRegistry
from auto_video.source_identity.paths import normalize_portable_source_path

from .schema import (
    MultiSourceCorpus,
    MultiSourceManifest,
    MultiSourceManifestEntry,
    SourceDocumentBundle,
    build_multi_source_corpus,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REGISTRY_SCHEMA = ROOT / "source_identity" / "source_registry.schema.json"
TRANSCRIPT_SCHEMA = ROOT / "audio_intelligence" / "transcript.schema.json"
SHOT_CATALOG_SCHEMA = ROOT / "shot_intelligence" / "shot_catalog.schema.json"
MULTI_SOURCE_MANIFEST_SCHEMA = (
    Path(__file__).resolve().parent / "multi_source_manifest.schema.json"
)


def load_source_registry(path: Path | str) -> SourceRegistry:
    source_path = Path(path).expanduser().resolve()
    payload = _read_json(source_path, "SourceRegistry")
    _validate_schema(payload, SOURCE_REGISTRY_SCHEMA, "SourceRegistry")
    try:
        return SourceRegistry.from_dict(payload)
    except Exception as exc:
        raise ValueError(f"SourceRegistry runtime validation failed: {exc}") from exc


def load_transcript_artifact(path: Path | str, *, source_id: str) -> Transcript:
    artifact_path = Path(path).expanduser().resolve()
    payload = _read_json(artifact_path, f"source {source_id} Transcript")
    _validate_schema(payload, TRANSCRIPT_SCHEMA, f"source {source_id} Transcript")
    try:
        return Transcript.from_dict(payload)
    except Exception as exc:
        raise ValueError(
            f"source {source_id} Transcript runtime validation failed: {exc}"
        ) from exc


def load_shot_catalog_artifact(path: Path | str, *, source_id: str) -> ShotCatalog:
    artifact_path = Path(path).expanduser().resolve()
    payload = _read_json(artifact_path, f"source {source_id} ShotCatalog")
    _validate_schema(payload, SHOT_CATALOG_SCHEMA, f"source {source_id} ShotCatalog")
    try:
        return ShotCatalog.from_dict(payload)
    except Exception as exc:
        raise ValueError(
            f"source {source_id} ShotCatalog runtime validation failed: {exc}"
        ) from exc


def load_multi_source_manifest(path: Path | str) -> MultiSourceManifest:
    manifest_path = Path(path).expanduser().resolve()
    payload = _read_json(manifest_path, "multi-source manifest")
    _validate_schema(payload, MULTI_SOURCE_MANIFEST_SCHEMA, "multi-source manifest")
    try:
        return MultiSourceManifest.from_dict(payload)
    except Exception as exc:
        raise ValueError(f"multi-source manifest runtime validation failed: {exc}") from exc


def write_source_registry(path: Path | str, registry: SourceRegistry) -> Path:
    if not isinstance(registry, SourceRegistry):
        raise ValueError("registry must be a SourceRegistry")
    payload = registry.to_dict()
    _validate_schema(payload, SOURCE_REGISTRY_SCHEMA, "SourceRegistry")
    return _write_json_atomic(Path(path), payload)


def write_multi_source_manifest(
    path: Path | str,
    manifest: MultiSourceManifest,
) -> Path:
    if not isinstance(manifest, MultiSourceManifest):
        raise ValueError("manifest must be a MultiSourceManifest")
    payload = manifest.to_dict()
    _validate_schema(payload, MULTI_SOURCE_MANIFEST_SCHEMA, "multi-source manifest")
    MultiSourceManifest.from_dict(payload)
    return _write_json_atomic(Path(path), payload)


def build_multi_source_manifest(
    corpus: MultiSourceCorpus,
    artifact_paths: Mapping[
        str,
        tuple[Path | str, Path | str] | list[Path | str],
    ],
    *,
    root: Path | str,
) -> MultiSourceManifest:
    if not isinstance(corpus, MultiSourceCorpus):
        raise ValueError("corpus must be a MultiSourceCorpus")
    if not isinstance(artifact_paths, Mapping):
        raise ValueError("artifact_paths must map source_id to Transcript/Catalog paths")
    root_path = Path(root).expanduser().resolve()
    expected_ids = {bundle.source_id for bundle in corpus.bundles}
    provided_ids = set(artifact_paths)
    if provided_ids != expected_ids:
        missing = sorted(expected_ids - provided_ids)
        extra = sorted(provided_ids - expected_ids)
        raise ValueError(
            f"artifact_paths source coverage mismatch; missing={missing}, extra={extra}"
        )

    entries: list[MultiSourceManifestEntry] = []
    for bundle in corpus.bundles:
        raw_pair = artifact_paths[bundle.source_id]
        if (
            isinstance(raw_pair, (str, bytes))
            or not isinstance(raw_pair, Sequence)
            or len(raw_pair) != 2
        ):
            raise ValueError(
                f"source {bundle.source_id} artifact paths require Transcript and ShotCatalog"
            )
        transcript_path = Path(raw_pair[0]).expanduser().resolve()
        shot_catalog_path = Path(raw_pair[1]).expanduser().resolve()
        portable_transcript = _portable_artifact_path(transcript_path, root_path)
        portable_catalog = _portable_artifact_path(shot_catalog_path, root_path)

        disk_transcript = load_transcript_artifact(
            transcript_path,
            source_id=bundle.source_id,
        )
        disk_catalog = load_shot_catalog_artifact(
            shot_catalog_path,
            source_id=bundle.source_id,
        )
        try:
            disk_bundle = SourceDocumentBundle(
                source_id=bundle.source_id,
                transcript=disk_transcript,
                shot_catalog=disk_catalog,
                registry=corpus.registry,
            )
        except Exception as exc:
            raise ValueError(
                f"source {bundle.source_id} disk bundle validation failed: {exc}"
            ) from exc
        if disk_bundle.fingerprint != bundle.fingerprint:
            raise ValueError(
                f"source {bundle.source_id} disk artifacts do not match corpus bundle"
            )
        entries.append(
            MultiSourceManifestEntry(
                source_id=bundle.source_id,
                transcript_path=portable_transcript,
                shot_catalog_path=portable_catalog,
                transcript_fingerprint=bundle.transcript_fingerprint,
                shot_catalog_fingerprint=bundle.shot_catalog_fingerprint,
                bundle_fingerprint=bundle.fingerprint,
                segment_count=bundle.segment_count,
                shot_count=bundle.shot_count,
            )
        )

    return MultiSourceManifest(
        project_id=corpus.project_id,
        registry_fingerprint=corpus.registry.fingerprint,
        corpus_fingerprint=corpus.fingerprint,
        sources=tuple(entries),
    )


def load_multi_source_corpus(
    manifest_path: Path | str,
    registry_path: Path | str,
) -> MultiSourceCorpus:
    resolved_manifest = Path(manifest_path).expanduser().resolve()
    registry = load_source_registry(registry_path)
    manifest = load_multi_source_manifest(resolved_manifest)
    if manifest.project_id != registry.project_id:
        raise ValueError("manifest project_id does not match SourceRegistry project_id")
    if manifest.registry_fingerprint != registry.fingerprint:
        raise ValueError("manifest registry_fingerprint does not match SourceRegistry")

    root = resolved_manifest.parent
    bundles: list[SourceDocumentBundle] = []
    for entry in manifest.sources:
        transcript_path = _resolve_portable_artifact_path(
            root,
            entry.transcript_path,
            source_id=entry.source_id,
            artifact_type="Transcript",
        )
        catalog_path = _resolve_portable_artifact_path(
            root,
            entry.shot_catalog_path,
            source_id=entry.source_id,
            artifact_type="ShotCatalog",
        )
        transcript = load_transcript_artifact(
            transcript_path,
            source_id=entry.source_id,
        )
        if _artifact_fingerprint(transcript) != entry.transcript_fingerprint:
            raise ValueError(
                f"source {entry.source_id} Transcript fingerprint mismatch"
            )
        catalog = load_shot_catalog_artifact(catalog_path, source_id=entry.source_id)
        if _artifact_fingerprint(catalog) != entry.shot_catalog_fingerprint:
            raise ValueError(
                f"source {entry.source_id} ShotCatalog fingerprint mismatch"
            )
        try:
            bundle = SourceDocumentBundle(
                source_id=entry.source_id,
                transcript=transcript,
                shot_catalog=catalog,
                registry=registry,
            )
        except Exception as exc:
            raise ValueError(
                f"source {entry.source_id} bundle validation failed: {exc}"
            ) from exc
        if bundle.segment_count != entry.segment_count:
            raise ValueError(f"source {entry.source_id} segment_count mismatch")
        if bundle.shot_count != entry.shot_count:
            raise ValueError(f"source {entry.source_id} shot_count mismatch")
        if bundle.fingerprint != entry.bundle_fingerprint:
            raise ValueError(f"source {entry.source_id} bundle fingerprint mismatch")
        bundles.append(bundle)

    corpus = build_multi_source_corpus(registry, bundles)
    if corpus.fingerprint != manifest.corpus_fingerprint:
        raise ValueError("loaded corpus fingerprint does not match manifest")
    return corpus


def _artifact_fingerprint(value: Transcript | ShotCatalog) -> str:
    from auto_video.pipeline.pipeline_state import fingerprint

    return fingerprint(value.to_dict())


def _portable_artifact_path(path: Path, root: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError(
            f"multi-source artifacts must stay below manifest root: {root}"
        ) from exc
    return normalize_portable_source_path(relative)


def _resolve_portable_artifact_path(
    root: Path,
    portable_path: str,
    *,
    source_id: str,
    artifact_type: str,
) -> Path:
    normalized = normalize_portable_source_path(portable_path)
    if normalized != portable_path:
        raise ValueError(
            f"source {source_id} {artifact_type} path is not canonical: {portable_path}"
        )
    candidate = (root / Path(normalized)).resolve()
    try:
        candidate.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"source {source_id} {artifact_type} path escapes manifest root"
        ) from exc
    if not candidate.is_file():
        raise FileNotFoundError(
            f"source {source_id} {artifact_type} artifact is missing: {candidate}"
        )
    return candidate


def _read_json(path: Path, label: str) -> Any:
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not readable JSON: {exc}") from exc


def _validate_schema(payload: Any, schema_path: Path, label: str) -> None:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(payload),
        key=lambda error: tuple(str(item) for item in error.absolute_path),
    )
    if errors:
        location = ".".join(str(item) for item in errors[0].absolute_path) or "<root>"
        raise ValueError(
            f"{label} schema validation failed at {location}: {errors[0].message}"
        )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> Path:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(destination)
    return destination
