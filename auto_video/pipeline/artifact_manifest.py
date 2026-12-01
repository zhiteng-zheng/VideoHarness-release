from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .pipeline_state import fingerprint


ARTIFACT_MANIFEST_VERSION = "1.0.0"
VOLATILE_KEYS = frozenset(
    {
        "generated_at",
        "rendered_at",
        "created_at",
        "updated_at",
        "render_run_dir",
        "command_log",
        "stdout_log",
        "stderr_log",
    }
)


@dataclass(frozen=True)
class ArtifactRecord:
    artifact_id: str
    stage: str
    kind: str
    path: str
    media_type: str
    size: int
    sha256: str
    canonical_sha256: str
    validator: str
    schema_valid: bool

    @classmethod
    def build(
        cls,
        path: Path,
        *,
        root: Path,
        stage: str,
        kind: str,
        validator: str,
        schema_valid: bool,
    ) -> "ArtifactRecord":
        resolved = path.expanduser().resolve()
        workspace = root.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        try:
            relative = resolved.relative_to(workspace).as_posix()
        except ValueError as exc:
            raise ValueError("manifest artifacts must stay inside the run directory") from exc
        exact = sha256_file(resolved)
        canonical = canonical_file_hash(resolved)
        identity = {
            "stage": stage,
            "kind": kind,
            "path": relative,
            "canonical_sha256": canonical,
        }
        return cls(
            artifact_id=f"artifact_{fingerprint(identity)[:16]}",
            stage=stage,
            kind=kind,
            path=relative,
            media_type=(
                "application/json"
                if resolved.suffix.casefold() == ".json"
                else "video/mp4"
                if resolved.suffix.casefold() == ".mp4"
                else "application/octet-stream"
            ),
            size=resolved.stat().st_size,
            sha256=exact,
            canonical_sha256=canonical,
            validator=validator,
            schema_valid=bool(schema_valid),
        )

    @classmethod
    def from_dict(cls, data: Any) -> "ArtifactRecord":
        if not isinstance(data, Mapping):
            raise ValueError("artifact record must be an object")
        result = cls(
            artifact_id=str(data.get("artifact_id") or ""),
            stage=str(data.get("stage") or ""),
            kind=str(data.get("kind") or ""),
            path=str(data.get("path") or ""),
            media_type=str(data.get("media_type") or ""),
            size=int(data.get("size") or 0),
            sha256=str(data.get("sha256") or ""),
            canonical_sha256=str(data.get("canonical_sha256") or ""),
            validator=str(data.get("validator") or ""),
            schema_valid=bool(data.get("schema_valid")),
        )
        result.validate()
        return result

    def validate(self) -> None:
        if not all((self.artifact_id, self.stage, self.kind, self.path, self.validator)):
            raise ValueError("artifact record identity must not be empty")
        if self.size <= 0:
            raise ValueError("artifact record size must be positive")
        for digest in (self.sha256, self.canonical_sha256):
            if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                raise ValueError("artifact hashes must be SHA-256")
        if not self.schema_valid:
            raise ValueError("invalid artifacts cannot be committed to the manifest")

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass(frozen=True)
class ArtifactManifest:
    pipeline_id: str
    source_sha256: str
    artifacts: tuple[ArtifactRecord, ...]
    manifest_id: str = ""
    schema_version: str = ARTIFACT_MANIFEST_VERSION

    @classmethod
    def create(
        cls,
        pipeline_id: str,
        source_sha256: str,
        artifacts: Sequence[ArtifactRecord],
    ) -> "ArtifactManifest":
        ordered = tuple(sorted(artifacts, key=lambda item: (item.stage, item.kind, item.path)))
        identity = {
            "pipeline_id": pipeline_id,
            "source_sha256": source_sha256,
            "artifacts": [
                {
                    "stage": item.stage,
                    "kind": item.kind,
                    "path": item.path,
                    "canonical_sha256": item.canonical_sha256,
                    "validator": item.validator,
                }
                for item in ordered
            ],
        }
        result = cls(
            pipeline_id=pipeline_id,
            source_sha256=source_sha256,
            artifacts=ordered,
            manifest_id=f"manifest_{fingerprint(identity)[:16]}",
        )
        result.validate()
        return result

    @classmethod
    def from_dict(cls, data: Any) -> "ArtifactManifest":
        if not isinstance(data, Mapping) or not isinstance(data.get("artifacts"), list):
            raise ValueError("artifact manifest requires artifacts")
        records = tuple(ArtifactRecord.from_dict(item) for item in data["artifacts"])
        rebuilt = cls.create(
            str(data.get("pipeline_id") or ""),
            str(data.get("source_sha256") or ""),
            records,
        )
        if data.get("schema_version") != ARTIFACT_MANIFEST_VERSION:
            raise ValueError("unsupported artifact manifest schema_version")
        if data.get("manifest_id") != rebuilt.manifest_id:
            raise ValueError("artifact manifest deterministic ID mismatch")
        return rebuilt

    def validate(self) -> None:
        if self.schema_version != ARTIFACT_MANIFEST_VERSION or not self.pipeline_id:
            raise ValueError("invalid artifact manifest identity")
        if len(self.source_sha256) != 64 or not self.artifacts:
            raise ValueError("artifact manifest requires source SHA-256 and artifacts")
        ids = [item.artifact_id for item in self.artifacts]
        paths = [item.path for item in self.artifacts]
        if len(ids) != len(set(ids)) or len(paths) != len(set(paths)):
            raise ValueError("artifact manifest IDs and paths must be unique")
        for item in self.artifacts:
            item.validate()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "manifest_id": self.manifest_id,
            "pipeline_id": self.pipeline_id,
            "source_sha256": self.source_sha256,
            "artifacts": [item.to_dict() for item in self.artifacts],
        }


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_file_hash(path: Path) -> str:
    if path.suffix.casefold() != ".json":
        return sha256_file(path)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if path.name == "pipeline_state.json":
        payload = _canonical_pipeline_state(payload)
    normalized = _strip_volatile(payload)
    return fingerprint(normalized)


def _strip_volatile(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _strip_volatile(item)
            for key, item in value.items()
            if str(key) not in VOLATILE_KEYS
        }
    if isinstance(value, list):
        return [_strip_volatile(item) for item in value]
    return value


def _canonical_pipeline_state(value: Any) -> Any:
    if not isinstance(value, Mapping):
        return value
    payload = json.loads(json.dumps(value, ensure_ascii=False))
    stages = payload.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            if stage.get("status") in {"completed", "skipped"}:
                stage["status"] = "satisfied"
            validation = stage.get("validation")
            if isinstance(validation, dict):
                validation.pop("resume_cache_hit", None)
    return payload
