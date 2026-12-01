from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable, TypeVar

from jsonschema import Draft202012Validator

from auto_video.multi_source.editing.common import write_json_atomic

from .production_schema import ProductionBeatCandidatePoolSet
from .semantic_qc import MultiSourceSemanticQCReport


T = TypeVar("T")
ROOT = Path(__file__).resolve().parent
PRODUCTION_POOLS_SCHEMA = ROOT / "production_candidate_pools.schema.json"
SEMANTIC_QC_SCHEMA = ROOT / "multi_source_semantic_qc.schema.json"


def load_production_candidate_pools(path: Path | str) -> ProductionBeatCandidatePoolSet:
    return _load(path, ProductionBeatCandidatePoolSet.from_dict, PRODUCTION_POOLS_SCHEMA, "production candidate pools")


def write_production_candidate_pools(
    path: Path | str, value: ProductionBeatCandidatePoolSet
) -> Path:
    return _write(path, value, ProductionBeatCandidatePoolSet.from_dict, PRODUCTION_POOLS_SCHEMA, "production candidate pools")


def materialize_production_candidate_pools_alias(
    source_path: Path | str,
    alias_path: Path | str,
) -> tuple[Path, str]:
    """Expose one validated candidate-pool artifact under a compatible alias.

    The autonomous pipeline historically serialized the same multi-megabyte JSON
    twice as ``beat_candidate_pools.json`` and
    ``production_candidate_pools.json``.  Keep both public paths for consumers,
    but use one filesystem payload whenever hard links are available.  Atomic
    replacement means a later canonical rewrite cannot mutate an audit snapshot.
    """

    source = Path(source_path).expanduser().resolve()
    target = Path(alias_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if source == target:
        raise ValueError("production candidate-pool alias must differ from its source")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        try:
            if os.path.samefile(source, target):
                return target, "reused_hardlink"
        except OSError:
            pass

    partial = target.with_name(f".{target.name}.partial")
    partial.unlink(missing_ok=True)
    method = "hardlink"
    try:
        os.link(source, partial)
    except OSError:
        method = "copy"
        shutil.copy2(source, partial)
    os.replace(partial, target)
    return target, method


def load_semantic_qc(path: Path | str) -> MultiSourceSemanticQCReport:
    return _load(path, MultiSourceSemanticQCReport.from_dict, SEMANTIC_QC_SCHEMA, "multi-source semantic QC")


def write_semantic_qc(path: Path | str, value: MultiSourceSemanticQCReport) -> Path:
    return _write(path, value, MultiSourceSemanticQCReport.from_dict, SEMANTIC_QC_SCHEMA, "multi-source semantic QC")


def _load(path: Path | str, loader: Callable[[Any], T], schema: Path, label: str) -> T:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    payload = json.loads(source.read_text(encoding="utf-8-sig"))
    _validate(payload, schema, label)
    return loader(payload)


def _write(path: Path | str, value: Any, loader: Callable[[Any], T], schema: Path, label: str) -> Path:
    payload = value.to_dict()
    _validate(payload, schema, label)
    loader(payload)
    return write_json_atomic(path, payload)


def _validate(payload: Any, schema_path: Path, label: str) -> None:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    errors = sorted(
        Draft202012Validator(schema).iter_errors(payload),
        key=lambda error: tuple(str(value) for value in error.absolute_path),
    )
    if errors:
        where = ".".join(str(value) for value in errors[0].absolute_path) or "<root>"
        raise ValueError(f"{label} schema validation failed at {where}: {errors[0].message}")
