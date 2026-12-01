from __future__ import annotations

import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from auto_video.multi_source.editing.common import (
    fingerprint,
    load_json,
    write_json_atomic,
)


PIPELINE_AUDIT_FILENAME = "pipeline_audit.json"
PIPELINE_AUDIT_SCHEMA_VERSION = "1.0.0"


def record_stage_started(
    output: Path,
    stage: str,
    *,
    now: datetime | None = None,
) -> None:
    """Best-effort stage timing that is never consulted by production logic."""

    try:
        payload = _load_payload(output)
        attempts = _stage_attempts(payload, stage)
        attempts.append(
            {
                "attempt": len(attempts) + 1,
                "status": "running",
                "started_at": _timestamp(now),
                "finished_at": None,
                "duration_seconds": None,
            }
        )
        _write_payload(output, payload)
    except Exception as exc:  # audit failure must not affect the rendered edit
        _warn(stage, "start", exc)


def record_stage_finished(
    output: Path,
    stage: str,
    *,
    status: str,
    now: datetime | None = None,
) -> None:
    """Close the latest timing attempt without changing a stage fingerprint."""

    try:
        payload = _load_payload(output)
        attempts = _stage_attempts(payload, stage)
        attempt = next(
            (row for row in reversed(attempts) if row.get("status") == "running"),
            None,
        )
        if attempt is None:
            attempt = {
                "attempt": len(attempts) + 1,
                "status": "running",
                "started_at": None,
                "finished_at": None,
                "duration_seconds": None,
            }
            attempts.append(attempt)
        finished_at = _timestamp(now)
        attempt["status"] = status
        attempt["finished_at"] = finished_at
        attempt["duration_seconds"] = _duration(attempt.get("started_at"), finished_at)
        _write_payload(output, payload)
    except Exception as exc:  # audit failure must not affect the rendered edit
        _warn(stage, "finish", exc)


def _load_payload(output: Path) -> dict[str, Any]:
    path = output / PIPELINE_AUDIT_FILENAME
    if not path.is_file():
        return {
            "schema_version": PIPELINE_AUDIT_SCHEMA_VERSION,
            "clock": "utc_wall_clock",
            "stages": {},
        }
    payload = load_json(path)
    if not isinstance(payload, Mapping):
        raise ValueError("pipeline audit payload must be an object")
    if payload.get("schema_version") != PIPELINE_AUDIT_SCHEMA_VERSION:
        raise ValueError("pipeline audit schema version is unsupported")
    declared = payload.get("fingerprint")
    body = {key: value for key, value in payload.items() if key != "fingerprint"}
    if declared is not None and declared != fingerprint(body):
        raise ValueError("pipeline audit fingerprint mismatch")
    stages = payload.get("stages")
    if not isinstance(stages, Mapping):
        raise ValueError("pipeline audit stages must be an object")
    return {
        "schema_version": PIPELINE_AUDIT_SCHEMA_VERSION,
        "clock": "utc_wall_clock",
        "stages": {
            str(key): dict(value)
            for key, value in stages.items()
            if isinstance(value, Mapping)
        },
    }


def _stage_attempts(payload: dict[str, Any], stage: str) -> list[dict[str, Any]]:
    stages = payload.setdefault("stages", {})
    stage_row = stages.setdefault(stage, {"attempts": []})
    attempts = stage_row.setdefault("attempts", [])
    if not isinstance(attempts, list) or any(not isinstance(row, dict) for row in attempts):
        raise ValueError(f"pipeline audit attempts are invalid for stage {stage}")
    return attempts


def _write_payload(output: Path, payload: dict[str, Any]) -> None:
    body = {
        "schema_version": PIPELINE_AUDIT_SCHEMA_VERSION,
        "clock": "utc_wall_clock",
        "stages": payload["stages"],
    }
    write_json_atomic(
        output / PIPELINE_AUDIT_FILENAME,
        {**body, "fingerprint": fingerprint(body)},
    )


def _timestamp(now: datetime | None) -> str:
    value = now or datetime.now(timezone.utc)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


def _duration(started_at: Any, finished_at: str) -> float | None:
    if not isinstance(started_at, str) or not started_at:
        return None
    try:
        started = datetime.fromisoformat(started_at.replace("Z", "+00:00"))
        finished = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    return round(max(0.0, (finished - started).total_seconds()), 6)


def _warn(stage: str, action: str, exc: Exception) -> None:
    try:
        warnings.warn(
            f"pipeline audit could not record stage {stage} {action}: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
    except Warning:
        # Even a process-wide ``-W error`` policy must not turn optional audit
        # telemetry into a production failure.
        return
