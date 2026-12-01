from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping


NOT_AVAILABLE = "not_available"
SOURCE_ARTIFACT_NAMES = (
    "request.json",
    "agent_run_manifest.json",
    "global_story_plan.json",
    "narrative_beats.json",
    "unified_script.json",
    "narration.txt",
    "narration_artifact.json",
    "review/beat_review.json",
    "multi_source_semantic_qc.json",
)


@dataclass(frozen=True)
class ProjectSnapshot:
    project_dir: Path
    folder_id: str
    project_id: str
    brief: str
    language: str
    target_duration_seconds: float
    style: str
    baseline_text: str
    beats: tuple[dict[str, Any], ...]
    chapters: tuple[dict[str, Any], ...]
    request: dict[str, Any]
    story_plan: dict[str, Any]
    narrative_beats: dict[str, Any]
    unified_script: dict[str, Any]
    narration_artifact: dict[str, Any]
    beat_review: dict[str, Any]
    semantic_qc: dict[str, Any]
    source_hashes: dict[str, str]


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    return dict(value) if isinstance(value, Mapping) else {}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes(project_dir: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for relative in SOURCE_ARTIFACT_NAMES:
        path = project_dir / relative
        if path.is_file():
            rows[relative.replace("\\", "/")] = _sha256(path)
    source_evidence = project_dir / "source_evidence"
    if source_evidence.is_dir():
        for path in sorted(source_evidence.glob("*.json")):
            relative = path.relative_to(project_dir).as_posix()
            rows[relative] = _sha256(path)
    return rows


def _text(value: Any) -> str:
    return str(value or "").strip()


def _script_beats(unified_script: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    raw = unified_script.get("beats", ())
    if not isinstance(raw, list):
        return ()
    result: list[dict[str, Any]] = []
    for index, row in enumerate(raw, 1):
        if not isinstance(row, Mapping):
            continue
        text = _text(row.get("text"))
        if not text:
            continue
        item = dict(row)
        item["beat_id"] = _text(row.get("beat_id")) or f"beat_{index:04d}"
        item["text"] = text
        result.append(item)
    return tuple(result)


def beat_text_spans(full_text: str, beats: Iterable[Mapping[str, Any]]) -> tuple[tuple[int, int], ...]:
    """Locate immutable beat text while retaining separators from the stored full text."""

    beat_rows = list(beats)
    starts: list[int] = []
    cursor = 0
    for row in beat_rows:
        value = str(row.get("text") or "")
        start = full_text.find(value, cursor)
        if not value or start < 0 or full_text[cursor:start].strip():
            return ()
        starts.append(start)
        cursor = start + len(value)
    if full_text[cursor:].strip():
        return ()
    spans: list[tuple[int, int]] = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(full_text)
        spans.append((0 if index == 0 else start, end))
    return tuple(spans)


def _candidate_snapshot(project_dir: Path) -> ProjectSnapshot | None:
    request = _load_json(project_dir / "request.json")
    manifest = _load_json(project_dir / "agent_run_manifest.json")
    story_plan = _load_json(project_dir / "global_story_plan.json")
    narrative_beats = _load_json(project_dir / "narrative_beats.json")
    unified_script = _load_json(project_dir / "unified_script.json")
    narration_artifact = _load_json(project_dir / "narration_artifact.json")
    beat_review = _load_json(project_dir / "review" / "beat_review.json")
    semantic_qc = _load_json(project_dir / "multi_source_semantic_qc.json")
    narration_path = project_dir / "narration.txt"
    language = _text(request.get("language"))
    status = _text(manifest.get("status")).lower()
    if language.lower() not in {"zh-cn", "zh"} or status != "completed":
        return None
    if not narration_path.is_file() or not story_plan:
        return None
    beats = _script_beats(unified_script)
    if not beats:
        return None
    baseline_text = narration_path.read_text(encoding="utf-8-sig").strip()
    stored_full_text = _text(unified_script.get("full_text"))
    if (
        not baseline_text
        or baseline_text != stored_full_text
        or not beat_text_spans(stored_full_text, beats)
    ):
        return None
    try:
        target_duration = float(request["target_duration"])
    except (KeyError, TypeError, ValueError):
        return None
    chapters_raw = story_plan.get("chapters", ())
    chapters = tuple(dict(row) for row in chapters_raw if isinstance(row, Mapping))
    if not chapters:
        return None
    return ProjectSnapshot(
        project_dir=project_dir,
        folder_id=project_dir.name,
        project_id=_text(request.get("project_id")) or project_dir.name,
        brief=_text(request.get("instruction")),
        language=language,
        target_duration_seconds=target_duration,
        style=_text(request.get("style")) or NOT_AVAILABLE,
        baseline_text=baseline_text,
        beats=beats,
        chapters=chapters,
        request=request,
        story_plan=story_plan,
        narrative_beats=narrative_beats,
        unified_script=unified_script,
        narration_artifact=narration_artifact,
        beat_review=beat_review,
        semantic_qc=semantic_qc,
        source_hashes=source_hashes(project_dir),
    )


def load_project_snapshot(project_dir: Path) -> ProjectSnapshot:
    snapshot = _candidate_snapshot(project_dir.resolve())
    if snapshot is None:
        raise ValueError(
            f"project is not a completed Chinese narration baseline: {project_dir}"
        )
    return snapshot


def select_project(work_root: Path, project_id: str | None = None) -> ProjectSnapshot:
    work_root = work_root.resolve()
    if not work_root.is_dir():
        raise FileNotFoundError(f"work root does not exist: {work_root}")
    candidates = sorted(
        (path for path in work_root.iterdir() if path.is_dir()),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    )
    requested = _text(project_id)
    for path in candidates:
        if requested and requested not in {path.name}:
            request = _load_json(path / "request.json")
            if requested != _text(request.get("project_id")):
                continue
        snapshot = _candidate_snapshot(path)
        if snapshot is not None:
            return snapshot
    suffix = f" matching {requested!r}" if requested else ""
    raise FileNotFoundError(f"no completed Chinese narration project found{suffix}")


def discover_completed_chinese_projects(work_root: Path) -> tuple[ProjectSnapshot, ...]:
    """Return recoverable projects without mutating or guessing missing fields."""

    resolved = work_root.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"work root does not exist: {resolved}")
    rows: list[ProjectSnapshot] = []
    for path in sorted(
        (candidate for candidate in resolved.iterdir() if candidate.is_dir()),
        key=lambda candidate: candidate.name,
        reverse=True,
    ):
        snapshot = _candidate_snapshot(path)
        if snapshot is not None:
            rows.append(snapshot)
    return tuple(rows)


def normalized_text(value: str) -> str:
    return re.sub(r"\s+", "", value)


def map_beats_to_chapters(snapshot: ProjectSnapshot) -> tuple[dict[str, Any], ...]:
    """Recover ordered chapter membership without inventing missing metadata."""

    remaining = list(snapshot.beats)
    mapped: list[dict[str, Any]] = []
    for index, chapter in enumerate(snapshot.chapters, 1):
        chapter_id = _text(chapter.get("chapter_id")) or f"chapter_{index:02d}"
        objective = _text(chapter.get("objective"))
        target = normalized_text(objective)
        selected: list[dict[str, Any]] = []
        assembled = ""
        while remaining and target:
            candidate = assembled + normalized_text(remaining[0]["text"])
            if not target.startswith(candidate):
                break
            selected.append(remaining.pop(0))
            assembled = candidate
            if assembled == target:
                break
        exact = bool(target) and assembled == target
        mapped.append(
            {
                "chapter_id": chapter_id,
                "title": _text(chapter.get("title")) or NOT_AVAILABLE,
                "objective": objective or NOT_AVAILABLE,
                "beat_ids": [row["beat_id"] for row in selected],
                "mapping_status": "exact_objective_match" if exact else NOT_AVAILABLE,
            }
        )
    if remaining:
        mapped.append(
            {
                "chapter_id": "unmapped",
                "title": NOT_AVAILABLE,
                "objective": NOT_AVAILABLE,
                "beat_ids": [row["beat_id"] for row in remaining],
                "mapping_status": NOT_AVAILABLE,
            }
        )
    return tuple(mapped)


def iter_source_evidence(project_dir: Path) -> Iterable[dict[str, Any]]:
    source_dir = project_dir / "source_evidence"
    if not source_dir.is_dir():
        return ()
    return tuple(_load_json(path) for path in sorted(source_dir.glob("*.json")))
