from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

from auto_video.multi_source import MultiSourceCorpus
from auto_video.multi_source.editing.assignment_schema import (
    MultiSourceAssignmentPlan,
    MultiSourceTimeline,
)
from auto_video.multi_source.editing.common import fingerprint, write_json_atomic
from auto_video.multi_source.editing.routing_schema import BeatSourceRoutingPlan
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.shot_intelligence.render_tools import resolve_executable

from .production_schema import ProductionBeatCandidatePoolSet, ProductionSemanticCandidate


REVIEW_PACKAGE_VERSION = "1.0.0"


def build_review_package(
    output_root: Path | str,
    *,
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    production_pools: ProductionBeatCandidatePoolSet,
    assignment: MultiSourceAssignmentPlan,
    timeline: MultiSourceTimeline,
    corpus: MultiSourceCorpus,
    assignment_audit: dict[str, Any],
    final_video: Path | str | None = None,
    ffmpeg_path: Path | str | None = None,
) -> dict[str, Any]:
    production_pools.validate_context(beats, routing, corpus)
    review_root = Path(output_root).expanduser().resolve() / "review"
    contacts = review_root / "contact_sheets"
    representatives = review_root / "representative_frames"
    contacts.mkdir(parents=True, exist_ok=True)
    representatives.mkdir(parents=True, exist_ok=True)
    clip_by_assignment = {clip.assignment_id: clip for clip in timeline.clips}
    assignment_by_beat = {value.beat_id: value for value in assignment.assignments}
    beat_rows: list[dict[str, Any]] = []
    provenance_rows: list[dict[str, Any]] = []
    for beat in beats.beats:
        route = routing.require_route(beat.beat_id)
        pool = production_pools.require_pool(beat.beat_id)
        beat_assignment = assignment_by_beat[beat.beat_id]
        candidate_by_id = {value.qualified_shot_id: value for value in pool.candidates}
        selected_rows: list[dict[str, Any]] = []
        for item in beat_assignment.items:
            candidate = candidate_by_id[item.qualified_shot_id]
            clip = clip_by_assignment[item.assignment_id]
            selected_rows.append(
                {
                    "assignment_id": item.assignment_id,
                    "clip_id": clip.clip_id,
                    "source_id": item.source_id,
                    "qualified_shot_id": item.qualified_shot_id,
                    "shot_description": candidate.shot_description,
                    "source_start": item.source_start,
                    "source_end": item.source_end,
                    "timeline_start": clip.timeline_in,
                    "timeline_end": clip.timeline_out,
                    "score": candidate.score,
                    "semantic_score": candidate.semantic_score,
                    "narrative_fit": candidate.narrative_fit,
                    "vlm_evidence": candidate.vlm_evidence,
                    "quality_score": candidate.quality_score,
                    "entity_consistency": candidate.entity_consistency,
                    "candidate_rank": candidate.global_rank,
                    "selection_reason": candidate.selection_reason,
                }
            )
            bundle = next(value for value in corpus.bundles if value.source_id == item.source_id)
            provenance_rows.append(
                {
                    "clip_id": clip.clip_id,
                    "timeline_fingerprint": timeline.fingerprint,
                    "assignment_id": item.assignment_id,
                    "assignment_fingerprint": assignment.fingerprint,
                    "candidate_id": candidate.candidate_id,
                    "candidate_pool_fingerprint": pool.fingerprint,
                    "qualified_shot_id": item.qualified_shot_id,
                    "source_catalog_fingerprint": bundle.shot_catalog_fingerprint,
                    "source_id": item.source_id,
                    "source_video_path": corpus.registry.require(item.source_id).source_path,
                    "source_start": item.source_start,
                    "source_end": item.source_end,
                }
            )
        rejected = [
            _candidate_review_row(value)
            for value in pool.rejected_candidates[:3]
        ]
        warnings: list[str] = []
        if pool.insufficient_candidates:
            warnings.append("insufficient_candidates")
        if any(value["entity_consistency"] == "unknown" for value in selected_rows):
            warnings.append("selected_entity_unknown")
        if any(value["timeline_end"] - value["timeline_start"] < 1.5 for value in selected_rows):
            warnings.append("very_short_selected_clip")
        contact_path = contacts / f"{beat.beat_id}_contact_sheet.jpg"
        _write_contact_sheet(contact_path, pool, beat_assignment, corpus)
        beat_rows.append(
            {
                "beat_id": beat.beat_id,
                "narration": beat.text,
                "routing": route.to_dict(),
                "target_duration": beat_assignment.target_duration,
                "selected_clips": selected_rows,
                "top_rejected_alternatives": rejected,
                "rejection_summary": _rejection_summary(pool),
                "qc_warnings": warnings,
                "contact_sheet": contact_path.relative_to(review_root).as_posix(),
            }
        )
    beat_review = {
        "schema_version": REVIEW_PACKAGE_VERSION,
        "project_id": corpus.project_id,
        "timeline_fingerprint": timeline.fingerprint,
        "production_candidate_pool_fingerprint": production_pools.fingerprint,
        "beats": beat_rows,
    }
    beat_review["fingerprint"] = fingerprint(beat_review)
    provenance = {
        "schema_version": REVIEW_PACKAGE_VERSION,
        "project_id": corpus.project_id,
        "corpus_fingerprint": corpus.fingerprint,
        "timeline_fingerprint": timeline.fingerprint,
        "clips": provenance_rows,
    }
    provenance["fingerprint"] = fingerprint(provenance)
    beat_review_path = write_json_atomic(review_root / "beat_review.json", beat_review)
    provenance_path = write_json_atomic(review_root / "provenance_report.json", provenance)
    representative_paths: list[str] = []
    if final_video is not None:
        representative_paths = _extract_representative_frames(
            Path(final_video), representatives, beats, timeline, ffmpeg_path
        )
    summary_path = review_root / "review_summary.md"
    _write_summary(
        summary_path,
        corpus=corpus,
        timeline=timeline,
        beat_rows=beat_rows,
        assignment_audit=assignment_audit,
        representative_paths=representative_paths,
    )
    return {
        "review_root": str(review_root),
        "beat_review": str(beat_review_path),
        "provenance_report": str(provenance_path),
        "contact_sheet_count": len(beat_rows),
        "representative_frame_count": len(representative_paths),
        "representative_frames": representative_paths,
        "review_summary": str(summary_path),
        "fingerprint": fingerprint(
            {
                "beat_review": beat_review["fingerprint"],
                "provenance": provenance["fingerprint"],
                "representative_frames": representative_paths,
            }
        ),
    }


def _candidate_review_row(value: ProductionSemanticCandidate) -> dict[str, Any]:
    return {
        "candidate_id": value.candidate_id,
        "source_id": value.source_id,
        "source_start": value.source_start,
        "source_end": value.source_end,
        "shot_description": value.shot_description,
        "score": value.score,
        "semantic_score": value.semantic_score,
        "narrative_fit": value.narrative_fit,
        "vlm_evidence": value.vlm_evidence,
        "quality_score": value.quality_score,
        "entity_consistency": value.entity_consistency,
        "candidate_status": value.candidate_status,
        "rejection_reasons": list(value.rejection_reasons),
    }


def _rejection_summary(pool) -> dict[str, int]:
    counts: dict[str, int] = {}
    for candidate in pool.rejected_candidates:
        for reason in candidate.rejection_reasons:
            counts[reason] = counts.get(reason, 0) + 1
    return {key: counts[key] for key in sorted(counts)}


def _write_contact_sheet(
    path: Path,
    pool,
    beat_assignment,
    corpus: MultiSourceCorpus,
) -> None:
    selected = {item.qualified_shot_id for item in beat_assignment.items}
    candidates = [
        *[value for value in pool.candidates if value.qualified_shot_id in selected],
        *[value for value in pool.rejected_candidates[:3]],
    ]
    if not candidates:
        canvas = Image.new("RGB", (640, 160), "white")
        ImageDraw.Draw(canvas).text((20, 60), "No eligible or rejected candidates", fill="black")
        canvas.save(path, quality=90)
        return
    tile_width, tile_height, label_height = 320, 180, 70
    columns = min(3, len(candidates))
    rows = (len(candidates) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * tile_width, rows * (tile_height + label_height)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, candidate in enumerate(candidates):
        shot = corpus.require_shot(candidate.qualified_shot_id)
        frame = next((value for value in shot.frames if value.position == "middle"), shot.frames[0])
        frame_path = Path(frame.path).expanduser().resolve()
        if frame_path.is_file():
            with Image.open(frame_path) as source:
                tile = ImageOps.fit(source.convert("RGB"), (tile_width, tile_height))
        else:
            tile = Image.new("RGB", (tile_width, tile_height), "#dddddd")
        x = (index % columns) * tile_width
        y = (index // columns) * (tile_height + label_height)
        canvas.paste(tile, (x, y))
        label = (
            f"{'SELECTED' if candidate.qualified_shot_id in selected else candidate.candidate_status.upper()}\n"
            f"{candidate.source_id} {candidate.source_start:.2f}-{candidate.source_end:.2f}s\n"
            f"score={candidate.score if candidate.score is not None else 'n/a'}"
        )
        draw.multiline_text((x + 6, y + tile_height + 4), label, fill="black", spacing=2)
    canvas.save(path, quality=90, subsampling=0)


def _extract_representative_frames(
    final_video: Path,
    output_dir: Path,
    beats: NarrativeBeatDocument,
    timeline: MultiSourceTimeline,
    ffmpeg_path: Path | str | None,
) -> list[str]:
    source = final_video.expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"final video is missing for review frame extraction: {source}")
    ffmpeg = resolve_executable("ffmpeg", ffmpeg_path)
    if ffmpeg is None:
        raise ValueError("FFmpeg is required for representative frame extraction")
    ranges = timeline.beat_ranges()
    paths: list[str] = []
    for beat in beats.beats:
        start, end = ranges[beat.beat_id]
        timestamp = (start + end) / 2.0
        output = output_dir / f"{beat.beat_id}_representative.jpg"
        command = [
            str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
            "-ss", f"{timestamp:.6f}", "-i", str(source), "-frames:v", "1",
            "-q:v", "2", str(output),
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not output.is_file():
            raise RuntimeError(
                f"representative frame extraction failed for {beat.beat_id}: "
                f"{(result.stderr or result.stdout).strip()[-500:]}"
            )
        paths.append(output.as_posix())
    return paths


def _write_summary(
    path: Path,
    *,
    corpus: MultiSourceCorpus,
    timeline: MultiSourceTimeline,
    beat_rows: list[dict[str, Any]],
    assignment_audit: dict[str, Any],
    representative_paths: list[str],
) -> None:
    durations: dict[str, float] = {
        source.source_id: 0.0 for source in corpus.registry.sources
    }
    for clip in timeline.clips:
        durations[clip.source_id] += clip.timeline_out - clip.timeline_in
    warnings = [
        f"{row['beat_id']}: {', '.join(row['qc_warnings'])}"
        for row in beat_rows if row["qc_warnings"]
    ]
    lines = [
        f"# {corpus.project_id} multi-source review summary",
        "",
        f"- Final timeline duration: {timeline.duration:.3f} seconds",
        f"- Sources used: {', '.join(timeline.source_ids_used)}",
        f"- Shot count: {len(timeline.clips)}",
        f"- Representative frames: {len(representative_paths)}",
        "",
        "## Source usage",
        "",
    ]
    for source_id in sorted(durations):
        percentage = 100.0 * durations[source_id] / timeline.duration if timeline.duration else 0.0
        lines.append(f"- {source_id}: {durations[source_id]:.3f} seconds ({percentage:.1f}%)")
    lines.extend(["", "## Selected shots by beat", ""])
    for row in beat_rows:
        clips = ", ".join(
            f"{value['qualified_shot_id']}@{value['source_start']:.2f}-{value['source_end']:.2f}s"
            for value in row["selected_clips"]
        )
        lines.append(f"- {row['beat_id']}: {clips or 'Unassigned'}")
    lines.extend(["", "## Human review priorities", ""])
    lines.extend(f"- {value}" for value in warnings)
    if not warnings:
        lines.append("- No structured warnings. Human review is still needed for subject identity, shot relevance, and chapter continuity.")
    lines.extend([
        "",
        "## Assignment policy",
        "",
        f"- `{assignment_audit.get('policy', {})}`",
        "",
        "This report summarizes structured results; no LLM was called to author review conclusions.",
    ])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
