from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.audio_intelligence.subtitle_schema import SubtitleDocument
from auto_video.multi_source import MultiSourceCorpus
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.shot_intelligence.render_tools import frame_rate, sha256_file

from .assignment_schema import MultiSourceAssignmentPlan, MultiSourceTimeline
from .cadence_qc import SourceCadenceSegment, assess_final_video_cadence
from .common import resolve_project_path
from .media_schema import MultiSourceFinalMediaArtifact, MultiSourceQCReport
from .routing_schema import BeatCandidatePoolSet, BeatSourceRoutingPlan


def build_multi_source_qc_report(
    beats: NarrativeBeatDocument,
    routing: BeatSourceRoutingPlan,
    pools: BeatCandidatePoolSet,
    assignment: MultiSourceAssignmentPlan,
    timeline: MultiSourceTimeline,
    artifact: MultiSourceFinalMediaArtifact,
    subtitles: SubtitleDocument,
    narration: Mapping[str, Any],
    corpus: MultiSourceCorpus,
    *,
    output_root: Path | str,
    project_root: Path | str | None = None,
    ffmpeg_path: Path | str | None = None,
    ffprobe_path: Path | str | None = None,
    authored_visual_effect_ranges: Sequence[tuple[float, float]] = (),
) -> MultiSourceQCReport:
    planned_source_ids = tuple(source.source_id for source in corpus.registry.sources)
    used_source_ids = timeline.source_ids_used
    clip_counts = Counter(clip.source_id for clip in timeline.clips)
    source_durations: dict[str, float] = defaultdict(float)
    for clip in timeline.clips:
        source_durations[clip.source_id] += clip.duration
    source_durations = {key: round(value, 6) for key, value in sorted(source_durations.items())}
    percentages = {
        key: round(value / timeline.duration * 100.0, 6)
        for key, value in source_durations.items()
    }

    exclusive_violations = 0
    forbidden_violations = 0
    candidate_outside_route = 0
    missing_beats = 0
    for beat in beats.beats:
        route = routing.require_route(beat.beat_id)
        beat_clips = [clip for clip in timeline.clips if clip.beat_id == beat.beat_id]
        if not beat_clips:
            missing_beats += 1
        for clip in beat_clips:
            if route.routing_mode == "exclusive" and clip.source_id != route.allowed_source_ids[0]:
                exclusive_violations += 1
            if clip.source_id in route.forbidden_source_ids or clip.source_id not in route.allowed_source_ids:
                forbidden_violations += 1
        for candidate in pools.require_pool(beat.beat_id).candidates:
            if candidate.source_id not in route.allowed_source_ids or candidate.source_id in route.forbidden_source_ids:
                candidate_outside_route += 1

    qualified_failures = 0
    identity_mismatches = 0
    path_mismatches = 0
    out_of_range = 0
    for clip in timeline.clips:
        try:
            shot = corpus.require_shot(clip.qualified_shot_id)
        except (KeyError, ValueError):
            qualified_failures += 1
            continue
        if shot.source_id != clip.source_id or shot.shot_id != clip.shot_id:
            identity_mismatches += 1
        source = corpus.registry.require(clip.source_id)
        if source.source_path != clip.source_path:
            path_mismatches += 1
        if clip.source_in < shot.start_time - 1e-6 or clip.source_out > shot.end_time + 1e-6:
            out_of_range += 1
        if source.duration is not None and clip.source_out > source.duration + 1e-6:
            out_of_range += 1

    exact_duplicates = 0
    overlaps = 0
    for index, left in enumerate(timeline.clips):
        for right in timeline.clips[index + 1:]:
            if left.source_id != right.source_id:
                continue
            if abs(left.source_in - right.source_in) <= 1e-6 and abs(left.source_out - right.source_out) <= 1e-6:
                exact_duplicates += 1
            elif min(left.source_out, right.source_out) - max(left.source_in, right.source_in) > 1e-6:
                overlaps += 1
    reuse = Counter(clip.qualified_shot_id for clip in timeline.clips)

    gaps = 0
    timeline_overlaps = 0
    cursor = 0.0
    for clip in timeline.clips:
        if clip.timeline_in > cursor + 1e-6:
            gaps += 1
        elif clip.timeline_in < cursor - 1e-6:
            timeline_overlaps += 1
        cursor = max(cursor, clip.timeline_out)
    beat_coverage = len({clip.beat_id for clip in timeline.clips})
    assignment_ids = {item.assignment_id for beat in assignment.assignments for item in beat.items}
    clip_assignment_ids = {clip.assignment_id for clip in timeline.clips}
    assignment_coverage_missing = len(assignment_ids - clip_assignment_ids)
    transitions = sum(
        left.source_id != right.source_id
        for left, right in zip(timeline.clips, timeline.clips[1:])
    )

    subtitle_errors = 0
    previous_end = 0.0
    for cue in subtitles.subtitles:
        if cue.start < previous_end - 1e-6 or cue.end <= cue.start or cue.end > timeline.duration + 1e-6:
            subtitle_errors += 1
        previous_end = cue.end
    narration_duration = float(narration.get("duration") or 0.0)
    av_delta = abs(artifact.duration - narration_duration)
    output_path = resolve_project_path(output_root, artifact.output_path)
    artifact_integrity = (
        output_path.is_file()
        and output_path.stat().st_size == artifact.file_size
        and sha256_file(output_path) == artifact.sha256
    )
    if (ffmpeg_path is None) != (ffprobe_path is None):
        raise ValueError("final cadence QC requires both ffmpeg_path and ffprobe_path")
    cadence: dict[str, Any] = {}
    if ffmpeg_path is not None and ffprobe_path is not None:
        cadence = assess_final_video_cadence(
            ffmpeg_path,
            ffprobe_path,
            output_path,
            expected_fps=artifact.fps,
            duration=artifact.duration,
            source_segments=_source_cadence_segments(
                timeline,
                corpus,
                project_root=(project_root if project_root is not None else output_root),
            ),
            authored_visual_effect_ranges=authored_visual_effect_ranges,
        )

    gate_values = {
        "unique_source_count": len(used_source_ids),
        "exclusive_route_violation_count": exclusive_violations,
        "forbidden_source_violation_count": forbidden_violations,
        "missing_beat_assignment_count": missing_beats,
        "identity_mismatch_count": identity_mismatches + qualified_failures + path_mismatches,
        "out_of_range_count": out_of_range,
        "duplicate_exact_interval_count": exact_duplicates,
        "overlapping_source_interval_count": overlaps,
        "timeline_gap_count": gaps,
        "timeline_overlap_count": timeline_overlaps,
        "missing_audio_segment_count": 0,
        "subtitle_timing_error_count": subtitle_errors,
        "decode_success": artifact.decode_success,
        "artifact_integrity": artifact_integrity,
    }
    failures: list[str] = []
    if gate_values["unique_source_count"] < 1:
        failures.append("unique_source_count")
    for name, value in gate_values.items():
        if name == "unique_source_count":
            continue
        if isinstance(value, bool):
            if not value:
                failures.append(name)
        elif value != 0:
            failures.append(name)
    failures.extend(cadence.get("cadence_gate_failures", ()))

    return MultiSourceQCReport(
        project_id=timeline.project_id,
        timeline_fingerprint=timeline.fingerprint,
        final_media_fingerprint=artifact.fingerprint,
        source_usage={
            "planned_source_ids": list(planned_source_ids),
            "actually_used_source_ids": list(used_source_ids),
            "unique_source_count": len(used_source_ids),
            "clip_count_by_source": {key: clip_counts[key] for key in sorted(clip_counts)},
            "duration_by_source": source_durations,
            "percentage_by_source": percentages,
        },
        routing_compliance={
            "exclusive_route_violation_count": exclusive_violations,
            "forbidden_source_violation_count": forbidden_violations,
            "missing_beat_assignment_count": missing_beats,
            "candidate_outside_route_count": candidate_outside_route,
        },
        identity={
            "qualified_shot_resolution_failure_count": qualified_failures,
            "assignment_candidate_identity_mismatch_count": identity_mismatches,
            "timeline_source_path_mismatch_count": path_mismatches,
            "source_interval_out_of_range_count": out_of_range,
        },
        duplicate_use={
            "repeated_exact_source_interval_count": exact_duplicates,
            "overlapping_source_interval_count": overlaps,
            # Reusing a long qualified shot is valid when the allocator assigns
            # disjoint source intervals.  Keep the count as an audit signal;
            # exact duplicates and overlaps above remain hard failures.
            "qualified_shot_reuse": {key: value for key, value in sorted(reuse.items()) if value > 1},
        },
        timeline={
            "total_duration": timeline.duration,
            "gap_count": gaps,
            "overlap_count": timeline_overlaps,
            "beat_count": len(beats.beats),
            "covered_beat_count": beat_coverage,
            "assignment_coverage_missing_count": assignment_coverage_missing,
            "source_transition_count": transitions,
        },
        media={
            "narration_duration": narration_duration,
            "audio_video_duration_delta": round(av_delta, 6),
            "subtitle_cue_count": len(subtitles.subtitles),
            "subtitle_timing_error_count": subtitle_errors,
            "missing_audio_segment_count": 0,
            "video_codec": artifact.video_codec,
            "audio_codec": artifact.audio_codec,
            "decode_success": artifact.decode_success,
            "subtitle_backend": artifact.subtitle_backend,
            "artifact_integrity": artifact_integrity,
            "source_audio_mapped": False,
            **cadence,
        },
        gate_passed=not failures,
        gate_failures=tuple(failures),
    )


def _source_cadence_segments(
    timeline: MultiSourceTimeline,
    corpus: MultiSourceCorpus,
    *,
    project_root: Path | str | None = None,
) -> tuple[SourceCadenceSegment, ...]:
    """Resolve native FPS and exact selected intervals for cadence baselining."""

    source_frame_rates: dict[str, float | None] = {}
    for bundle in corpus.bundles:
        value = frame_rate(bundle.shot_catalog.analysis.get("source_frame_rate"))
        source_frame_rates[bundle.source_id] = value if value > 0.0 else None
    return tuple(
        SourceCadenceSegment(
            source_id=clip.source_id,
            duration=clip.duration,
            source_frame_rate=source_frame_rates.get(clip.source_id),
            source_path=(
                str(resolve_project_path(project_root, clip.source_path))
                if project_root is not None
                else None
            ),
            source_start=(clip.source_in if project_root is not None else None),
            source_end=(clip.source_out if project_root is not None else None),
        )
        for clip in timeline.clips
    )
