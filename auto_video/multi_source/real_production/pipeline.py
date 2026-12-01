from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.audio_intelligence.narration_timing import (
    load_validated_narration_beat_durations,
)
from auto_video.multi_source.editing.assignment import build_multi_source_timeline
from auto_video.multi_source.editing.common import fingerprint, load_json, resolve_project_path, write_json_atomic
from auto_video.multi_source.editing.io import (
    load_multi_source_assignment_plan,
    load_multi_source_final_media_artifact,
    load_multi_source_timeline,
    write_artifact,
)
from auto_video.multi_source.editing.foley import (
    FoleyGenerationConfig,
    FoleyProvider,
    finalize_foley_mix_manifest,
    foley_invariants,
    load_or_prepare_foley,
    record_foley_invariants,
)
from auto_video.multi_source.editing.media import (
    MultiSourceMediaRenderer,
    build_narration_aware_multi_source_subtitles,
    validate_external_narration,
    write_production_manifest,
)
from auto_video.multi_source.editing.music_timing import (
    MusicCutAlignmentConfig,
    load_or_align_music_cuts,
    load_or_analyze_music_timing_map,
    load_valid_music_cut_alignment,
    music_alignment_invariants,
)
from auto_video.multi_source.editing.qc import build_multi_source_qc_report
from auto_video.multi_source.editing.routing_schema import BeatSourceRoutingPlan
from auto_video.multi_source.editing.section_transitions import (
    SectionTransitionResolutionError,
    resolve_section_transition_cards,
)
from auto_video.multi_source.editing.slow_motion import load_or_plan_slow_motion
from auto_video.multi_source.io import load_multi_source_corpus
from auto_video.shot_intelligence.narrative_schema import NarrativeBeatDocument
from auto_video.shot_intelligence.render_schema import RenderConfig
from auto_video.shot_intelligence.render_tools import sha256_file, probe_media, video_stream_time_bounds
from auto_video.shot_intelligence.semantic_candidate_ranker import SemanticCandidateRanker

from .assignment import (
    ProductionAssignmentPolicy,
    RequiredSourceUnassignableError,
    build_production_assignment_plan,
    normalize_required_source_ids,
    validate_required_source_assignment,
    validate_unique_qualified_shot_assignment,
)
from .behavior import (
    DEFAULT_PRODUCTION_VISUAL_PROFILE,
    validate_production_visual_profile,
)
from .io import (
    load_production_candidate_pools,
    write_production_candidate_pools,
    write_semantic_qc,
)
from .project import load_real_project_spec, validate_real_project_inputs
from .retrieval import ProductionMultiSourceCandidateRetriever, project_production_pools_for_assignment
from .review import build_review_package
from .semantic_qc import build_semantic_qc_report


ASSIGNMENT_SELECTION_POLICY_VERSION = "semantic-evidence-interval-v3-actual-video-bounds"
_HISTORICAL_ASSIGNMENT_SELECTION_POLICY_VERSIONS = frozenset(
    {"semantic-evidence-interval-v1"}
)

_RETIRED_SOURCE_MOTION_POLICY_FIELDS = frozenset(
    {"motion_safe_source_ranges", "excluded_qualified_shot_ids"}
)
_RETIRED_SOURCE_MOTION_STATE_FIELDS = frozenset(
    {"assignment_motion_audit_fingerprint"}
)


def validate_real_production_build_state_policy(
    state: Mapping[str, Any],
    *,
    expected_visual_profile: str | None = None,
    expected_unique_qualified_shot_required: bool | None = None,
    allow_historical_selection_policy: bool = False,
) -> ProductionAssignmentPolicy:
    """Fail closed on ambiguous or retired assignment-selection state.

    A build checkpoint must bind the selection-policy version and the visual
    profile twice: once at the state level and once in the serialized
    assignment policy.  Requiring both declarations prevents a legacy policy's
    compatibility default from silently deciding which selector is used.

    Standalone render/QC callers accept either supported profile and either
    persisted shot-ownership policy when their declarations are internally
    valid.  Autonomous resume supplies its configured defaults as expectations
    so a checkpoint from an A/B profile or the legacy disjoint-interval reuse
    policy cannot be migrated or reused by the default production path.
    """

    if not isinstance(state, Mapping):
        raise TypeError("real production build state must be an object")
    declared_selection_policy = state.get("assignment_selection_policy_version")
    accepted_selection_policies = {ASSIGNMENT_SELECTION_POLICY_VERSION}
    if allow_historical_selection_policy:
        accepted_selection_policies.update(
            _HISTORICAL_ASSIGNMENT_SELECTION_POLICY_VERSIONS
        )
    if declared_selection_policy not in accepted_selection_policies:
        raise ValueError(
            "real production build state assignment selection policy version mismatch"
        )
    retired_state = sorted(_RETIRED_SOURCE_MOTION_STATE_FIELDS.intersection(state))
    if retired_state:
        raise ValueError(
            "real production build state uses retired source-motion state fields: "
            + ", ".join(retired_state)
        )
    policy_data = state.get("assignment_policy")
    if not isinstance(policy_data, Mapping):
        raise ValueError("real production build state lacks assignment policy")
    retired_policy = sorted(
        _RETIRED_SOURCE_MOTION_POLICY_FIELDS.intersection(policy_data)
    )
    if retired_policy:
        raise ValueError(
            "real production build state uses retired source-motion policy fields: "
            + ", ".join(retired_policy)
        )
    if "visual_profile" not in policy_data:
        raise ValueError(
            "real production build state assignment policy lacks explicit visual profile"
        )
    if "visual_profile" not in state:
        raise ValueError("real production build state lacks explicit visual profile")
    state_profile = validate_production_visual_profile(state["visual_profile"])
    policy = ProductionAssignmentPolicy.from_mapping(policy_data)
    if policy.visual_profile != state_profile:
        raise ValueError(
            "real production build state visual profile differs from assignment policy"
        )
    if expected_visual_profile is not None:
        expected = validate_production_visual_profile(expected_visual_profile)
        if state_profile != expected:
            raise ValueError(
                "real production build state visual profile differs from expected profile"
            )
    if expected_unique_qualified_shot_required is not None:
        if not isinstance(expected_unique_qualified_shot_required, bool):
            raise TypeError(
                "expected unique qualified shot policy must be boolean"
            )
        if (
            policy.unique_qualified_shot_required
            is not expected_unique_qualified_shot_required
        ):
            raise ValueError(
                "real production build state unique qualified shot policy "
                "differs from expected policy"
            )
    return policy


def build_real_multi_source_project(
    project_spec_path: Path | str,
    output_root: Path | str,
    *,
    rankers: Mapping[str, SemanticCandidateRanker],
    ffprobe_path: Path | str,
    candidates_per_beat: int = 10,
    refresh_beat_ids: set[str] | None = None,
    allow_unaffected_backend_migration: bool = False,
    assignment_policy: ProductionAssignmentPolicy | None = None,
    required_source_ids: Sequence[str] | None = None,
    require_live_backends: bool = True,
) -> dict[str, Any]:
    spec_path = Path(project_spec_path).expanduser().resolve()
    project_root = spec_path.parent
    output = Path(output_root).expanduser().resolve()
    spec = load_real_project_spec(spec_path)
    inputs = validate_real_project_inputs(
        spec, project_root=project_root, ffprobe_path=ffprobe_path
    )
    corpus = load_multi_source_corpus(
        output / "multi_source_manifest.json", output / "source_registry.json"
    )
    beats = NarrativeBeatDocument.from_dict(load_json(resolve_project_path(project_root, spec.beats_path)))
    routing = BeatSourceRoutingPlan.from_dict(load_json(resolve_project_path(project_root, spec.routing_plan_path)))
    routing.validate_context(beats, corpus)
    active_policy = assignment_policy or ProductionAssignmentPolicy()
    if require_live_backends:
        active_policy = replace(active_policy, source_video_bounds={
            source.source_id: video_stream_time_bounds(probe_media(
                Path(ffprobe_path), resolve_project_path(project_root, source.video_path)))
            for source in spec.sources})
    active_policy.validate()
    beats_output_path = write_json_atomic(output / spec.beats_path, beats.to_dict())
    routing_output_path = write_json_atomic(
        output / spec.routing_plan_path, routing.to_dict()
    )
    narration = validate_external_narration(
        resolve_project_path(project_root, spec.narration_audio_path),
        ffprobe_path=ffprobe_path,
    )
    narration_path = resolve_project_path(project_root, spec.narration_audio_path)
    beat_timing_path = output / (
        "visual_beat_timing.json"
        if Path(spec.beats_path).name == "visual_beats.json"
        else "narration_beat_timing.json"
    )
    narration_beat_durations = (
        load_validated_narration_beat_durations(
            beat_timing_path,
            beats,
            narration_path,
            expected_audio_duration=float(narration["duration"]),
        )
        if beat_timing_path.is_file()
        else None
    )
    beat_timing_payload = (
        load_json(beat_timing_path) if narration_beat_durations is not None else None
    )
    narration_boundary_audit = (
        tuple(dict(value) for value in beat_timing_payload.get("boundary_audit", ()))
        if isinstance(beat_timing_payload, Mapping)
        and isinstance(beat_timing_payload.get("boundary_audit"), list)
        else None
    )
    retriever = ProductionMultiSourceCandidateRetriever(
        corpus,
        beats,
        routing,
        rankers=rankers,
        source_display_names={value.source_id: value.display_name for value in spec.sources},
        user_instruction=f"Produce an evidence-grounded documentary edit for: {spec.title}",
        visual_profile=active_policy.visual_profile,
        minimum_clip_duration=active_policy.minimum_clip_duration,
        transition_buffer_seconds=active_policy.transition_buffer_seconds,
        require_live_backends=require_live_backends,
    )
    first_config = next(iter(rankers.values())).config
    thresholds = {
        "minimum_narrative_fit": first_config.minimum_narrative_fit,
        "minimum_vlm_evidence": first_config.minimum_vlm_evidence,
        "minimum_quality_score": first_config.minimum_quality_score,
    }
    for source_id, ranker in rankers.items():
        current = {
            "minimum_narrative_fit": ranker.config.minimum_narrative_fit,
            "minimum_vlm_evidence": ranker.config.minimum_vlm_evidence,
            "minimum_quality_score": ranker.config.minimum_quality_score,
        }
        if current != thresholds:
            raise ValueError(f"source {source_id} production policy thresholds differ")
    pools_path = output / "beat_candidate_pools.json"
    reusable_pools = None
    if pools_path.is_file():
        try:
            reusable_pools = load_production_candidate_pools(pools_path)
        except (OSError, TypeError, ValueError):
            reusable_pools = None
    production_pools = retriever.build(
        candidates_per_beat=candidates_per_beat,
        reusable_pools=reusable_pools,
        refresh_beat_ids=refresh_beat_ids,
        allow_unaffected_backend_migration=allow_unaffected_backend_migration,
    )
    if (
        allow_unaffected_backend_migration
        and reusable_pools is not None
        and reusable_pools.production_backend_fingerprint
        != retriever.backend_fingerprint
    ):
        migration_audit = {
            "schema_version": "1.0.0",
            "policy": "monotonic-routing-recall-targeted-pool-migration-v1",
            "prior_backend_fingerprint": (
                reusable_pools.production_backend_fingerprint
            ),
            "current_backend_fingerprint": retriever.backend_fingerprint,
            "visual_profile": active_policy.visual_profile,
            "refreshed_beat_ids": sorted(refresh_beat_ids or ()),
            "unrefreshed_pools_reused": True,
            "acceptance_gates_changed": False,
        }
        migration_audit["fingerprint"] = fingerprint(migration_audit)
        write_json_atomic(
            output / "candidate_pool_backend_migration.json",
            migration_audit,
        )
    write_production_candidate_pools(pools_path, production_pools)
    assignment_pools = project_production_pools_for_assignment(
        production_pools, beats, routing, corpus
    )
    # Candidate selection is intentionally based on semantic/evidence gates and
    # the source intervals declared by the analyzed shot catalog.  Decoded
    # freeze/motion heuristics are not reliable editorial signals: a legitimate
    # menu, map, turn-based game, or held establishing shot can be nearly static.
    # Final-render cadence diagnostics remain independent downstream QC.
    required_sources = normalize_required_source_ids(required_source_ids)
    required_source_report_path = output / "required_source_assignment.json"
    try:
        assignment, assignment_audit = build_production_assignment_plan(
            beats,
            routing,
            production_pools,
            assignment_pools,
            corpus,
            narration_duration=float(narration["duration"]),
            narration_fingerprint=str(narration["sha256"]),
            narration_beat_durations=narration_beat_durations,
            narration_boundary_audit=narration_boundary_audit,
            policy=active_policy,
            required_source_ids=required_sources,
        )
    except RequiredSourceUnassignableError as exc:
        write_json_atomic(required_source_report_path, exc.required_source_report)
        raise
    required_source_report = assignment_audit["required_source_assignment"]
    if not isinstance(required_source_report, Mapping):
        raise ValueError("assignment audit lacks required-source coverage report")
    write_json_atomic(required_source_report_path, required_source_report)
    assignment_path = output / "multi_source_assignment.json"
    write_artifact(assignment_path, assignment)
    timeline = build_multi_source_timeline(
        beats, routing, assignment_pools, assignment, corpus
    )
    timeline_path = output / "multi_source_timeline.json"
    write_artifact(timeline_path, timeline)
    assignment_audit["fingerprint"] = fingerprint(assignment_audit)
    review_root = output / "review"
    review_root.mkdir(parents=True, exist_ok=True)
    write_json_atomic(review_root / "assignment_audit.json", assignment_audit)
    review = build_review_package(
        output,
        beats=beats,
        routing=routing,
        production_pools=production_pools,
        assignment=assignment,
        timeline=timeline,
        corpus=corpus,
        assignment_audit=assignment_audit,
    )
    state = {
        "schema_version": "1.0.0",
        "project_fingerprint": spec.fingerprint,
        "corpus_fingerprint": corpus.fingerprint,
        "narrative_beats_fingerprint": routing.narrative_beats_fingerprint,
        "routing_plan_fingerprint": routing.fingerprint,
        "production_candidate_pool_fingerprint": production_pools.fingerprint,
        "assignment_pool_fingerprint": assignment_pools.fingerprint,
        "assignment_fingerprint": assignment.fingerprint,
        "timeline_fingerprint": timeline.fingerprint,
        "narration_sha256": narration["sha256"],
        "narration_beat_timing_fingerprint": (
            str(load_json(beat_timing_path)["fingerprint"])
            if narration_beat_durations is not None
            else None
        ),
        "retrieval_thresholds": thresholds,
        "visual_profile": active_policy.visual_profile,
        "assignment_policy": active_policy.to_dict(),
        "assignment_selection_policy_version": ASSIGNMENT_SELECTION_POLICY_VERSION,
        "required_source_ids": list(required_sources),
        "required_source_assignment_fingerprint": required_source_report[
            "fingerprint"
        ],
    }
    state["fingerprint"] = fingerprint(state)
    state_path = write_json_atomic(output / "real_production_build_state.json", state)
    return {
        "project_id": spec.project_id,
        "inputs": inputs,
        "corpus_fingerprint": corpus.fingerprint,
        "narrative_beats_path": str(beats_output_path),
        "routing_plan_path": str(routing_output_path),
        "production_candidate_pool_path": str(pools_path),
        "production_candidate_pool_fingerprint": production_pools.fingerprint,
        "visual_profile": active_policy.visual_profile,
        "accepted_candidate_count": sum(len(value.accepted_candidates) for value in production_pools.pools),
        "rejected_candidate_count": sum(len(value.rejected_candidates) for value in production_pools.pools),
        "assignment_path": str(assignment_path),
        "selected_clip_count": sum(len(value.items) for value in assignment.assignments),
        "timeline_path": str(timeline_path),
        "timeline_duration": timeline.duration,
        "source_ids_used": list(timeline.source_ids_used),
        "required_source_assignment_path": str(required_source_report_path),
        "review": review,
        "build_state": str(state_path),
    }


def _load_spoken_subtitle_beats(
    output: Path,
    assignment_beats: NarrativeBeatDocument,
) -> NarrativeBeatDocument:
    """Keep the spoken and visual contracts separate after atomic projection."""

    narration_beats_path = output / "narrative_beats.json"
    if not narration_beats_path.is_file():
        return assignment_beats
    spoken = NarrativeBeatDocument.from_dict(load_json(narration_beats_path))
    spoken_ids = {beat.beat_id for beat in spoken.beats}
    parent_ids = {
        str(beat.to_dict().get("narration_unit_id") or beat.beat_id)
        for beat in assignment_beats.beats
    }
    if not parent_ids.issubset(spoken_ids):
        raise ValueError(
            "visual beat subtitle projection references an unknown narration unit"
        )
    return spoken


def _qualified_timeline_bounds(
    timeline,
    production_pools,
    corpus,
) -> dict[str, tuple[float, float]]:
    """Resolve the already-qualified source window for every assigned shot."""

    result: dict[str, tuple[float, float]] = {}
    for clip in timeline.clips:
        shot = corpus.require_shot(clip.qualified_shot_id)
        candidates = [
            candidate
            for candidate in production_pools.require_pool(clip.beat_id).candidates
            if candidate.qualified_shot_id == clip.qualified_shot_id
            and candidate.source_start <= clip.source_in + 1e-6
            and candidate.source_end >= clip.source_out - 1e-6
        ]
        if len(candidates) != 1:
            raise ValueError(
                "assigned qualified shot lacks one containing production candidate: "
                + clip.qualified_shot_id
            )
        candidate = candidates[0]
        lower = max(float(shot.start_time), float(candidate.source_start))
        upper = min(float(shot.end_time), float(candidate.source_end))
        if lower > clip.source_in + 1e-6 or upper < clip.source_out - 1e-6:
            raise ValueError(
                "assigned source interval lies outside its qualified source window: "
                + clip.qualified_shot_id
            )
        existing = result.get(clip.qualified_shot_id)
        if existing is not None and (
            abs(existing[0] - lower) > 1e-6
            or abs(existing[1] - upper) > 1e-6
        ):
            raise ValueError(
                "qualified shot has inconsistent source windows across assigned beats: "
                + clip.qualified_shot_id
            )
        result[clip.qualified_shot_id] = (lower, upper)
    return result


def _major_transition_visual_beat_ids(
    plan: Mapping[str, Any] | None,
) -> tuple[str, ...]:
    if plan is None:
        return ()
    selection = plan.get("selection")
    transitions = selection.get("transitions") if isinstance(selection, Mapping) else None
    if not isinstance(transitions, list):
        return ()
    return tuple(
        str(row.get("incoming_visual_beat_id") or "")
        for row in transitions
        if isinstance(row, Mapping) and row.get("incoming_visual_beat_id")
    )


def _music_alignment_immutable_hashes(
    output: Path,
    *,
    assignment_fingerprint: str,
    subtitle_fingerprint: str,
) -> dict[str, str]:
    hashes = {
        "global_assignment_fingerprint": assignment_fingerprint,
        "subtitle_document_fingerprint": subtitle_fingerprint,
    }
    for name in (
        "narration.wav",
        "narration_artifact.json",
        "narration_beat_timing.json",
        "unified_script.json",
        "narrative_beats.json",
        "visual_beats.json",
    ):
        path = output / name
        if path.is_file():
            hashes[name] = sha256_file(path)
    return hashes


def build_music_alignment_context(
    output: Path,
    *,
    base_timeline,
    beats: NarrativeBeatDocument,
    production_pools,
    corpus,
    policy: ProductionAssignmentPolicy,
    assignment_fingerprint: str,
    subtitle_fingerprint: str,
    section_transition_plan: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build the deterministic inputs shared by render and resume validation."""

    return {
        "qualified_bounds": _qualified_timeline_bounds(
            base_timeline,
            production_pools,
            corpus,
        ),
        "minimum_clip_duration": policy.minimum_clip_duration,
        "narration_unit_by_beat": {
            beat.beat_id: str(beat.narration_unit_id or beat.beat_id)
            for beat in beats.beats
        },
        "major_transition_beat_ids": _major_transition_visual_beat_ids(
            section_transition_plan
        ),
        "immutable_hashes": _music_alignment_immutable_hashes(
            output,
            assignment_fingerprint=assignment_fingerprint,
            subtitle_fingerprint=subtitle_fingerprint,
        ),
    }


def render_real_multi_source_project(
    project_spec_path: Path | str,
    output_root: Path | str,
    *,
    ffmpeg_path: Path | str,
    ffprobe_path: Path | str,
    render_config: Mapping[str, Any] | RenderConfig | None = None,
    allow_drawtext_fallback: bool = False,
    required_source_ids: Sequence[str] | None = None,
    section_transition_plan: Mapping[str, Any] | None = None,
    background_music_plan: Mapping[str, Any] | None = None,
    music_cut_alignment_config: MusicCutAlignmentConfig | None = None,
    foley_enabled: bool = False,
    foley_planning_provider: Any | None = None,
    foley_instruction: str = "",
    foley_language: str = "",
    foley_style: str = "",
    foley_generation_config: FoleyGenerationConfig | None = None,
    foley_provider: FoleyProvider | None = None,
    slow_motion_enabled: bool = False,
    slow_motion_planning_provider: Any | None = None,
    slow_motion_instruction: str = "",
    slow_motion_language: str = "",
    slow_motion_style: str = "",
) -> dict[str, Any]:
    spec_path = Path(project_spec_path).expanduser().resolve()
    project_root = spec_path.parent
    output = Path(output_root).expanduser().resolve()
    spec = load_real_project_spec(spec_path)
    validate_real_project_inputs(spec, project_root=project_root, ffprobe_path=ffprobe_path)
    corpus = load_multi_source_corpus(output / "multi_source_manifest.json", output / "source_registry.json")
    beats = NarrativeBeatDocument.from_dict(load_json(resolve_project_path(project_root, spec.beats_path)))
    routing = BeatSourceRoutingPlan.from_dict(load_json(resolve_project_path(project_root, spec.routing_plan_path)))
    routing.validate_context(beats, corpus)
    production_pools = load_production_candidate_pools(output / "beat_candidate_pools.json")
    assignment_pools = project_production_pools_for_assignment(production_pools, beats, routing, corpus)
    assignment = load_multi_source_assignment_plan(output / "multi_source_assignment.json")
    assignment.validate_context(beats, routing, assignment_pools, corpus)
    timeline = load_multi_source_timeline(output / "multi_source_timeline.json")
    timeline.validate_context(beats, routing, assignment_pools, assignment, corpus)
    state = _load_fingerprinted_json(output / "real_production_build_state.json", "real production build state")
    if state.get("timeline_fingerprint") != timeline.fingerprint:
        raise ValueError("real production build state Timeline fingerprint mismatch")
    policy = validate_real_production_build_state_policy(state)
    validate_unique_qualified_shot_assignment(
        assignment,
        policy,
        phase="pre_render",
    )
    state_required_sources = normalize_required_source_ids(
        state.get("required_source_ids", ())
    )
    required_sources = normalize_required_source_ids(
        state_required_sources
        if required_source_ids is None
        else required_source_ids
    )
    if required_source_ids is not None and required_sources != state_required_sources:
        raise ValueError("render required source contract differs from build state")
    try:
        validate_required_source_assignment(
            assignment,
            required_sources,
            corpus=corpus,
            assignment_pools=assignment_pools,
            policy=policy,
            phase="pre_render",
        )
    except RequiredSourceUnassignableError as exc:
        write_json_atomic(
            output / "required_source_assignment.json",
            exc.required_source_report,
        )
        raise
    narration_path = resolve_project_path(project_root, spec.narration_audio_path)
    narration = validate_external_narration(narration_path, ffprobe_path=ffprobe_path)
    subtitle_beats = _load_spoken_subtitle_beats(output, beats)
    subtitles = build_narration_aware_multi_source_subtitles(
        subtitle_beats, timeline, narration_path
    )
    base_timeline = timeline
    music_timing_map: dict[str, Any] | None = None
    music_cut_alignment: dict[str, Any] | None = None
    if background_music_plan is not None:
        music_timing_map = load_or_analyze_music_timing_map(
            output,
            background_music_plan,
            ffmpeg_path=ffmpeg_path,
            resume=True,
        )
        alignment_context = build_music_alignment_context(
            output,
            base_timeline=base_timeline,
            beats=beats,
            production_pools=production_pools,
            corpus=corpus,
            policy=policy,
            assignment_fingerprint=assignment.fingerprint,
            subtitle_fingerprint=fingerprint(subtitles.to_dict()),
            section_transition_plan=section_transition_plan,
        )
        timeline, music_cut_alignment = load_or_align_music_cuts(
            output,
            base_timeline,
            music_timing_map,
            background_music_plan,
            **alignment_context,
            resume=True,
            config=music_cut_alignment_config,
        )
    slow_motion_plan: dict[str, Any] | None = None
    if slow_motion_enabled:
        if slow_motion_planning_provider is None:
            raise ValueError("enabled slow motion requires a planning provider")
        slow_motion_plan = load_or_plan_slow_motion(
            output,
            timeline=timeline,
            corpus=corpus,
            beats=beats,
            planning_provider=slow_motion_planning_provider,
            instruction=slow_motion_instruction,
            language=slow_motion_language,
            style=slow_motion_style,
            resume=True,
        )
    try:
        resolved_transition_cards = resolve_section_transition_cards(
            section_transition_plan,
            beats,
            timeline,
            subtitles=subtitles,
        )
    except (TypeError, ValueError) as exc:
        raise SectionTransitionResolutionError(str(exc)) from exc
    foley_bundle: dict[str, Any] | None = None
    foley_mix: dict[str, Any] | None = None
    if foley_enabled:
        if foley_planning_provider is None:
            raise ValueError("enabled Foley requires a planning provider")
        immutable_timeline = timeline
        narration_sha256 = sha256_file(narration_path)
        subtitle_fingerprint = fingerprint(subtitles.to_dict())
        music_fingerprint = (
            str(background_music_plan["fingerprint"])
            if background_music_plan is not None
            else None
        )
        foley_bundle = load_or_prepare_foley(
            output,
            timeline=timeline,
            corpus=corpus,
            beats=beats,
            planning_provider=foley_planning_provider,
            instruction=foley_instruction,
            language=foley_language,
            style=foley_style,
            ffmpeg_path=ffmpeg_path,
            ffprobe_path=ffprobe_path,
            config=foley_generation_config,
            provider=foley_provider,
            resume=True,
        )
        invariants = foley_invariants(
            before_timeline=immutable_timeline,
            after_timeline=timeline,
            narration_sha256_before=narration_sha256,
            narration_sha256_after=sha256_file(narration_path),
            subtitle_fingerprint_before=subtitle_fingerprint,
            subtitle_fingerprint_after=fingerprint(subtitles.to_dict()),
            background_music_fingerprint_before=music_fingerprint,
            background_music_fingerprint_after=(
                str(background_music_plan["fingerprint"])
                if background_music_plan is not None
                else None
            ),
        )
        foley_mix = record_foley_invariants(
            output / "foley_mix_manifest.json", invariants
        )
    renderer = MultiSourceMediaRenderer(
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        allow_drawtext_fallback=allow_drawtext_fallback,
    )
    active_render_config = RenderConfig.from_dict(render_config)
    artifact = renderer.render(
        timeline,
        narration_path,
        subtitles,
        output,
        project_root=project_root,
        render_config=active_render_config,
        section_transition_cards=resolved_transition_cards,
        background_music=background_music_plan,
        foley_mix=foley_mix,
        slow_motion_plan=slow_motion_plan,
    )
    write_artifact(output / "media_production" / "final_media_artifact.json", artifact)
    if foley_mix is not None and foley_mix.get("foley_track") is not None:
        foley_mix = finalize_foley_mix_manifest(
            output / "foley_mix_manifest.json",
            final_media_path=output / artifact.output_path,
            ffmpeg_path=ffmpeg_path,
        )
    write_production_manifest(
        output / "media_production" / "production_manifest.json",
        artifact=artifact,
        render_config=active_render_config,
        narration=narration,
        section_transition_plan_fingerprint=(
            str(section_transition_plan["fingerprint"])
            if section_transition_plan is not None
            else None
        ),
        background_music_plan_fingerprint=(
            str(background_music_plan["fingerprint"])
            if background_music_plan is not None
            else None
        ),
        base_timeline_fingerprint=(
            base_timeline.fingerprint
            if music_cut_alignment is not None
            else None
        ),
        music_timing_map_fingerprint=(
            str(music_timing_map["fingerprint"])
            if music_timing_map is not None
            else None
        ),
        music_cut_alignment_fingerprint=(
            str(music_cut_alignment["fingerprint"])
            if music_cut_alignment is not None
            else None
        ),
        foley_plan_fingerprint=(
            str(foley_bundle["plan"]["fingerprint"])
            if foley_bundle is not None
            else None
        ),
        foley_generation_manifest_fingerprint=(
            str(foley_bundle["generation"]["fingerprint"])
            if foley_bundle is not None
            else None
        ),
        foley_mix_manifest_fingerprint=(
            str(foley_mix["fingerprint"])
            if foley_mix is not None
            else None
        ),
        slow_motion_plan_fingerprint=(
            str(slow_motion_plan["fingerprint"])
            if slow_motion_plan is not None
            else None
        ),
    )
    technical_qc = build_multi_source_qc_report(
        beats,
        routing,
        assignment_pools,
        assignment,
        timeline,
        artifact,
        subtitles,
        narration,
        corpus,
        output_root=output,
        project_root=project_root,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        authored_visual_effect_ranges=tuple(
            (float(card["start"]), float(card["end"]))
            for card in (
                resolved_transition_cards.get("cards", ())
                if resolved_transition_cards is not None
                else ()
            )
        ),
    )
    write_artifact(output / "multi_source_qc_report.json", technical_qc)
    thresholds = state.get("retrieval_thresholds")
    if not isinstance(thresholds, Mapping):
        raise ValueError("real production build state lacks retrieval thresholds")
    semantic_qc = build_semantic_qc_report(
        beats,
        routing,
        production_pools,
        assignment,
        timeline,
        corpus,
        artifact,
        technical_qc,
        policy=policy,
        minimum_narrative_fit=float(thresholds["minimum_narrative_fit"]),
        minimum_vlm_evidence=float(thresholds["minimum_vlm_evidence"]),
        minimum_quality_score=float(thresholds["minimum_quality_score"]),
    )
    semantic_qc_path = write_semantic_qc(output / "multi_source_semantic_qc.json", semantic_qc)
    assignment_audit = _load_fingerprinted_json(output / "review" / "assignment_audit.json", "assignment audit")
    final_path = resolve_project_path(output, artifact.output_path)
    review = build_review_package(
        output,
        beats=beats,
        routing=routing,
        production_pools=production_pools,
        assignment=assignment,
        timeline=timeline,
        corpus=corpus,
        assignment_audit=dict(assignment_audit),
        final_video=final_path,
        ffmpeg_path=ffmpeg_path,
    )
    return {
        "project_id": spec.project_id,
        "final_media_path": str(final_path),
        "final_media_fingerprint": artifact.fingerprint,
        "duration": artifact.duration,
        "video_codec": artifact.video_codec,
        "audio_codec": artifact.audio_codec,
        "source_ids_used": list(timeline.source_ids_used),
        "source_transition_count": technical_qc.timeline["source_transition_count"],
        "technical_qc_path": str(output / "multi_source_qc_report.json"),
        "technical_gate_passed": technical_qc.gate_passed,
        "semantic_qc_path": str(semantic_qc_path),
        "semantic_gate_passed": semantic_qc.gate_passed,
        "section_transition_card_count": (
            len(resolved_transition_cards["cards"])
            if resolved_transition_cards is not None
            else 0
        ),
        "background_music_enabled": background_music_plan is not None,
        "foley_enabled": foley_enabled,
        "foley_event_count": (
            int(foley_bundle["generation"]["generated_count"])
            if foley_bundle is not None
            else 0
        ),
        "slow_motion_enabled": slow_motion_enabled,
        "slow_motion_event_count": (
            len(slow_motion_plan.get("events", ()))
            if slow_motion_plan is not None
            else 0
        ),
        "review": review,
    }


def refresh_real_multi_source_qc(
    project_spec_path: Path | str,
    output_root: Path | str,
    *,
    ffmpeg_path: Path | str,
    ffprobe_path: Path | str,
    required_source_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Re-audit an immutable final MP4 without invoking the media renderer."""

    spec_path = Path(project_spec_path).expanduser().resolve()
    project_root = spec_path.parent
    output = Path(output_root).expanduser().resolve()
    spec = load_real_project_spec(spec_path)
    validate_real_project_inputs(
        spec,
        project_root=project_root,
        ffprobe_path=ffprobe_path,
    )
    corpus = load_multi_source_corpus(
        output / "multi_source_manifest.json",
        output / "source_registry.json",
    )
    beats = NarrativeBeatDocument.from_dict(
        load_json(resolve_project_path(project_root, spec.beats_path))
    )
    routing = BeatSourceRoutingPlan.from_dict(
        load_json(resolve_project_path(project_root, spec.routing_plan_path))
    )
    routing.validate_context(beats, corpus)
    production_pools = load_production_candidate_pools(
        output / "beat_candidate_pools.json"
    )
    assignment_pools = project_production_pools_for_assignment(
        production_pools,
        beats,
        routing,
        corpus,
    )
    assignment = load_multi_source_assignment_plan(
        output / "multi_source_assignment.json"
    )
    assignment.validate_context(
        beats,
        routing,
        assignment_pools,
        corpus,
    )
    timeline = load_multi_source_timeline(output / "multi_source_timeline.json")
    timeline.validate_context(
        beats,
        routing,
        assignment_pools,
        assignment,
        corpus,
    )
    state = _load_fingerprinted_json(
        output / "real_production_build_state.json",
        "real production build state",
    )
    if state.get("timeline_fingerprint") != timeline.fingerprint:
        raise ValueError("real production build state Timeline fingerprint mismatch")
    policy = validate_real_production_build_state_policy(state)
    validate_unique_qualified_shot_assignment(
        assignment,
        policy,
        phase="qc_refresh",
    )
    state_required_sources = normalize_required_source_ids(
        state.get("required_source_ids", ())
    )
    required_sources = normalize_required_source_ids(
        state_required_sources
        if required_source_ids is None
        else required_source_ids
    )
    if (
        state_required_sources
        and required_source_ids is not None
        and required_sources != state_required_sources
    ):
        raise ValueError("QC refresh required source contract differs from build state")
    validate_required_source_assignment(
        assignment,
        required_sources,
        corpus=corpus,
        assignment_pools=assignment_pools,
        policy=policy,
        phase="qc_refresh",
    )
    base_timeline = timeline
    production_manifest = load_json(
        output / "media_production" / "production_manifest.json"
    )
    if not isinstance(production_manifest, Mapping):
        raise ValueError("production manifest must be an object")
    declared_manifest_fp = production_manifest.get("fingerprint")
    if declared_manifest_fp != fingerprint(
        {
            key: value
            for key, value in production_manifest.items()
            if key != "fingerprint"
        }
    ):
        raise ValueError("production manifest fingerprint mismatch")
    alignment_fingerprint = production_manifest.get(
        "music_cut_alignment_fingerprint"
    )
    music_cut_alignment: dict[str, Any] | None = None
    if alignment_fingerprint is not None:
        timeline, music_cut_alignment = load_valid_music_cut_alignment(
            output / "music_cut_alignment.json",
            expected_base_timeline=base_timeline,
        )
        if music_cut_alignment.get("fingerprint") != alignment_fingerprint:
            raise ValueError("production manifest music cut alignment mismatch")
        narration_units = {
            beat.beat_id: str(beat.narration_unit_id or beat.beat_id)
            for beat in beats.beats
        }
        invariant_checks = music_alignment_invariants(
            base_timeline,
            timeline,
            qualified_bounds=_qualified_timeline_bounds(
                base_timeline,
                production_pools,
                corpus,
            ),
            minimum_clip_duration=policy.minimum_clip_duration,
            narration_unit_by_beat=narration_units,
        )
        if (
            not invariant_checks["all_passed"]
            or music_cut_alignment.get("invariant_checks") != invariant_checks
        ):
            raise ValueError("music cut alignment invariants no longer pass")
    elif production_manifest.get("base_timeline_fingerprint") is not None:
        raise ValueError("production manifest has incomplete music timing lineage")
    narration_path = resolve_project_path(
        project_root,
        spec.narration_audio_path,
    )
    narration = validate_external_narration(
        narration_path,
        ffprobe_path=ffprobe_path,
    )
    subtitle_beats = _load_spoken_subtitle_beats(output, beats)
    subtitles = build_narration_aware_multi_source_subtitles(
        subtitle_beats,
        base_timeline,
        narration_path,
    )
    resolved_transition_cards: dict[str, Any] | None = None
    transition_fingerprint = production_manifest.get(
        "section_transition_plan_fingerprint"
    )
    if transition_fingerprint is not None:
        transition_plan = _load_fingerprinted_json(
            output / "section_transition_cards.json",
            "section transition plan",
        )
        if transition_plan.get("fingerprint") != transition_fingerprint:
            raise ValueError("production manifest section transition plan mismatch")
        resolved_transition_cards = resolve_section_transition_cards(
            transition_plan,
            beats,
            timeline,
            subtitles=subtitles,
        )
    if music_cut_alignment is not None:
        timing_map = _load_fingerprinted_json(
            output / "music_timing_map.json",
            "music timing map",
        )
        if (
            production_manifest.get("base_timeline_fingerprint")
            != base_timeline.fingerprint
            or production_manifest.get("music_timing_map_fingerprint")
            != timing_map.get("fingerprint")
            or music_cut_alignment.get("music_timing_map_fingerprint")
            != timing_map.get("fingerprint")
            or music_cut_alignment.get("immutable_hashes")
            != _music_alignment_immutable_hashes(
                output,
                assignment_fingerprint=assignment.fingerprint,
                subtitle_fingerprint=fingerprint(subtitles.to_dict()),
            )
        ):
            raise ValueError("music timing lineage or immutable hashes changed")
    artifact = load_multi_source_final_media_artifact(
        output / "media_production" / "final_media_artifact.json"
    )
    final_path = resolve_project_path(output, artifact.output_path)
    narration_sha256 = sha256_file(narration_path)
    if artifact.project_id != spec.project_id:
        raise ValueError("final media artifact project_id mismatch")
    if artifact.timeline_fingerprint != timeline.fingerprint:
        raise ValueError("final media artifact Timeline fingerprint mismatch")
    if artifact.narration_sha256 != narration_sha256:
        raise ValueError("final media artifact narration fingerprint mismatch")
    if production_manifest.get("final_media_fingerprint") != artifact.fingerprint:
        raise ValueError("production manifest final media fingerprint mismatch")
    if production_manifest.get("timeline_fingerprint") != timeline.fingerprint:
        raise ValueError("production manifest Timeline fingerprint mismatch")
    render_data = production_manifest.get("render_config")
    if not isinstance(render_data, Mapping):
        raise ValueError("production manifest lacks render config")
    if artifact.render_config_fingerprint != RenderConfig.from_dict(
        render_data
    ).deterministic_id:
        raise ValueError("final media artifact render config fingerprint mismatch")
    if (
        not final_path.is_file()
        or final_path.stat().st_size != artifact.file_size
        or sha256_file(final_path) != artifact.sha256
    ):
        raise ValueError("final media artifact does not match immutable final MP4")
    technical_qc = build_multi_source_qc_report(
        beats,
        routing,
        assignment_pools,
        assignment,
        timeline,
        artifact,
        subtitles,
        narration,
        corpus,
        output_root=output,
        project_root=project_root,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        authored_visual_effect_ranges=tuple(
            (float(card["start"]), float(card["end"]))
            for card in (
                resolved_transition_cards.get("cards", ())
                if resolved_transition_cards is not None
                else ()
            )
        ),
    )
    write_artifact(output / "multi_source_qc_report.json", technical_qc)
    thresholds = state.get("retrieval_thresholds")
    if not isinstance(thresholds, Mapping):
        raise ValueError("real production build state lacks retrieval thresholds")
    semantic_qc = build_semantic_qc_report(
        beats,
        routing,
        production_pools,
        assignment,
        timeline,
        corpus,
        artifact,
        technical_qc,
        policy=policy,
        minimum_narrative_fit=float(thresholds["minimum_narrative_fit"]),
        minimum_vlm_evidence=float(thresholds["minimum_vlm_evidence"]),
        minimum_quality_score=float(thresholds["minimum_quality_score"]),
    )
    semantic_path = write_semantic_qc(
        output / "multi_source_semantic_qc.json",
        semantic_qc,
    )
    return {
        "project_id": spec.project_id,
        "final_media_path": str(final_path),
        "final_media_fingerprint": artifact.fingerprint,
        "duration": artifact.duration,
        "video_codec": artifact.video_codec,
        "audio_codec": artifact.audio_codec,
        "source_ids_used": list(timeline.source_ids_used),
        "source_transition_count": technical_qc.timeline[
            "source_transition_count"
        ],
        "technical_qc_path": str(output / "multi_source_qc_report.json"),
        "technical_gate_passed": technical_qc.gate_passed,
        "semantic_qc_path": str(semantic_path),
        "semantic_gate_passed": semantic_qc.gate_passed,
        "qc_refreshed": True,
        "media_reused": True,
    }


def inspect_real_multi_source_project(output_root: Path | str) -> dict[str, Any]:
    output = Path(output_root).expanduser().resolve()
    summary: dict[str, Any] = {"output_root": str(output)}
    state_path = output / "real_production_build_state.json"
    if state_path.is_file():
        state = _load_fingerprinted_json(state_path, "real production build state")
        summary.update({
            "build_ready": True,
            "corpus_fingerprint": state["corpus_fingerprint"],
            "timeline_fingerprint": state["timeline_fingerprint"],
        })
    else:
        summary["build_ready"] = False
    technical_path = output / "multi_source_qc_report.json"
    semantic_path = output / "multi_source_semantic_qc.json"
    if technical_path.is_file():
        from auto_video.multi_source.editing.io import load_multi_source_qc_report

        technical = load_multi_source_qc_report(technical_path)
        summary["technical_gate_passed"] = technical.gate_passed
        summary["source_usage"] = dict(technical.source_usage)
    if semantic_path.is_file():
        from .io import load_semantic_qc

        semantic = load_semantic_qc(semantic_path)
        summary["semantic_gate_passed"] = semantic.gate_passed
        summary["semantic_warnings"] = list(semantic.warnings)
    summary["final_media_path"] = str(output / "media_production" / "final.mp4")
    summary["review_path"] = str(output / "review")
    return summary


def _load_fingerprinted_json(path: Path, label: str) -> Mapping[str, Any]:
    value = load_json(path)
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be an object")
    declared = value.get("fingerprint")
    identity = {key: item for key, item in value.items() if key != "fingerprint"}
    if declared != fingerprint(identity):
        raise ValueError(f"{label} fingerprint mismatch")
    return value
