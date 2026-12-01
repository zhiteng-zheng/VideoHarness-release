"""Independent qualified-identity multi-source editing MVP boundary.

Algorithm and media exports are lazy so active single-video imports do not load the
offline embedding/FAISS retrieval stack.
"""

from importlib import import_module

from .assignment_schema import (
    DEFAULT_MINIMUM_CLIP_DURATION,
    EXTERNAL_NARRATION_BEAT_DURATION_STRATEGY,
    MULTI_SOURCE_ASSIGNMENT_VERSION,
    MULTI_SOURCE_TIMELINE_VERSION,
    MultiSourceAssignmentItem,
    MultiSourceAssignmentPlan,
    MultiSourceBeatAssignment,
    MultiSourceTimeline,
    MultiSourceTimelineClip,
)
from .media_schema import (
    MULTI_SOURCE_FINAL_MEDIA_VERSION,
    MULTI_SOURCE_QC_VERSION,
    FFmpegInputSource,
    MultiSourceFinalMediaArtifact,
    MultiSourceQCReport,
)
from .routing_schema import (
    BEAT_CANDIDATE_POOL_VERSION,
    BEAT_SOURCE_ROUTING_VERSION,
    MULTI_SOURCE_BEAT_RETRIEVAL_PROJECTION_VERSION,
    BeatCandidatePool,
    BeatCandidatePoolSet,
    BeatSourceRoute,
    BeatSourceRoutingPlan,
    SourceCardinalityGroup,
    narrative_beats_fingerprint,
)


_LAZY_EXPORTS = {
    "allocate_external_narration_beat_durations": (".assignment", "allocate_external_narration_beat_durations"),
    "build_multi_source_assignment_plan": (".assignment", "build_multi_source_assignment_plan"),
    "build_multi_source_timeline": (".assignment", "build_multi_source_timeline"),
    "MultiSourceMediaRenderer": (".media", "MultiSourceMediaRenderer"),
    "build_speech_aligned_multi_source_subtitles": (
        ".media",
        "build_speech_aligned_multi_source_subtitles",
    ),
    "build_narration_aware_multi_source_subtitles": (
        ".media",
        "build_narration_aware_multi_source_subtitles",
    ),
    "build_multi_source_subtitles": (".media", "build_multi_source_subtitles"),
    "subtitle_document_matches_srt": (".media", "subtitle_document_matches_srt"),
    "validate_external_narration": (".media", "validate_external_narration"),
    "build_multi_source_qc_report": (".qc", "build_multi_source_qc_report"),
    "build_beat_candidate_pool_set": (".routing", "build_beat_candidate_pool_set"),
    "project_beat_retrieval_text": (".routing", "project_beat_retrieval_text"),
}

__all__ = [
    *[name for name in globals() if not name.startswith("_")],
    *_LAZY_EXPORTS,
]


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(name)
    module_name, attribute = target
    value = getattr(import_module(module_name, __name__), attribute)
    globals()[name] = value
    return value
