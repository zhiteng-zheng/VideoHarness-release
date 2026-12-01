"""Instruction-driven web material search and verified browser acquisition."""

from .pipeline import LLMYouTubeCandidateSelector, acquire_youtube_materials
from .query_planner import (
    DeterministicYouTubeQueryPlanner,
    FallbackYouTubeQueryPlanner,
    LLMYouTubeQueryPlanner,
)
from .schema import YouTubeAcquisitionConfig, YouTubeAcquisitionResult

__all__ = [
    "DeterministicYouTubeQueryPlanner",
    "FallbackYouTubeQueryPlanner",
    "LLMYouTubeQueryPlanner",
    "LLMYouTubeCandidateSelector",
    "YouTubeAcquisitionConfig",
    "YouTubeAcquisitionResult",
    "acquire_youtube_materials",
]
