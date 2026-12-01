from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


YOUTUBE_ACQUISITION_SCHEMA_VERSION = "1.4.0"
DOWNLOAD_SIZE_LIMIT_REASON = "download-size-limit-exceeded"
DOWNLOAD_VIDEO_ORIENTATION_REASON = "download-video-orientation-rejected"
DOWNLOAD_VIDEO_DECODE_REASON = "download-video-decode-rejected"


class DownloadSizeLimitExceeded(ValueError):
    """A candidate is too large and must be replaced, not retried."""

    reason_code = DOWNLOAD_SIZE_LIMIT_REASON


class DownloadVideoOrientationRejected(ValueError):
    """A candidate is portrait footage and must be replaced, not retried."""

    reason_code = DOWNLOAD_VIDEO_ORIENTATION_REASON


class DownloadVideoDecodeRejected(ValueError):
    """A candidate has a corrupt video stream and must be replaced, not retried."""

    reason_code = DOWNLOAD_VIDEO_DECODE_REASON


def is_download_size_limit_failure(value: Any) -> bool:
    """Recognize the terminal size-limit signal across process/audit boundaries."""

    if isinstance(value, DownloadSizeLimitExceeded):
        return True
    if isinstance(value, (list, tuple)):
        return any(is_download_size_limit_failure(item) for item in value)
    if isinstance(value, Mapping):
        if str(value.get("terminal_reason") or "") == DOWNLOAD_SIZE_LIMIT_REASON:
            return True
        if str(value.get("error_type") or "") == DownloadSizeLimitExceeded.__name__:
            return True
        if is_download_size_limit_failure(value.get("error")):
            return True
        for key in ("attempts", "site_slot_attempts"):
            rows = value.get(key) or ()
            if any(is_download_size_limit_failure(row) for row in rows):
                return True
        recovery = value.get("parallel_tail_recovery")
        return recovery is not None and is_download_size_limit_failure(recovery)
    if isinstance(value, BaseException):
        if (
            str(getattr(value, "terminal_reason", ""))
            == DOWNLOAD_SIZE_LIMIT_REASON
        ):
            return True
        record = getattr(value, "race_record", None)
        if record is not None and is_download_size_limit_failure(record):
            return True
    if value is None:
        return False
    text = str(value).casefold()
    return "exceeds" in text and (
        "size limit" in text or "-byte limit" in text
    )


def is_download_video_orientation_failure(value: Any) -> bool:
    """Recognize a verified portrait rejection across process/audit boundaries."""

    if isinstance(value, DownloadVideoOrientationRejected):
        return True
    if isinstance(value, (list, tuple)):
        return any(is_download_video_orientation_failure(item) for item in value)
    if isinstance(value, Mapping):
        if (
            str(value.get("terminal_reason") or "")
            == DOWNLOAD_VIDEO_ORIENTATION_REASON
        ):
            return True
        if (
            str(value.get("error_type") or "")
            == DownloadVideoOrientationRejected.__name__
        ):
            return True
        if is_download_video_orientation_failure(value.get("error")):
            return True
        for key in ("attempts", "site_slot_attempts"):
            rows = value.get(key) or ()
            if any(is_download_video_orientation_failure(row) for row in rows):
                return True
        recovery = value.get("parallel_tail_recovery")
        return (
            recovery is not None
            and is_download_video_orientation_failure(recovery)
        )
    if isinstance(value, BaseException):
        if (
            str(getattr(value, "terminal_reason", ""))
            == DOWNLOAD_VIDEO_ORIENTATION_REASON
        ):
            return True
        record = getattr(value, "race_record", None)
        if record is not None and is_download_video_orientation_failure(record):
            return True
    if value is None:
        return False
    text = str(value).casefold()
    return "only landscape video footage is allowed" in text


def is_download_video_decode_failure(value: Any) -> bool:
    """Recognize verified video-stream corruption across audit boundaries."""

    if isinstance(value, DownloadVideoDecodeRejected):
        return True
    if isinstance(value, (list, tuple)):
        return any(is_download_video_decode_failure(item) for item in value)
    if isinstance(value, Mapping):
        if str(value.get("terminal_reason") or "") == DOWNLOAD_VIDEO_DECODE_REASON:
            return True
        if str(value.get("error_type") or "") == DownloadVideoDecodeRejected.__name__:
            return True
        if is_download_video_decode_failure(value.get("error")):
            return True
        for key in ("attempts", "site_slot_attempts"):
            rows = value.get(key) or ()
            if any(is_download_video_decode_failure(row) for row in rows):
                return True
        recovery = value.get("parallel_tail_recovery")
        return recovery is not None and is_download_video_decode_failure(recovery)
    if isinstance(value, BaseException):
        if str(getattr(value, "terminal_reason", "")) == DOWNLOAD_VIDEO_DECODE_REASON:
            return True
        record = getattr(value, "race_record", None)
        if record is not None and is_download_video_decode_failure(record):
            return True
    if value is None:
        return False
    return "sampled video decode corruption" in str(value).casefold()


def terminal_download_rejection_reason(value: Any) -> str | None:
    """Return a candidate-level rejection reason, if retries cannot help."""

    if is_download_size_limit_failure(value):
        return DOWNLOAD_SIZE_LIMIT_REASON
    if is_download_video_orientation_failure(value):
        return DOWNLOAD_VIDEO_ORIENTATION_REASON
    if is_download_video_decode_failure(value):
        return DOWNLOAD_VIDEO_DECODE_REASON
    return None


@dataclass(frozen=True)
class YouTubeAcquisitionConfig:
    max_results_per_query: int = 8
    max_downloads: int = 3
    min_duration_seconds: float = 8.0
    max_duration_seconds: float = 3600.0
    max_height: int = 720
    max_file_size_bytes: int = 800 * 1024 * 1024
    # Search pages must fail or expose a challenge promptly. Download page
    # interaction/startup and healthy transfers retain their larger budgets.
    search_page_timeout_seconds: float = 60.0
    timeout_seconds: float = 600.0
    max_transfer_seconds: float = 1800.0
    # YouTube can intermittently return a loaded page shell without rendering
    # search results for several minutes. Keep the quick retries, then allow a
    # longer cooldown before treating search as unavailable.
    search_retry_delays_seconds: tuple[float, ...] = (
        10.0,
        20.0,
        30.0,
        60.0,
        120.0,
        180.0,
    )
    headless: bool = True
    browser_executable: Path | None = None

    def validate(self) -> None:
        if not 1 <= self.max_results_per_query <= 50:
            raise ValueError("max_results_per_query must be between 1 and 50")
        if not 1 <= self.max_downloads <= 20:
            raise ValueError("max_downloads must be between 1 and 20")
        if self.min_duration_seconds < 0:
            raise ValueError("min_duration_seconds cannot be negative")
        if self.max_duration_seconds <= self.min_duration_seconds:
            raise ValueError("max_duration_seconds must exceed min_duration_seconds")
        if self.max_height not in {360, 480, 720, 1080, 1440, 2160, 4320}:
            raise ValueError("max_height must be a standard Clipto resolution")
        if (
            self.max_file_size_bytes <= 0
            or self.search_page_timeout_seconds <= 0
            or self.timeout_seconds <= 0
            or self.max_transfer_seconds <= 0
        ):
            raise ValueError("download size and timeout limits must be positive")
        if any(value < 0 for value in self.search_retry_delays_seconds):
            raise ValueError("search retry delays cannot be negative")
        if self.browser_executable is not None:
            browser = self.browser_executable.expanduser().resolve()
            if not browser.is_file():
                raise FileNotFoundError(f"browser executable does not exist: {browser}")


@dataclass(frozen=True)
class YouTubeCandidate:
    video_id: str
    title: str
    url: str
    channel: str
    duration_seconds: float | None
    duration_text: str
    thumbnail_url: str
    matched_queries: tuple[str, ...]
    search_ranks: tuple[int, ...]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "title": self.title,
            "url": self.url,
            "channel": self.channel,
            "duration_seconds": self.duration_seconds,
            "duration_text": self.duration_text,
            "thumbnail_url": self.thumbnail_url,
            "matched_queries": list(self.matched_queries),
            "search_ranks": list(self.search_ranks),
            "score": self.score,
            "license": "not_verified_from_search_results",
        }


@dataclass(frozen=True)
class DownloadedYouTubeAsset:
    video_id: str
    source_url: str
    source_title: str
    local_path: Path
    selected_height: int
    byte_size: int
    sha256: str
    duration_seconds: float
    width: int
    height: int
    audio_stream_count: int = 1
    audio_strategy: str = "embedded"
    download_provider: str = "clipto-browser"
    provider_page: str = (
        "https://www.clipto.com/zh-TW/media-downloader/"
        "youtube-downloader?via=ytb"
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "source_url": self.source_url,
            "source_title": self.source_title,
            "download_provider": self.download_provider,
            "provider_page": self.provider_page,
            "clipto_page": self.provider_page if self.download_provider == "clipto-browser" else None,
            "local_path": str(self.local_path),
            "selected_height": self.selected_height,
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "duration_seconds": self.duration_seconds,
            "width": self.width,
            "height": self.height,
            "audio_stream_count": self.audio_stream_count,
            "audio_strategy": self.audio_strategy,
            "verification": "ffprobe_video+audio_streams+sha256+size_limit",
        }


@dataclass(frozen=True)
class DownloadedYouTubeAudioAsset:
    video_id: str
    source_url: str
    source_title: str
    source_channel: str
    local_path: Path
    byte_size: int
    sha256: str
    duration_seconds: float
    audio_stream_count: int = 1
    download_provider: str = "clipto-audio-browser"
    provider_page: str = (
        "https://www.clipto.com/zh-TW/media-downloader/"
        "youtube-downloader?via=ytb"
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "source_url": self.source_url,
            "source_title": self.source_title,
            "source_channel": self.source_channel,
            "local_path": str(self.local_path),
            "byte_size": self.byte_size,
            "sha256": self.sha256,
            "duration_seconds": self.duration_seconds,
            "audio_stream_count": self.audio_stream_count,
            "download_provider": self.download_provider,
            "provider_page": self.provider_page,
            "verification": "ffprobe_audio_stream+duration+sha256+size_limit",
            "license": "not_verified_from_search_results",
        }


@dataclass(frozen=True)
class YouTubeAcquisitionResult:
    manifest_path: Path
    queries: tuple[str, ...]
    candidates: tuple[YouTubeCandidate, ...]
    selected: tuple[YouTubeCandidate, ...]
    downloads: tuple[DownloadedYouTubeAsset | DownloadedYouTubeAudioAsset, ...]
    query_planner: dict[str, Any]
    candidate_selector: dict[str, Any]
    download_failures: tuple[dict[str, Any], ...] = ()
    download_provider_races: tuple[dict[str, Any], ...] = ()

    @property
    def downloaded_paths(self) -> tuple[Path, ...]:
        return tuple(value.local_path for value in self.downloads)
