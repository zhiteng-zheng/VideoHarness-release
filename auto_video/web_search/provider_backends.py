from __future__ import annotations

import multiprocessing
import os
import queue as queue_module
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse

from auto_video.shot_intelligence.render_tools import write_json_atomic

from .playwright_backends import (
    CLIPTO_YOUTUBE_URL,
    CliptoBrowserDownloadBackend,
    CliptoYouTubeAudioDownloadBackend,
    _audio_asset_filename,
    _asset_filename,
    _emit_provider_phase,
    _mux_video_and_audio,
    _playwright_proxy_launch_options,
    _stream_media_url_parallel_ranges,
    _sync_playwright,
    _verify_audio_download,
    _verify_download,
    _verify_youtube_audio_asset,
    _windows_system_proxy,
    resolve_browser_executable,
)
from .schema import (
    DOWNLOAD_SIZE_LIMIT_REASON,
    DOWNLOAD_VIDEO_DECODE_REASON,
    DOWNLOAD_VIDEO_ORIENTATION_REASON,
    DownloadSizeLimitExceeded,
    DownloadVideoDecodeRejected,
    DownloadVideoOrientationRejected,
    DownloadedYouTubeAudioAsset,
    DownloadedYouTubeAsset,
    YouTubeAcquisitionConfig,
    YouTubeCandidate,
    terminal_download_rejection_reason,
)
from .process_cleanup import managed_download_worker, terminate_download_process_tree
from .site_status import click_ssyou_format_for_download, wait_for_ssyou_formats


SSYOU_YOUTUBE_URL = "https://ssyou.online/en1401Yd/"
YT1S_YOUTUBE_URL = "https://v2.yt1s.biz/en30/youtube-to-mp4/"
LOADER_TO_YOUTUBE_URL = "https://en.loader.to/1/1080p-video-downloader.html"
_PROVIDERS = ("clipto", "ssyou", "yt1s", "loader")
# These three sites have independent media-transfer paths and can therefore
# fill separate cross-video bandwidth slots. YT1S remains available to the
# single-candidate recovery race, but its current adapter is intentionally a
# fail-fast fallback rather than a sustained-transfer slot.
_CROSS_VIDEO_SLOT_PROVIDERS = ("clipto", "ssyou", "loader")
_IDLE_SITE_SLOT_CHALLENGE_DELAY_SECONDS = 60.0
_SITE_SLOTS_PER_PROVIDER_ENV = "AUTO_VIDEO_YOUTUBE_SITE_SLOTS_PER_PROVIDER"
_DEFAULT_SITE_SLOTS_PER_PROVIDER = 1
_MAX_SITE_SLOTS_PER_PROVIDER = 4
_AUDIO_PROVIDER_STALL_RESTART_SECONDS = 90.0
_AUDIO_NO_LEADER_CLEAN_RECOVERY_SECONDS = 120.0
_AUDIO_CLEAN_RECOVERY_QUIET_SECONDS = 30.0
_AUDIO_POST_RECOVERY_NO_LEADER_SECONDS = 180.0
_HEIGHT = re.compile(r"^(\d+)p$", re.IGNORECASE)


def _site_slots_per_provider() -> int:
    raw = os.environ.get(_SITE_SLOTS_PER_PROVIDER_ENV)
    if raw is None or not raw.strip():
        return _DEFAULT_SITE_SLOTS_PER_PROVIDER
    try:
        slots = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{_SITE_SLOTS_PER_PROVIDER_ENV} must be an integer between 1 and "
            f"{_MAX_SITE_SLOTS_PER_PROVIDER}"
        ) from exc
    if not 1 <= slots <= _MAX_SITE_SLOTS_PER_PROVIDER:
        raise ValueError(
            f"{_SITE_SLOTS_PER_PROVIDER_ENV} must be between 1 and "
            f"{_MAX_SITE_SLOTS_PER_PROVIDER}; got {slots}"
        )
    return slots


def _audio_startup_restart_reasons(
    *,
    now: float,
    started_at: float,
    transfer_leader: str | None,
    active_providers: Sequence[str],
    last_substantive_at: Mapping[str, float],
    transfer_advanced_providers: set[str],
    restart_counts: Mapping[str, int],
    clean_recovery_started: bool,
) -> dict[str, str]:
    """Choose at most one clean startup restart for each audio provider."""

    eligible = tuple(
        provider
        for provider in active_providers
        if int(restart_counts.get(provider, 0)) == 0
    )
    if not eligible:
        return {}
    if (
        transfer_leader is None
        and not clean_recovery_started
        and now - started_at >= _AUDIO_NO_LEADER_CLEAN_RECOVERY_SECONDS
        and all(
            now - float(last_substantive_at.get(provider, started_at))
            >= _AUDIO_CLEAN_RECOVERY_QUIET_SECONDS
            for provider in eligible
        )
    ):
        return {
            provider: "all-providers-no-transfer-leader-clean-session"
            for provider in eligible
        }
    reasons: dict[str, str] = {}
    for provider in eligible:
        peer_advanced = bool(transfer_advanced_providers - {provider})
        if (
            peer_advanced
            and now - float(last_substantive_at.get(provider, started_at))
            >= _AUDIO_PROVIDER_STALL_RESTART_SECONDS
        ):
            reasons[provider] = "provider-stalled-while-peer-advanced"
    return reasons


def _terminal_download_error(reason: str, detail: str) -> ValueError:
    if reason == DOWNLOAD_SIZE_LIMIT_REASON:
        error: ValueError = DownloadSizeLimitExceeded(detail)
    elif reason == DOWNLOAD_VIDEO_ORIENTATION_REASON:
        error = DownloadVideoOrientationRejected(detail)
    elif reason == DOWNLOAD_VIDEO_DECODE_REASON:
        error = DownloadVideoDecodeRejected(detail)
    else:
        raise ValueError(f"unknown terminal download reason: {reason}")
    setattr(error, "terminal_reason", reason)
    return error


def _create_candidate_race_directory(
    assets: Path,
    *,
    media_kind: str,
    video_id: str,
) -> tuple[Path, Path]:
    """Create one isolated race directory under a stable shared parent."""

    assets_root = assets.expanduser().resolve()
    race_root = assets_root / f".youtube_{media_kind}_provider_race"
    race_root.mkdir(parents=True, exist_ok=True)
    race_root = race_root.resolve()
    if race_root.parent != assets_root:
        raise ValueError(
            "provider race directory escaped the configured assets directory"
        )
    component = f"{video_id}_{uuid.uuid4().hex}"
    if not video_id or Path(component).name != component:
        raise ValueError("YouTube video ID is not a safe path component")
    candidate_root = race_root / component
    candidate_root.mkdir(exist_ok=False)
    return race_root, candidate_root


class SSYouBrowserDownloadBackend:
    name = "ssyou-browser-download-v1"

    def __init__(self, config: YouTubeAcquisitionConfig) -> None:
        config.validate()
        self.config = config
        self.browser_executable = resolve_browser_executable(config.browser_executable)
        self.failure_records: list[dict[str, Any]] = []

    def download(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets_dir: Path,
        ffmpeg_path: Path,
        ffprobe_path: Path,
    ) -> tuple[DownloadedYouTubeAsset, ...]:
        if not candidates:
            return ()
        assets = assets_dir.expanduser().resolve()
        assets.mkdir(parents=True, exist_ok=True)
        ffmpeg = ffmpeg_path.expanduser().resolve()
        ffprobe = ffprobe_path.expanduser().resolve()
        _require_media_tools(ffmpeg, ffprobe)
        downloaded: list[DownloadedYouTubeAsset] = []
        sync_playwright = _sync_playwright()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=str(self.browser_executable),
                headless=self.config.headless,
                downloads_path=str(assets),
                **_playwright_proxy_launch_options(),
            )
            context = browser.new_context(accept_downloads=True, locale="en-US")
            try:
                for candidate in candidates:
                    page = context.new_page()
                    page.set_default_timeout(int(self.config.timeout_seconds * 1000))
                    page.on("dialog", lambda dialog: dialog.dismiss())
                    page.on("popup", lambda popup: popup.close())
                    try:
                        downloaded.append(
                            self._download_one(page, candidate, assets, ffmpeg, ffprobe)
                        )
                    except Exception as exc:
                        self.failure_records.append(_failure(candidate, self.name, exc))
                    finally:
                        page.close()
            finally:
                context.close()
                browser.close()
        return tuple(downloaded)

    def _download_one(
        self,
        page: Any,
        candidate: YouTubeCandidate,
        assets: Path,
        ffmpeg: Path,
        ffprobe: Path,
    ) -> DownloadedYouTubeAsset:
        destination = assets / _asset_filename(candidate)
        if destination.is_file():
            verified = _verify_candidate(
                destination, candidate, self.config, ffprobe, ffmpeg=ffmpeg
            )
            return _with_provider(verified, self.name, SSYOU_YOUTUBE_URL)

        page.goto(SSYOU_YOUTUBE_URL, wait_until="domcontentloaded")
        page.locator("input:visible").first.fill(candidate.url)
        page.get_by_role("button", name="Download", exact=True).first.click()
        wait_for_ssyou_formats(page)
        formats = _ssyou_formats(page)
        chosen = _choose_ssyou_video(formats, self.config.max_height)
        selected_height = int(chosen["height"])
        temporary_stem = assets / f".{destination.stem}.{uuid.uuid4().hex}"
        video_part = Path(str(temporary_stem) + ".video.part.mp4")
        audio_part = Path(str(temporary_stem) + ".audio.part.mp3")
        mux_part = Path(str(temporary_stem) + ".mux.part.mp4")
        try:
            _ssyou_download_control(
                page,
                quality=str(chosen["quality"]),
                destination=video_part,
                max_bytes=self.config.max_file_size_bytes,
            )
            video = _verify_download(
                video_part,
                candidate,
                ffprobe,
                selected_height=selected_height,
                max_bytes=self.config.max_file_size_bytes,
                min_duration=self.config.min_duration_seconds,
                max_duration=self.config.max_duration_seconds,
                require_audio=False,
                audio_strategy="ssyou-video-transfer",
            )
            if video.audio_stream_count:
                os.replace(video_part, mux_part)
                strategy = "ssyou-embedded-audio"
            else:
                audio_format = _choose_ssyou_mp3(formats)
                _ssyou_download_control(
                    page,
                    quality=str(audio_format["quality"]),
                    destination=audio_part,
                    max_bytes=self.config.max_file_size_bytes,
                )
                _verify_audio_download(
                    audio_part, ffprobe, max_bytes=self.config.max_file_size_bytes
                )
                _mux_video_and_audio(
                    ffmpeg,
                    video_path=video_part,
                    audio_path=audio_part,
                    output_path=mux_part,
                )
                strategy = "ssyou-separate-mp3+ffmpeg-mux"
            verified = _verify_download(
                mux_part,
                candidate,
                ffprobe,
                ffmpeg=ffmpeg,
                selected_height=selected_height,
                max_bytes=self.config.max_file_size_bytes,
                min_duration=self.config.min_duration_seconds,
                max_duration=self.config.max_duration_seconds,
                require_audio=True,
                audio_strategy=strategy,
            )
            os.replace(mux_part, destination)
            verified = _verify_candidate(
                destination, candidate, self.config, ffprobe, selected_height=selected_height,
                audio_strategy=strategy,
            )
            return _with_provider(verified, self.name, SSYOU_YOUTUBE_URL)
        finally:
            for temporary in (video_part, audio_part, mux_part):
                temporary.unlink(missing_ok=True)


class SSYouAudioDownloadBackend(SSYouBrowserDownloadBackend):
    name = "ssyou-audio-only-v1"

    def download_audio(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets_dir: Path,
        ffprobe_path: Path,
    ) -> tuple[DownloadedYouTubeAudioAsset, ...]:
        assets = assets_dir.expanduser().resolve()
        assets.mkdir(parents=True, exist_ok=True)
        ffprobe = ffprobe_path.expanduser().resolve()
        downloaded: list[DownloadedYouTubeAudioAsset] = []
        sync_playwright = _sync_playwright()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=str(self.browser_executable),
                headless=self.config.headless,
                downloads_path=str(assets),
                **_playwright_proxy_launch_options(),
            )
            _emit_provider_phase(self, "browser_started")
            context = browser.new_context(accept_downloads=True, locale="en-US")
            try:
                for candidate in candidates:
                    page = context.new_page()
                    page.set_default_timeout(int(self.config.timeout_seconds * 1000))
                    try:
                        downloaded.append(
                            self._download_one_audio(page, candidate, assets, ffprobe)
                        )
                    except Exception as exc:
                        self.failure_records.append(_failure(candidate, self.name, exc))
                    finally:
                        page.close()
            finally:
                context.close()
                browser.close()
        return tuple(downloaded)

    def _download_one_audio(
        self,
        page: Any,
        candidate: YouTubeCandidate,
        assets: Path,
        ffprobe: Path,
    ) -> DownloadedYouTubeAudioAsset:
        destination = assets / _audio_asset_filename(candidate)
        if destination.is_file():
            return _with_audio_provider(
                _verify_youtube_audio_asset(destination, candidate, self.config, ffprobe),
                "existing-verified",
                SSYOU_YOUTUBE_URL,
            )
        page.goto(SSYOU_YOUTUBE_URL, wait_until="domcontentloaded")
        _emit_provider_phase(self, "page_loaded")
        page.locator("input:visible").first.fill(candidate.url)
        page.get_by_role("button", name="Download", exact=True).first.click()
        _emit_provider_phase(self, "conversion_submitted")
        wait_for_ssyou_formats(page)
        formats = _ssyou_formats(page)
        audio_format = _choose_ssyou_mp3(formats)
        temporary = assets / f".{destination.stem}.{uuid.uuid4().hex}.part.mp3"
        try:
            _ssyou_download_control(
                page,
                quality=str(audio_format["quality"]),
                destination=temporary,
                max_bytes=self.config.max_file_size_bytes,
                progress_owner=self,
            )
            verified = _verify_youtube_audio_asset(
                temporary, candidate, self.config, ffprobe
            )
            os.replace(temporary, destination)
            return _with_audio_provider(
                verified, self.name, SSYOU_YOUTUBE_URL, destination
            )
        finally:
            temporary.unlink(missing_ok=True)


def _ssyou_formats(page: Any) -> list[dict[str, Any]]:
    formats: list[dict[str, Any]] = []
    controls = page.locator("button[data-quality]:visible")
    for index in range(controls.count()):
        control = controls.nth(index)
        quality = control.get_attribute("data-quality") or ""
        match = _HEIGHT.fullmatch(quality)
        formats.append(
            {
                "quality": quality,
                "height": int(match.group(1)) if match else 0,
                "has_audio": (control.get_attribute("data-has-audio") or "").casefold()
                == "true",
                "expected_bytes": int(control.get_attribute("data-size") or 0),
            }
        )
    return formats


def _choose_ssyou_video(
    formats: Sequence[Mapping[str, Any]], max_height: int
) -> Mapping[str, Any]:
    eligible = [
        value
        for value in formats
        if 0 < int(value.get("height") or 0) <= int(max_height)
    ]
    if not eligible:
        raise RuntimeError(f"SSYou returned no MP4 format at or below {max_height}p")
    return max(eligible, key=lambda value: int(value["height"]))


def _is_ssyou_mp3(quality: str) -> bool:
    """Accept the original control and the site's current bitrate controls."""
    return re.fullmatch(r"mp3(?:_\d+)?", quality, re.IGNORECASE) is not None


def _choose_ssyou_mp3(formats: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    eligible = [value for value in formats if _is_ssyou_mp3(str(value.get("quality") or ""))]
    if not eligible:
        raise RuntimeError("SSYou returned no MP3 format")
    return max(
        eligible,
        key=lambda value: int(str(value["quality"]).split("_", 1)[1])
        if "_" in str(value["quality"]) else 0,
    )


def _ssyou_download_control(
    page: Any,
    *,
    quality: str,
    destination: Path,
    max_bytes: int,
    progress_owner: Any | None = None,
) -> None:
    control = page.locator(f"button[data-quality='{quality}']:visible")
    if control.count() != 1:
        raise RuntimeError(f"SSYou {quality} control is not unique")
    expected = int(control.get_attribute("data-size") or 0)
    if expected <= 0:
        raise ValueError(f"SSYou {quality} declared invalid size {expected}")
    if expected > max_bytes:
        raise DownloadSizeLimitExceeded(
            f"SSYou {quality} download exceeds the size limit: {expected}"
        )
    download = click_ssyou_format_for_download(page, control)
    _emit_provider_phase(progress_owner, "media_url_resolved")
    _validate_ssyou_download_host(download)
    _emit_provider_phase(progress_owner, "transfer_started")
    segmentation_started = False

    def cancel_browser_transfer() -> None:
        nonlocal segmentation_started
        segmentation_started = True
        download.cancel()

    segmented_type: str | None = None
    expected_kind = "audio" if _is_ssyou_mp3(quality) else "video"
    cookie_header = "; ".join(
        f"{str(cookie.get('name') or '')}={str(cookie.get('value') or '')}"
        for cookie in page.context.cookies([download.url, SSYOU_YOUTUBE_URL])
        if str(cookie.get("name") or "") and str(cookie.get("value") or "")
    )
    for common_command in _direct_media_curl_commands(
        user_agent=str(page.evaluate("navigator.userAgent")),
        referer=SSYOU_YOUTUBE_URL,
        cookie_header=cookie_header,
    ):
        try:
            segmented_type = _stream_media_url_parallel_ranges(
                download.url,
                destination,
                common_command=common_command,
                expected_kind=expected_kind,
                max_bytes=max_bytes,
                timeout_seconds=120.0,
                provider_label="SSYou",
                on_segments_started=cancel_browser_transfer,
            )
        except RuntimeError:
            if segmentation_started:
                # The initial browser transfer is cancelled only after exact
                # Range support has been proven. If a later segment still
                # fails, request a fresh signed URL and return to Playwright's
                # native download path.
                destination.unlink(missing_ok=True)
                download = click_ssyou_format_for_download(page, control)
                _validate_ssyou_download_host(download)
                break
            continue
        if segmented_type is not None:
            actual = destination.stat().st_size
            if actual <= 0:
                raise ValueError(f"SSYou {quality} produced invalid size {actual}")
            if actual > max_bytes:
                raise DownloadSizeLimitExceeded(
                    f"SSYou {quality} download exceeds the size limit: {actual}"
                )
            return
    failure = download.failure()
    if failure:
        raise RuntimeError(f"SSYou {quality} browser download failed: {failure}")
    download.save_as(destination)
    actual = destination.stat().st_size
    if actual <= 0:
        raise ValueError(f"SSYou {quality} produced invalid size {actual}")
    if actual > max_bytes:
        raise DownloadSizeLimitExceeded(
            f"SSYou {quality} download exceeds the size limit: {actual}"
        )


def _validate_ssyou_download_host(download: Any) -> None:
    host = (urlparse(download.url).hostname or "").casefold()
    if host != "flashydl.space" and not host.endswith(".flashydl.space"):
        download.cancel()
        raise ValueError(f"SSYou redirected media to unsupported host: {host[:253]}")


def _direct_media_curl_commands(
    *, user_agent: str, referer: str, cookie_header: str = ""
) -> tuple[list[str], ...]:
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("parallel direct-media transfer requires curl on PATH")
    base_command = [
        str(curl),
        "--fail",
        "--location",
        "--http1.1",
        "--tlsv1.2",
        "--ssl-no-revoke",
        "--silent",
        "--show-error",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "1024",
        "--speed-time",
        "20",
        "--user-agent",
        user_agent,
        "--referer",
        referer,
        "--header",
        "Accept: video/*,audio/*,application/octet-stream;q=0.9,*/*;q=0.1",
        "--header",
        "Accept-Encoding: identity",
    ]
    parsed_referer = urlparse(referer)
    if parsed_referer.scheme and parsed_referer.netloc:
        base_command.extend(
            ["--header", f"Origin: {parsed_referer.scheme}://{parsed_referer.netloc}"]
        )
    if cookie_header:
        base_command.extend(["--cookie", cookie_header])
    system_proxy = _windows_system_proxy()
    if not system_proxy:
        return (base_command,)
    parsed_proxy = urlparse(system_proxy)
    if not parsed_proxy.hostname or not parsed_proxy.port:
        return (base_command,)
    socks_command = [
        *base_command,
        "--socks5-hostname",
        f"{parsed_proxy.hostname}:{parsed_proxy.port}",
    ]
    http_connect_command = [*base_command, "--proxy", system_proxy]
    return socks_command, http_connect_command


class Yt1sBrowserDownloadBackend:
    """A fail-fast YT1s adapter; the current site often returns no format controls."""

    name = "yt1s-browser-download-v1"

    def __init__(self, config: YouTubeAcquisitionConfig) -> None:
        config.validate()
        self.config = config
        self.browser_executable = resolve_browser_executable(config.browser_executable)
        self.failure_records: list[dict[str, Any]] = []

    def download(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets_dir: Path,
        ffmpeg_path: Path,
        ffprobe_path: Path,
    ) -> tuple[DownloadedYouTubeAsset, ...]:
        if not candidates:
            return ()
        assets = assets_dir.expanduser().resolve()
        assets.mkdir(parents=True, exist_ok=True)
        ffmpeg = ffmpeg_path.expanduser().resolve()
        ffprobe = ffprobe_path.expanduser().resolve()
        _require_media_tools(ffmpeg, ffprobe)
        downloaded: list[DownloadedYouTubeAsset] = []
        sync_playwright = _sync_playwright()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=str(self.browser_executable),
                headless=self.config.headless,
                downloads_path=str(assets),
                **_playwright_proxy_launch_options(),
            )
            context = browser.new_context(accept_downloads=True, locale="en-US")
            try:
                for candidate in candidates:
                    page = context.new_page()
                    page.set_default_timeout(int(self.config.timeout_seconds * 1000))
                    page.on("dialog", lambda dialog: dialog.dismiss())
                    page.on("popup", lambda popup: popup.close())
                    try:
                        downloaded.append(
                            self._download_one(page, candidate, assets, ffmpeg, ffprobe)
                        )
                    except Exception as exc:
                        self.failure_records.append(_failure(candidate, self.name, exc))
                    finally:
                        page.close()
            finally:
                context.close()
                browser.close()
        return tuple(downloaded)

    def _download_one(
        self,
        page: Any,
        candidate: YouTubeCandidate,
        assets: Path,
        ffmpeg: Path,
        ffprobe: Path,
    ) -> DownloadedYouTubeAsset:
        destination = assets / _asset_filename(candidate)
        if destination.is_file():
            verified = _verify_candidate(
                destination, candidate, self.config, ffprobe, ffmpeg=ffmpeg
            )
            return _with_provider(verified, self.name, YT1S_YOUTUBE_URL)
        page.goto(YT1S_YOUTUBE_URL, wait_until="domcontentloaded")
        inputs = page.locator("input:visible")
        if inputs.count() == 0:
            raise RuntimeError("YT1s returned no visible URL input")
        inputs.first.fill(candidate.url)
        if not _click_yt1s_submit(page):
            raise RuntimeError("YT1s returned no submit control")
        deadline = time.monotonic() + min(20.0, self.config.timeout_seconds)
        formats: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            formats = _yt1s_formats(page, self.config.max_height)
            if formats:
                break
            page.wait_for_timeout(250)
        if not formats:
            raise RuntimeError(
                "YT1s submission returned no downloadable MP4 format controls"
            )
        chosen = max(formats, key=lambda value: int(value["height"]))
        control = page.locator("a:visible, button:visible").nth(int(chosen["index"]))
        temporary = assets / f".{destination.stem}.{uuid.uuid4().hex}.part.mp4"
        try:
            with page.expect_download() as pending:
                control.click(no_wait_after=True)
            download = pending.value
            host = (urlparse(download.url).hostname or "").casefold()
            if not _yt1s_allowed_host(host):
                download.cancel()
                raise ValueError(f"YT1s redirected media to unsupported host: {host[:253]}")
            failure = download.failure()
            if failure:
                raise RuntimeError(f"YT1s browser download failed: {failure}")
            download.save_as(temporary)
            verified = _verify_download(
                temporary,
                candidate,
                ffprobe,
                ffmpeg=ffmpeg,
                selected_height=int(chosen["height"]),
                max_bytes=self.config.max_file_size_bytes,
                min_duration=self.config.min_duration_seconds,
                max_duration=self.config.max_duration_seconds,
                require_audio=True,
                audio_strategy="yt1s-embedded-audio",
            )
            os.replace(temporary, destination)
            return _with_provider(verified, self.name, YT1S_YOUTUBE_URL, destination)
        finally:
            temporary.unlink(missing_ok=True)


class Yt1sAudioDownloadBackend(Yt1sBrowserDownloadBackend):
    name = "yt1s-audio-only-v1"

    def download_audio(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets_dir: Path,
        ffprobe_path: Path,
    ) -> tuple[DownloadedYouTubeAudioAsset, ...]:
        assets = assets_dir.expanduser().resolve()
        assets.mkdir(parents=True, exist_ok=True)
        ffprobe = ffprobe_path.expanduser().resolve()
        downloaded: list[DownloadedYouTubeAudioAsset] = []
        sync_playwright = _sync_playwright()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=str(self.browser_executable),
                headless=self.config.headless,
                downloads_path=str(assets),
                **_playwright_proxy_launch_options(),
            )
            _emit_provider_phase(self, "browser_started")
            context = browser.new_context(accept_downloads=True, locale="en-US")
            try:
                for candidate in candidates:
                    page = context.new_page()
                    page.set_default_timeout(int(self.config.timeout_seconds * 1000))
                    try:
                        downloaded.append(
                            self._download_one_audio(page, candidate, assets, ffprobe)
                        )
                    except Exception as exc:
                        self.failure_records.append(_failure(candidate, self.name, exc))
                    finally:
                        page.close()
            finally:
                context.close()
                browser.close()
        return tuple(downloaded)

    def _download_one_audio(
        self,
        page: Any,
        candidate: YouTubeCandidate,
        assets: Path,
        ffprobe: Path,
    ) -> DownloadedYouTubeAudioAsset:
        destination = assets / _audio_asset_filename(candidate)
        if destination.is_file():
            return _verify_youtube_audio_asset(destination, candidate, self.config, ffprobe)
        page.goto(YT1S_YOUTUBE_URL, wait_until="domcontentloaded")
        _emit_provider_phase(self, "page_loaded")
        inputs = page.locator("input:visible")
        if inputs.count() == 0:
            raise RuntimeError("YT1s returned no visible URL input")
        inputs.first.fill(candidate.url)
        if not _click_yt1s_submit(page):
            raise RuntimeError("YT1s returned no submit control")
        _emit_provider_phase(self, "conversion_submitted")
        deadline = time.monotonic() + min(20.0, self.config.timeout_seconds)
        formats: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            formats = _yt1s_audio_formats(page)
            if formats:
                break
            page.wait_for_timeout(250)
        if not formats:
            raise RuntimeError("YT1s submission returned no downloadable audio format")
        control = page.locator("a:visible, button:visible").nth(int(formats[0]["index"]))
        temporary = assets / f".{destination.stem}.{uuid.uuid4().hex}.part.mp3"
        try:
            with page.expect_download() as pending:
                control.click(no_wait_after=True)
            download = pending.value
            _emit_provider_phase(self, "media_url_resolved")
            host = (urlparse(download.url).hostname or "").casefold()
            if not _yt1s_allowed_host(host):
                download.cancel()
                raise ValueError(f"YT1s redirected media to unsupported host: {host[:253]}")
            failure = download.failure()
            if failure:
                raise RuntimeError(f"YT1s browser download failed: {failure}")
            _emit_provider_phase(self, "transfer_started")
            download.save_as(temporary)
            verified = _verify_youtube_audio_asset(
                temporary, candidate, self.config, ffprobe
            )
            os.replace(temporary, destination)
            return _with_audio_provider(
                verified, self.name, YT1S_YOUTUBE_URL, destination
            )
        finally:
            temporary.unlink(missing_ok=True)


def _click_yt1s_submit(page: Any) -> bool:
    controls = page.locator("button:visible, input[type=submit]:visible")
    for index in range(controls.count()):
        control = controls.nth(index)
        label = (
            control.inner_text() or control.get_attribute("value") or ""
        ).strip().casefold()
        if any(value in label for value in ("download", "convert", "start")):
            control.click(no_wait_after=True)
            return True
    return False


def _yt1s_formats(page: Any, max_height: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    controls = page.locator("a:visible, button:visible")
    for index in range(controls.count()):
        control = controls.nth(index)
        label = " ".join((control.inner_text() or "").split())
        quality = control.get_attribute("data-quality") or label
        match = re.search(r"(?<!\d)(\d{3,4})p(?!\d)", quality, re.IGNORECASE)
        if not match:
            continue
        height = int(match.group(1))
        if not 0 < height <= max_height:
            continue
        rows.append(
            {
                "height": height,
                "index": index,
                "label": label[:160],
            }
        )
    return rows


def _yt1s_audio_formats(page: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    controls = page.locator("a:visible, button:visible")
    for index in range(controls.count()):
        control = controls.nth(index)
        label = " ".join((control.inner_text() or "").split())
        quality = " ".join(
            (control.get_attribute("data-quality") or label).split()
        ).casefold()
        if any(marker in quality for marker in ("mp3", "m4a", "audio")):
            rows.append({"index": index, "label": label[:160]})
    return rows


def _yt1s_allowed_host(host: str) -> bool:
    return any(
        host == suffix or host.endswith("." + suffix)
        for suffix in ("yt1s.biz", "googlevideo.com")
    )


def _loader_conversion_failed(status_text: str) -> bool:
    """Recognize explicit conversion errors, not progress or completion alone."""
    normalized = " ".join(status_text.split()).casefold()
    return any(
        marker in normalized
        for marker in ("failed to process", "sorry we cannot download")
    ) or re.search(r"\bfailed\s*\.\s*try\s+again\b", normalized) is not None


class LoaderToBrowserDownloadBackend:
    """Loader.to adapter with conversion prewarming and verified media output."""

    name = "loader-to-browser-download-v1"

    def __init__(self, config: YouTubeAcquisitionConfig) -> None:
        config.validate()
        self.config = config
        self.browser_executable = resolve_browser_executable(config.browser_executable)
        self.failure_records: list[dict[str, Any]] = []

    def download(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets_dir: Path,
        ffmpeg_path: Path,
        ffprobe_path: Path,
    ) -> tuple[DownloadedYouTubeAsset, ...]:
        if not candidates:
            return ()
        assets = assets_dir.expanduser().resolve()
        assets.mkdir(parents=True, exist_ok=True)
        ffmpeg = ffmpeg_path.expanduser().resolve()
        ffprobe = ffprobe_path.expanduser().resolve()
        _require_media_tools(ffmpeg, ffprobe)
        downloaded: list[DownloadedYouTubeAsset] = []
        sync_playwright = _sync_playwright()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=str(self.browser_executable),
                headless=self.config.headless,
                downloads_path=str(assets),
                **_playwright_proxy_launch_options(),
            )
            context = browser.new_context(accept_downloads=True, locale="en-US")
            try:
                for candidate in candidates:
                    page = context.new_page()
                    page.set_default_timeout(int(self.config.timeout_seconds * 1000))
                    page.on("dialog", lambda dialog: dialog.dismiss())
                    page.on("popup", lambda popup: popup.close())
                    try:
                        downloaded.append(
                            self._download_one(page, candidate, assets, ffmpeg, ffprobe)
                        )
                    except Exception as exc:
                        self.failure_records.append(_failure(candidate, self.name, exc))
                    finally:
                        page.close()
            finally:
                context.close()
                browser.close()
        return tuple(downloaded)

    def _download_one(
        self,
        page: Any,
        candidate: YouTubeCandidate,
        assets: Path,
        ffmpeg: Path,
        ffprobe: Path,
    ) -> DownloadedYouTubeAsset:
        destination = assets / _asset_filename(candidate)
        if destination.is_file():
            verified = _verify_candidate(
                destination, candidate, self.config, ffprobe, ffmpeg=ffmpeg
            )
            return _with_provider(verified, self.name, LOADER_TO_YOUTUBE_URL)

        heartbeat = assets / f".{candidate.video_id}.loader-conversion.heartbeat"
        temporary = assets / f".{destination.stem}.{uuid.uuid4().hex}.part.mp4"
        try:
            heartbeat.write_text(f"{time.time():.6f}\n", encoding="ascii")
            # Background advertising requests can prevent networkidle even when
            # the conversion form is ready. Wait for the controls we actually
            # use instead; their existing page timeout still bounds readiness.
            page.goto(LOADER_TO_YOUTUBE_URL, wait_until="domcontentloaded")
            page.locator("#link").wait_for(state="visible")
            page.locator("#format option").first.wait_for(state="attached")
            page.locator("#load").wait_for(state="visible")
            page.locator("#link").fill(candidate.url)
            available_heights = sorted(
                int(value)
                for value in page.locator("#format option").evaluate_all(
                    "options => options.map(value => value.value)"
                )
                if str(value).isdigit()
                and 0 < int(value) <= self.config.max_height
            )
            if not available_heights:
                raise RuntimeError(
                    f"Loader.to returned no MP4 format at or below {self.config.max_height}p"
                )
            selected_height = available_heights[-1]
            page.locator("#format").select_option(str(selected_height))
            page.locator("#load").click()

            conversion_deadline = time.monotonic() + self.config.timeout_seconds
            download_link = None
            while time.monotonic() < conversion_deadline:
                heartbeat.write_text(
                    f"{time.time():.6f}\n", encoding="ascii"
                )
                links = page.locator("a[id*=_downloadLink][href^=http]")
                if links.count():
                    candidate_link = links.first
                    href = str(candidate_link.get_attribute("href") or "")
                    if href.startswith("https://"):
                        download_link = candidate_link
                        break
                status_text = " ".join(
                    (page.locator("#ds").inner_text() or "").split()
                ).casefold()
                if _loader_conversion_failed(status_text):
                    raise RuntimeError(
                        "Loader.to conversion reported a terminal failure"
                    )
                page.wait_for_timeout(1000)
            if download_link is None:
                raise TimeoutError(
                    "Loader.to conversion did not produce a download URL before timeout"
                )
            url = str(download_link.get_attribute("href") or "")
            _validate_loader_download_url(url)

            cookie_header = "; ".join(
                f"{str(cookie.get('name') or '')}={str(cookie.get('value') or '')}"
                for cookie in page.context.cookies([url, LOADER_TO_YOUTUBE_URL])
                if str(cookie.get("name") or "") and str(cookie.get("value") or "")
            )
            segmented = False
            for common_command in _direct_media_curl_commands(
                user_agent=str(page.evaluate("navigator.userAgent")),
                referer=LOADER_TO_YOUTUBE_URL,
                cookie_header=cookie_header,
            ):
                try:
                    normalized_type = _stream_media_url_parallel_ranges(
                        url,
                        temporary,
                        common_command=common_command,
                        expected_kind="video",
                        max_bytes=self.config.max_file_size_bytes,
                        timeout_seconds=120.0,
                        provider_label="Loader.to",
                    )
                except (RuntimeError, OSError):
                    continue
                if normalized_type is not None:
                    segmented = True
                    break

            if not segmented:
                with page.expect_download(
                    timeout=int(self.config.timeout_seconds * 1000)
                ) as pending:
                    download_link.click(no_wait_after=True)
                download = pending.value
                _validate_loader_download_url(download.url)
                failure = download.failure()
                if failure:
                    raise RuntimeError(
                        f"Loader.to browser download failed: {failure}"
                    )
                download.save_as(temporary)

            verified = _verify_download(
                temporary,
                candidate,
                ffprobe,
                ffmpeg=ffmpeg,
                selected_height=selected_height,
                max_bytes=self.config.max_file_size_bytes,
                min_duration=self.config.min_duration_seconds,
                max_duration=self.config.max_duration_seconds,
                require_audio=True,
                audio_strategy=(
                    "loader-to-parallel-ranges"
                    if segmented
                    else "loader-to-browser-download"
                ),
            )
            os.replace(temporary, destination)
            verified = _verify_candidate(
                destination,
                candidate,
                self.config,
                ffprobe,
                selected_height=selected_height,
                audio_strategy=verified.audio_strategy,
            )
            return _with_provider(
                verified, self.name, LOADER_TO_YOUTUBE_URL, destination
            )
        finally:
            heartbeat.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)


class LoaderToAudioDownloadBackend(LoaderToBrowserDownloadBackend):
    name = "loader-to-audio-only-v1"

    def download_audio(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets_dir: Path,
        ffprobe_path: Path,
    ) -> tuple[DownloadedYouTubeAudioAsset, ...]:
        assets = assets_dir.expanduser().resolve()
        assets.mkdir(parents=True, exist_ok=True)
        ffprobe = ffprobe_path.expanduser().resolve()
        downloaded: list[DownloadedYouTubeAudioAsset] = []
        sync_playwright = _sync_playwright()
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=str(self.browser_executable),
                headless=self.config.headless,
                downloads_path=str(assets),
                **_playwright_proxy_launch_options(),
            )
            _emit_provider_phase(self, "browser_started")
            context = browser.new_context(accept_downloads=True, locale="en-US")
            try:
                for candidate in candidates:
                    page = context.new_page()
                    page.set_default_timeout(int(self.config.timeout_seconds * 1000))
                    try:
                        downloaded.append(
                            self._download_one_audio(page, candidate, assets, ffprobe)
                        )
                    except Exception as exc:
                        self.failure_records.append(_failure(candidate, self.name, exc))
                    finally:
                        page.close()
            finally:
                context.close()
                browser.close()
        return tuple(downloaded)

    def _download_one_audio(
        self,
        page: Any,
        candidate: YouTubeCandidate,
        assets: Path,
        ffprobe: Path,
    ) -> DownloadedYouTubeAudioAsset:
        destination = assets / _audio_asset_filename(candidate)
        if destination.is_file():
            return _verify_youtube_audio_asset(destination, candidate, self.config, ffprobe)
        heartbeat = assets / f".{candidate.video_id}.loader-conversion.heartbeat"
        temporary = assets / f".{destination.stem}.{uuid.uuid4().hex}.part.mp3"
        try:
            heartbeat.write_text(f"{time.time():.6f}\n", encoding="ascii")
            page.goto(LOADER_TO_YOUTUBE_URL, wait_until="networkidle")
            _emit_provider_phase(self, "page_loaded")
            page.locator("#link").fill(candidate.url)
            options = page.locator("#format option").evaluate_all(
                "options => options.map(value => ({value: value.value || '', label: value.textContent || ''}))"
            )
            audio_options = [
                value for value in options
                if any(
                    marker in f"{value.get('value', '')} {value.get('label', '')}".casefold()
                    for marker in ("mp3", "m4a", "audio")
                )
            ]
            if not audio_options:
                raise RuntimeError("Loader.to returned no audio-only format")
            page.locator("#format").select_option(str(audio_options[0]["value"]))
            page.locator("#load").click()
            _emit_provider_phase(self, "conversion_submitted")
            conversion_deadline = time.monotonic() + self.config.timeout_seconds
            download_link = None
            while time.monotonic() < conversion_deadline:
                heartbeat.write_text(f"{time.time():.6f}\n", encoding="ascii")
                links = page.locator("a[id*=_downloadLink][href^=http]")
                if links.count() and str(links.first.get_attribute("href") or "").startswith("https://"):
                    download_link = links.first
                    break
                page.wait_for_timeout(1000)
            if download_link is None:
                raise TimeoutError("Loader.to audio conversion did not produce a download URL")
            url = str(download_link.get_attribute("href") or "")
            _validate_loader_download_url(url)
            _emit_provider_phase(self, "media_url_resolved")
            with page.expect_download(timeout=int(self.config.timeout_seconds * 1000)) as pending:
                download_link.click(no_wait_after=True)
            download = pending.value
            _validate_loader_download_url(download.url)
            failure = download.failure()
            if failure:
                raise RuntimeError(f"Loader.to audio browser download failed: {failure}")
            _emit_provider_phase(self, "transfer_started")
            download.save_as(temporary)
            verified = _verify_youtube_audio_asset(
                temporary, candidate, self.config, ffprobe
            )
            os.replace(temporary, destination)
            return _with_audio_provider(
                verified, self.name, LOADER_TO_YOUTUBE_URL, destination
            )
        finally:
            heartbeat.unlink(missing_ok=True)
            temporary.unlink(missing_ok=True)


def _validate_loader_download_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").casefold()
    allowed = host == "savenow.to" or host.endswith(".savenow.to")
    if parsed.scheme != "https" or not allowed:
        raise ValueError(
            "Loader.to redirected media to unsupported host: "
            + (host[:253] if host else "<missing>")
        )


class ParallelYouTubeDownloadBackend:
    """Keep independent sites busy across videos, then race difficult tail cases."""

    name = "cross-video-site-slots+parallel-recovery-v3"

    def __init__(
        self,
        config: YouTubeAcquisitionConfig,
        *,
        media_kind: str = "video",
        on_asset_ready: Callable[
            [YouTubeCandidate, DownloadedYouTubeAsset | DownloadedYouTubeAudioAsset], None
        ]
        | None = None,
    ) -> None:
        config.validate()
        if media_kind not in {"video", "audio"}:
            raise ValueError("YouTube download media_kind must be video or audio")
        self.config = config
        self.media_kind = media_kind
        self.site_slots_per_provider = (
            _site_slots_per_provider() if media_kind == "video" else 1
        )
        self.on_asset_ready = on_asset_ready
        self.failure_records: list[dict[str, Any]] = []
        self.provider_attempt_records: list[dict[str, Any]] = []
        self._notified_assets: set[tuple[str, str]] = set()
        self._site_slot_cancel_events: dict[str, threading.Event] = {}

    def _notify_asset_ready(
        self,
        candidate: YouTubeCandidate,
        asset: DownloadedYouTubeAsset | DownloadedYouTubeAudioAsset,
    ) -> None:
        callback = self.on_asset_ready
        key = (asset.video_id, asset.sha256)
        if callback is None or key in self._notified_assets:
            return
        callback(candidate, asset)
        self._notified_assets.add(key)

    def download(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets_dir: Path,
        ffmpeg_path: Path,
        ffprobe_path: Path,
    ) -> tuple[DownloadedYouTubeAsset | DownloadedYouTubeAudioAsset, ...]:
        if not candidates:
            return ()
        assets = assets_dir.expanduser().resolve()
        assets.mkdir(parents=True, exist_ok=True)
        ffmpeg = ffmpeg_path.expanduser().resolve()
        ffprobe = ffprobe_path.expanduser().resolve()
        _require_media_tools(ffmpeg, ffprobe)
        assets_by_video_id: dict[
            str, DownloadedYouTubeAsset | DownloadedYouTubeAudioAsset
        ] = {}
        records_by_video_id: dict[str, dict[str, Any]] = {}
        pending: list[YouTubeCandidate] = []
        for candidate in candidates:
            destination = assets / self._destination_name(candidate)
            if destination.is_file():
                try:
                    existing = self._verify_asset(
                        destination, candidate, ffprobe, ffmpeg=ffmpeg
                    )
                except Exception as exc:
                    terminal_reason = terminal_download_rejection_reason(exc)
                    if terminal_reason:
                        records_by_video_id[candidate.video_id] = {
                            "video_id": candidate.video_id,
                            "winner": None,
                            "scheduler_mode": "existing-terminal-rejection",
                            "terminal_reason": terminal_reason,
                            "attempts": [
                                {
                                    "provider": "existing-local-asset",
                                    "status": "terminal-rejection",
                                    "error_type": type(exc).__name__,
                                    "error": str(exc).splitlines()[0][:1200],
                                    "terminal_reason": terminal_reason,
                                }
                            ],
                        }
                        self.failure_records.append(
                            _failure(candidate, self.name, exc)
                        )
                        continue
                else:
                    asset = _bind_download_provider(
                        existing, "existing-verified", ""
                    )
                    assets_by_video_id[candidate.video_id] = asset
                    records_by_video_id[candidate.video_id] = {
                        "video_id": candidate.video_id,
                        "winner": "existing-verified",
                        "scheduler_mode": "existing-verified",
                        "attempts": [],
                    }
                    self._notify_asset_ready(candidate, asset)
                    continue
            pending.append(candidate)

        if len(pending) > 1:
            slot_assets, slot_records, unresolved = (
                self._download_with_cross_video_slots(
                    pending,
                    assets=assets,
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                )
            )
            assets_by_video_id.update(slot_assets)
            records_by_video_id.update(slot_records)
        else:
            unresolved = [(candidate, []) for candidate in pending]

        # A tail candidate that exhausted its dedicated site slots gets the
        # original all-site race. This retains throughput benchmarking,
        # slow-transfer challenges, and first-valid-media commit without
        # making every ordinary video occupy every site.
        for candidate, slot_history in unresolved:
            terminal_reason = terminal_download_rejection_reason(slot_history)
            if terminal_reason:
                record = _merge_slot_and_recovery_records(
                    candidate.video_id,
                    slot_history,
                    None,
                )
                record["terminal_reason"] = terminal_reason
                records_by_video_id[candidate.video_id] = record
                error = _terminal_download_error(
                    terminal_reason,
                    "candidate has a terminal media rejection; parallel tail "
                    "recovery skipped",
                )
                self.failure_records.append(_failure(candidate, self.name, error))
                continue
            try:
                asset, record = self._race_one(
                    candidate,
                    assets=assets,
                    ffmpeg=ffmpeg,
                    ffprobe=ffprobe,
                )
            except Exception as exc:
                record = getattr(exc, "race_record", None)
                records_by_video_id[candidate.video_id] = (
                    _merge_slot_and_recovery_records(
                        candidate.video_id,
                        slot_history,
                        dict(record) if isinstance(record, Mapping) else None,
                    )
                )
                self.failure_records.append(_failure(candidate, self.name, exc))
            else:
                assets_by_video_id[candidate.video_id] = asset
                records_by_video_id[candidate.video_id] = (
                    _merge_slot_and_recovery_records(
                        candidate.video_id,
                        slot_history,
                        record,
                    )
                )
                self._notify_asset_ready(candidate, asset)

        self.provider_attempt_records.extend(
            records_by_video_id[candidate.video_id]
            for candidate in candidates
            if candidate.video_id in records_by_video_id
        )
        return tuple(
            assets_by_video_id[candidate.video_id]
            for candidate in candidates
            if candidate.video_id in assets_by_video_id
        )

    def _destination_name(self, candidate: YouTubeCandidate) -> str:
        return (
            _audio_asset_filename(candidate)
            if self.media_kind == "audio"
            else _asset_filename(candidate)
        )

    def _verify_asset(
        self,
        path: Path,
        candidate: YouTubeCandidate,
        ffprobe: Path,
        *,
        ffmpeg: Path | None = None,
        staged: Any | None = None,
    ) -> DownloadedYouTubeAsset | DownloadedYouTubeAudioAsset:
        if self.media_kind == "audio":
            return _verify_youtube_audio_asset(path, candidate, self.config, ffprobe)
        return _verify_candidate(
            path,
            candidate,
            self.config,
            ffprobe,
            ffmpeg=ffmpeg,
            selected_height=(getattr(staged, "selected_height", None)),
            audio_strategy=(getattr(staged, "audio_strategy", "existing-verified")),
        )

    def _download_with_cross_video_slots(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets: Path,
        ffmpeg: Path,
        ffprobe: Path,
    ) -> tuple[
        dict[str, DownloadedYouTubeAsset],
        dict[str, dict[str, Any]],
        list[tuple[YouTubeCandidate, list[dict[str, Any]]]],
    ]:
        """Continuously assign each independent site to a different video."""

        waiting = deque(candidates)
        attempted: dict[str, set[str]] = {
            candidate.video_id: set() for candidate in candidates
        }
        histories: dict[str, list[dict[str, Any]]] = {
            candidate.video_id: [] for candidate in candidates
        }
        completed_assets: dict[str, DownloadedYouTubeAsset] = {}
        completed_records: dict[str, dict[str, Any]] = {}
        terminal_video_ids: set[str] = set()
        inflight_video_ids: set[str] = set()
        challenge_started_video_ids: set[str] = set()
        provider_slots = [
            provider
            for provider in _CROSS_VIDEO_SLOT_PROVIDERS
            for _ in range(self.site_slots_per_provider)
        ]
        available_providers = list(provider_slots)
        futures: dict[Future[Any], tuple[YouTubeCandidate, str, bool]] = {}
        future_started_at: dict[Future[Any], float] = {}
        self._site_slot_cancel_events = {
            candidate.video_id: threading.Event() for candidate in candidates
        }

        def pop_eligible(provider: str) -> YouTubeCandidate | None:
            for _ in range(len(waiting)):
                candidate = waiting.popleft()
                if (
                    candidate.video_id not in inflight_video_ids
                    and candidate.video_id not in terminal_video_ids
                    and provider not in attempted[candidate.video_id]
                ):
                    return candidate
                waiting.append(candidate)
            return None

        def submit_attempt(
            executor: ThreadPoolExecutor,
            candidate: YouTubeCandidate,
            provider: str,
            *,
            challenge: bool,
        ) -> None:
            attempted[candidate.video_id].add(provider)
            inflight_video_ids.add(candidate.video_id)
            future = executor.submit(
                self._run_site_slot_attempt,
                candidate,
                provider=provider,
                assets=assets,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
            )
            futures[future] = (candidate, provider, challenge)
            future_started_at[future] = time.monotonic()
            if challenge:
                challenge_started_video_ids.add(candidate.video_id)

        def oldest_challenge_candidate(
            provider: str,
            now: float,
        ) -> YouTubeCandidate | None:
            candidates_by_id: dict[str, tuple[float, YouTubeCandidate]] = {}
            for future, (candidate, _active_provider, _challenge) in futures.items():
                video_id = candidate.video_id
                if (
                    video_id in completed_assets
                    or video_id in terminal_video_ids
                    or provider in attempted[video_id]
                ):
                    continue
                started = future_started_at[future]
                previous = candidates_by_id.get(video_id)
                if previous is None or started < previous[0]:
                    candidates_by_id[video_id] = (started, candidate)
            eligible = [
                value
                for value in candidates_by_id.values()
                if now - value[0] >= _IDLE_SITE_SLOT_CHALLENGE_DELAY_SECONDS
            ]
            return min(eligible, key=lambda value: value[0])[1] if eligible else None

        def seconds_until_next_challenge(now: float) -> float | None:
            deadlines: list[float] = []
            for provider in available_providers:
                oldest_by_video: dict[str, float] = {}
                for future, (candidate, _active_provider, _challenge) in futures.items():
                    video_id = candidate.video_id
                    if (
                        video_id in completed_assets
                        or video_id in terminal_video_ids
                        or provider in attempted[video_id]
                    ):
                        continue
                    started = future_started_at[future]
                    oldest_by_video[video_id] = min(
                        started,
                        oldest_by_video.get(video_id, started),
                    )
                deadlines.extend(
                    started + _IDLE_SITE_SLOT_CHALLENGE_DELAY_SECONDS
                    for started in oldest_by_video.values()
                )
            if not deadlines:
                return None
            return max(0.0, min(deadlines) - now)

        with ThreadPoolExecutor(
            max_workers=len(provider_slots),
            thread_name_prefix="youtube-site-slot",
        ) as executor:
            while waiting or futures:
                still_available: list[str] = []
                for provider in available_providers:
                    candidate = pop_eligible(provider)
                    if candidate is None:
                        still_available.append(provider)
                        continue
                    submit_attempt(
                        executor,
                        candidate,
                        provider,
                        challenge=False,
                    )
                available_providers = still_available

                still_available = []
                now = time.monotonic()
                for provider in available_providers:
                    candidate = oldest_challenge_candidate(provider, now)
                    if candidate is None:
                        still_available.append(provider)
                        continue
                    submit_attempt(
                        executor,
                        candidate,
                        provider,
                        challenge=True,
                    )
                available_providers = still_available

                if not futures:
                    break
                finished, _ = wait(
                    tuple(futures),
                    timeout=seconds_until_next_challenge(time.monotonic()),
                    return_when=FIRST_COMPLETED,
                )
                if not finished:
                    continue
                for future in finished:
                    candidate, provider, challenge = futures.pop(future)
                    future_started_at.pop(future, None)
                    has_peer = any(
                        value[0].video_id == candidate.video_id
                        for value in futures.values()
                    )
                    if not has_peer:
                        inflight_video_ids.discard(candidate.video_id)
                    available_providers.append(provider)
                    if candidate.video_id in completed_assets:
                        continue
                    try:
                        asset, record = future.result()
                    except Exception as exc:
                        race_record = getattr(exc, "race_record", None)
                        history = (
                            dict(race_record)
                            if isinstance(race_record, Mapping)
                            else {
                                "video_id": candidate.video_id,
                                "winner": None,
                                "attempts": [
                                    {
                                        "provider": provider,
                                        "status": "site-slot-failed",
                                        "error": str(exc)[:1200],
                                    }
                                ],
                            }
                        )
                        history["site_slot_provider"] = provider
                        history["site_slot_challenge"] = challenge
                        terminal_reason = (
                            terminal_download_rejection_reason(exc)
                            or terminal_download_rejection_reason(history)
                        )
                        if terminal_reason:
                            history["terminal_reason"] = terminal_reason
                            terminal_video_ids.add(candidate.video_id)
                            self._site_slot_cancel_events[candidate.video_id].set()
                        histories[candidate.video_id].append(history)
                        if (
                            not terminal_reason
                            and candidate.video_id not in terminal_video_ids
                            and not has_peer
                        ):
                            waiting.append(candidate)
                    else:
                        record = dict(record)
                        record["site_slot_provider"] = provider
                        record["site_slot_challenge"] = challenge
                        histories[candidate.video_id].append(record)
                        completed_assets[candidate.video_id] = asset
                        self._site_slot_cancel_events[candidate.video_id].set()
                        completed_record = _merge_slot_and_recovery_records(
                            candidate.video_id,
                            histories[candidate.video_id],
                            None,
                        )
                        completed_record["idle_site_slot_challenge_started"] = (
                            candidate.video_id in challenge_started_video_ids
                        )
                        completed_record["site_slots_per_provider"] = (
                            self.site_slots_per_provider
                        )
                        completed_records[candidate.video_id] = completed_record
                        self._notify_asset_ready(candidate, asset)

        self._site_slot_cancel_events = {}

        unresolved = [
            (candidate, histories[candidate.video_id])
            for candidate in candidates
            if candidate.video_id not in completed_assets
        ]
        return completed_assets, completed_records, unresolved

    def _run_site_slot_attempt(
        self,
        candidate: YouTubeCandidate,
        *,
        provider: str,
        assets: Path,
        ffmpeg: Path,
        ffprobe: Path,
    ) -> tuple[DownloadedYouTubeAsset, dict[str, Any]]:
        return self._race_one(
            candidate,
            assets=assets,
            ffmpeg=ffmpeg,
            ffprobe=ffprobe,
            providers=(provider,),
            enable_challenge=False,
            cancel_event=self._site_slot_cancel_events.get(candidate.video_id),
        )

    def _race_one(
        self,
        candidate: YouTubeCandidate,
        *,
        assets: Path,
        ffmpeg: Path,
        ffprobe: Path,
        providers: Sequence[str] | None = None,
        enable_challenge: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> tuple[DownloadedYouTubeAsset, dict[str, Any]]:
        active_provider_scope = tuple(providers or _PROVIDERS)
        if not active_provider_scope or len(set(active_provider_scope)) != len(
            active_provider_scope
        ):
            raise ValueError("provider scope must contain unique providers")
        if any(provider not in _PROVIDERS for provider in active_provider_scope):
            raise ValueError("provider scope contains an unsupported provider")
        race_root, candidate_root = _create_candidate_race_directory(
            assets,
            media_kind=self.media_kind,
            video_id=candidate.video_id,
        )
        context = multiprocessing.get_context("spawn")
        result_queue = context.Queue()
        processes: dict[str, multiprocessing.Process] = {}
        provider_dirs: dict[str, Path] = {}
        provider_attempt_ids: dict[str, str] = {}
        provider_attempt_generations = {
            provider: 0 for provider in active_provider_scope
        }
        attempts: list[dict[str, Any]] = []
        winner: tuple[str, DownloadedYouTubeAsset] | None = None
        started_at = time.monotonic()
        completed: set[str] = set()
        provider_last_substantive_at = {
            provider: started_at for provider in active_provider_scope
        }
        provider_restart_counts = {
            provider: 0 for provider in active_provider_scope
        }
        transfer_advanced_providers: set[str] = set()
        clean_recovery_started = False
        restart_events: list[dict[str, Any]] = []
        provider_diagnostics: dict[str, dict[str, Any]] = {
            provider: {
                "provider": provider,
                "restart_count": 0,
                "last_phase": "not_started",
                "last_phase_elapsed_seconds": 0.0,
                "last_progress_bytes": 0,
                "last_progress_elapsed_seconds": None,
                "attempts": [],
            }
            for provider in active_provider_scope
        }
        diagnostic_path = (
            assets.parent
            / "web_acquisition"
            / "provider_race_diagnostics"
            / f"audio_{candidate_root.name}.json"
            if self.media_kind == "audio"
            else None
        )
        transfer_time_budget_deadline = (
            started_at + self.config.max_transfer_seconds
        )
        startup_absolute_deadline = started_at + max(
            30.0, self.config.timeout_seconds
        )
        # A provider that has not produced meaningful transfer bytes within
        # three minutes is probably still stuck in page conversion. Once bytes
        # grow, switch to a bandwidth leader and use a rolling idle deadline.
        progress_deadline = started_at + min(
            180.0, max(30.0, self.config.timeout_seconds)
        )
        progress_by_provider = {provider: 0 for provider in active_provider_scope}
        transfer_leader: str | None = None
        transfer_leader_threshold = 1024 * 1024
        transfer_benchmark_seconds = 15.0
        transfer_benchmark_started_at: float | None = None
        transfer_benchmark_deadline: float | None = None
        transfer_benchmark_baseline: dict[str, int] = {}
        transfer_benchmark_growth: dict[str, int] = {}
        transfer_idle_seconds = 120.0
        slow_rate_window_seconds = 180.0
        slow_rate_floor_bytes_per_second = 64.0 * 1024.0
        completion_feasibility_window_seconds = 60.0
        leader_rate_sample_started_at: float | None = None
        leader_rate_sample_bytes = 0
        challenge_sample_seconds = 45.0
        challenge_startup_seconds = 180.0
        challenge_attempted = False
        challenge_deadline: float | None = None
        challenge_sampling_started = False
        challenge_baseline: dict[str, int] = {}
        challenge_audit: dict[str, Any] | None = None
        challenge_started_at: float | None = None
        projected_completion_abort = False
        terminal_reason: str | None = None

        def launch_provider(provider: str, *, generation: int) -> None:
            provider_dir = (
                candidate_root / provider
                if generation == 0
                else candidate_root / f"{provider}_startup_restart_{generation}"
            )
            provider_dir.mkdir()
            attempt_id = f"{provider}:{generation}"
            process = context.Process(
                target=_provider_worker,
                args=(
                    provider,
                    self.config,
                    candidate,
                    provider_dir,
                    ffmpeg,
                    ffprobe,
                    attempt_id,
                    result_queue,
                    self.media_kind,
                ),
                name=f"youtube-{provider}-{candidate.video_id}",
            )
            process.start()
            processes[provider] = process
            provider_dirs[provider] = provider_dir
            provider_attempt_ids[provider] = attempt_id
            elapsed = max(0.0, time.monotonic() - started_at)
            provider_diagnostics[provider]["attempts"].append(
                {
                    "attempt_id": attempt_id,
                    "generation": generation,
                    "started_elapsed_seconds": round(elapsed, 6),
                    "phases": [],
                }
            )

        def record_provider_phase(
            provider: str,
            attempt_id: str,
            phase: str,
            now: float,
        ) -> None:
            diagnostic = provider_diagnostics[provider]
            elapsed = max(0.0, now - started_at)
            diagnostic["last_phase"] = phase
            diagnostic["last_phase_elapsed_seconds"] = round(elapsed, 6)
            for attempt_diagnostic in reversed(diagnostic["attempts"]):
                if attempt_diagnostic["attempt_id"] == attempt_id:
                    phases = attempt_diagnostic["phases"]
                    if len(phases) < 32:
                        phases.append(
                            {
                                "phase": phase,
                                "elapsed_seconds": round(elapsed, 6),
                            }
                        )
                    break
            if phase in {
                "browser_started",
                "page_loaded",
                "conversion_submitted",
                "media_url_resolved",
                "transfer_started",
            }:
                provider_last_substantive_at[provider] = now
            if phase in {"media_url_resolved", "transfer_started"}:
                transfer_advanced_providers.add(provider)

        def restart_provider(provider: str, *, reason: str, now: float) -> None:
            old_attempt_id = provider_attempt_ids[provider]
            old_process = processes[provider]
            _terminate_process_tree(old_process)
            elapsed = max(0.0, now - started_at)
            attempts.append(
                {
                    "provider": provider,
                    "attempt_id": old_attempt_id,
                    "status": "restarted-after-no-progress",
                    "elapsed_seconds": round(elapsed, 6),
                    "error": reason,
                }
            )
            current_diagnostic = provider_diagnostics[provider]["attempts"][-1]
            current_diagnostic["outcome"] = "restarted"
            current_diagnostic["restart_reason"] = reason
            current_diagnostic["ended_elapsed_seconds"] = round(elapsed, 6)
            provider_attempt_generations[provider] += 1
            provider_restart_counts[provider] += 1
            provider_diagnostics[provider]["restart_count"] = (
                provider_restart_counts[provider]
            )
            restart_events.append(
                {
                    "provider": provider,
                    "reason": reason,
                    "elapsed_seconds": round(elapsed, 6),
                }
            )
            progress_by_provider[provider] = 0
            provider_last_substantive_at[provider] = now
            transfer_advanced_providers.discard(provider)
            completed.discard(provider)
            launch_provider(
                provider,
                generation=provider_attempt_generations[provider],
            )

        try:
            for provider in active_provider_scope:
                launch_provider(provider, generation=0)

            while not (cancel_event is not None and cancel_event.is_set()) and _provider_race_window_open(
                now=time.monotonic(),
                startup_absolute_deadline=startup_absolute_deadline,
                progress_deadline=progress_deadline,
                transfer_leader=transfer_leader,
                transfer_benchmark_started=transfer_benchmark_started_at
                is not None,
                transfer_time_budget_deadline=transfer_time_budget_deadline,
                completed_count=len(completed),
                provider_count=len(processes),
            ):
                try:
                    message = result_queue.get(timeout=0.25)
                except queue_module.Empty:
                    now = time.monotonic()
                    for provider, process in processes.items():
                        if provider in completed or not process.is_alive():
                            continue
                        transferred = _provider_transfer_bytes(
                            provider_dirs[provider]
                        )
                        prior = progress_by_provider[provider]
                        progress_by_provider[provider] = transferred
                        if transferred <= prior:
                            continue
                        diagnostic = provider_diagnostics[provider]
                        diagnostic["last_progress_bytes"] = transferred
                        diagnostic["last_progress_elapsed_seconds"] = round(
                            max(0.0, now - started_at), 6
                        )
                        provider_last_substantive_at[provider] = now
                        transfer_advanced_providers.add(provider)
                        if transferred >= transfer_leader_threshold:
                            # Once a provider is actually transferring, do not
                            # kill a healthy slow download at an arbitrary wall-
                            # clock limit.  From this point onward only a rolling
                            # no-progress timeout can end the transfer.
                            progress_deadline = now + transfer_idle_seconds
                    if (
                        "loader" in processes
                        and "loader" not in completed
                        and processes["loader"].is_alive()
                        and _provider_conversion_active(provider_dirs["loader"], now)
                    ):
                        # Loader.to can spend several minutes converting in the
                        # cloud before a media URL exists. Its heartbeat is
                        # explicit control-plane progress and consumes no media
                        # bandwidth, so keep the warm standby alive without
                        # pretending those bytes are transfer throughput.
                        progress_deadline = max(
                            progress_deadline, now + transfer_idle_seconds
                        )
                    if self.media_kind == "audio":
                        active_for_restart = tuple(
                            provider
                            for provider, process in processes.items()
                            if provider not in completed and process.is_alive()
                        )
                        restart_reasons = _audio_startup_restart_reasons(
                            now=now,
                            started_at=started_at,
                            transfer_leader=transfer_leader,
                            active_providers=active_for_restart,
                            last_substantive_at=provider_last_substantive_at,
                            transfer_advanced_providers=(
                                transfer_advanced_providers
                            ),
                            restart_counts=provider_restart_counts,
                            clean_recovery_started=clean_recovery_started,
                        )
                        if restart_reasons:
                            clean_restart = any(
                                reason
                                == "all-providers-no-transfer-leader-clean-session"
                                for reason in restart_reasons.values()
                            )
                            for provider, reason in restart_reasons.items():
                                restart_provider(
                                    provider,
                                    reason=reason,
                                    now=now,
                                )
                            progress_deadline = max(
                                progress_deadline,
                                now + transfer_idle_seconds,
                            )
                            if clean_restart:
                                clean_recovery_started = True
                                startup_absolute_deadline = min(
                                    startup_absolute_deadline,
                                    now
                                    + _AUDIO_POST_RECOVERY_NO_LEADER_SECONDS,
                                )
                            continue
                    if (
                        transfer_leader is None
                        and transfer_benchmark_started_at is None
                        and any(
                            value >= transfer_leader_threshold
                            for value in progress_by_provider.values()
                        )
                    ):
                        # The first provider to start is not necessarily the
                        # fastest sustained transfer. Keep the startup race open
                        # briefly and compare actual byte growth before giving a
                        # single provider the remaining bandwidth.
                        transfer_benchmark_started_at = now
                        transfer_benchmark_deadline = (
                            now + transfer_benchmark_seconds
                        )
                        transfer_benchmark_baseline = dict(progress_by_provider)
                        progress_deadline = now + transfer_idle_seconds

                    active_providers = [
                        provider
                        for provider, process in processes.items()
                        if provider not in completed and process.is_alive()
                    ]
                    benchmark_finished = (
                        transfer_leader is None
                        and transfer_benchmark_deadline is not None
                        and (
                            now >= transfer_benchmark_deadline
                            or len(active_providers) <= 1
                        )
                    )
                    if benchmark_finished and active_providers:
                        transfer_leader = _select_transfer_leader(
                            active_providers,
                            baseline_bytes=transfer_benchmark_baseline,
                            current_bytes=progress_by_provider,
                        )
                        transfer_benchmark_growth = {
                            provider: max(
                                0,
                                progress_by_provider.get(provider, 0)
                                - transfer_benchmark_baseline.get(provider, 0),
                            )
                            for provider in active_providers
                        }
                        leader_rate_sample_started_at = now
                        leader_rate_sample_bytes = progress_by_provider.get(
                            transfer_leader, 0
                        )
                        for loser, loser_process in processes.items():
                            if loser == transfer_leader or loser in completed:
                                continue
                            if (
                                loser == "loader"
                                and _provider_conversion_active(
                                    provider_dirs[loser], now
                                )
                            ):
                                continue
                            _terminate_process_tree(loser_process)
                            completed.add(loser)
                            attempt = {
                                "provider": loser,
                                "attempt_id": provider_attempt_ids[loser],
                                "status": "cancelled-after-throughput-benchmark",
                                "error": (
                                    f"{transfer_leader} won the "
                                    f"{transfer_benchmark_seconds:.0f}s transfer "
                                    "throughput sample"
                                ),
                            }
                            attempts.append(attempt)
                            current_diagnostic = provider_diagnostics[loser][
                                "attempts"
                            ][-1]
                            current_diagnostic["outcome"] = attempt["status"]
                            current_diagnostic["error"] = attempt["error"]
                            current_diagnostic["ended_elapsed_seconds"] = round(
                                max(0.0, now - started_at), 6
                            )

                    if (
                        transfer_leader is not None
                        and enable_challenge
                        and not challenge_attempted
                        and challenge_deadline is None
                        and leader_rate_sample_started_at is not None
                    ):
                        sample_elapsed = now - leader_rate_sample_started_at
                        expected_total_bytes = _provider_expected_total_bytes(
                            provider_dirs[transfer_leader]
                        )
                        feasibility_sample_ready = (
                            expected_total_bytes is not None
                            and sample_elapsed
                            >= completion_feasibility_window_seconds
                        )
                        slow_rate_sample_ready = (
                            sample_elapsed >= slow_rate_window_seconds
                        )
                        if feasibility_sample_ready or slow_rate_sample_ready:
                            leader_growth = max(
                                0,
                                progress_by_provider.get(transfer_leader, 0)
                                - leader_rate_sample_bytes,
                            )
                            leader_rate = leader_growth / max(sample_elapsed, 0.001)
                            slow_rate_triggered = (
                                slow_rate_sample_ready
                                and leader_rate
                                < slow_rate_floor_bytes_per_second
                            )
                            completion_risk_triggered = (
                                expected_total_bytes is not None
                                and _projected_completion_exceeds_budget(
                                    transferred_bytes=progress_by_provider.get(
                                        transfer_leader, 0
                                    ),
                                    expected_total_bytes=expected_total_bytes,
                                    bytes_per_second=leader_rate,
                                    now=now,
                                    transfer_time_budget_deadline=(
                                        transfer_time_budget_deadline
                                    ),
                                )
                            )
                            if slow_rate_triggered or completion_risk_triggered:
                                challenge_attempted = True
                                challenge_started_at = now
                                challenge_deadline = now + challenge_startup_seconds
                                challenge_sampling_started = False
                                challenge_baseline = {
                                    transfer_leader: progress_by_provider.get(
                                        transfer_leader, 0
                                    )
                                }
                                challenge_audit = {
                                    "triggered": True,
                                    "leader": transfer_leader,
                                    "leader_sample_seconds": sample_elapsed,
                                    "leader_bytes_per_second": leader_rate,
                                    "trigger_reason": (
                                        "projected-completion-exceeds-budget"
                                        if completion_risk_triggered
                                        else "leader-below-rate-floor"
                                    ),
                                    "expected_total_bytes": expected_total_bytes,
                                    "transferred_bytes": progress_by_provider.get(
                                        transfer_leader, 0
                                    ),
                                    "floor_bytes_per_second": (
                                        slow_rate_floor_bytes_per_second
                                    ),
                                    "completion_feasibility_sample_seconds": (
                                        completion_feasibility_window_seconds
                                    ),
                                    "sample_seconds": challenge_sample_seconds,
                                    "startup_seconds": challenge_startup_seconds,
                                    "challengers": [],
                                }
                                for challenger in active_provider_scope:
                                    if challenger == transfer_leader:
                                        continue
                                    if (
                                        challenger == "loader"
                                        and challenger not in completed
                                        and processes[challenger].is_alive()
                                    ):
                                        challenge_baseline[challenger] = (
                                            progress_by_provider.get(challenger, 0)
                                        )
                                        challenge_audit["challengers"].append(
                                            challenger
                                        )
                                        continue
                                    _terminate_process_tree(processes[challenger])
                                    prior_diagnostic = provider_diagnostics[
                                        challenger
                                    ]["attempts"][-1]
                                    if "outcome" not in prior_diagnostic:
                                        prior_diagnostic["outcome"] = (
                                            "restarted-for-slow-rate-challenge"
                                        )
                                        prior_diagnostic[
                                            "ended_elapsed_seconds"
                                        ] = round(max(0.0, now - started_at), 6)
                                    provider_attempt_generations[challenger] += 1
                                    generation = provider_attempt_generations[challenger]
                                    challenger_dir = candidate_root / (
                                        f"{challenger}_challenge_{generation}"
                                    )
                                    challenger_dir.mkdir()
                                    attempt_id = f"{challenger}:{generation}"
                                    challenger_process = context.Process(
                                        target=_provider_worker,
                                        args=(
                                            challenger,
                                            self.config,
                                            candidate,
                                            challenger_dir,
                                            ffmpeg,
                                            ffprobe,
                                            attempt_id,
                                            result_queue,
                                            self.media_kind,
                                        ),
                                        name=(
                                            f"youtube-{challenger}-challenge-"
                                            f"{candidate.video_id}"
                                        ),
                                    )
                                    challenger_process.start()
                                    processes[challenger] = challenger_process
                                    provider_dirs[challenger] = challenger_dir
                                    provider_attempt_ids[challenger] = attempt_id
                                    provider_diagnostics[challenger]["attempts"].append(
                                        {
                                            "attempt_id": attempt_id,
                                            "generation": generation,
                                            "started_elapsed_seconds": round(
                                                max(0.0, now - started_at), 6
                                            ),
                                            "reason": "slow-rate-challenge",
                                            "phases": [],
                                        }
                                    )
                                    progress_by_provider[challenger] = 0
                                    provider_last_substantive_at[challenger] = now
                                    transfer_advanced_providers.discard(challenger)
                                    challenge_baseline[challenger] = 0
                                    completed.discard(challenger)
                                    challenge_audit["challengers"].append(challenger)
                            else:
                                leader_rate_sample_started_at = now
                                leader_rate_sample_bytes = progress_by_provider.get(
                                    transfer_leader, 0
                                )

                    if (
                        challenge_deadline is not None
                        and not challenge_sampling_started
                        and any(
                            provider != transfer_leader
                            and provider not in completed
                            and progress_by_provider.get(provider, 0)
                            >= transfer_leader_threshold
                            for provider in active_provider_scope
                        )
                    ):
                        challenge_sampling_started = True
                        challenge_deadline = now + challenge_sample_seconds
                        if challenge_audit is not None:
                            challenge_audit["media_transfer_started"] = True

                    if challenge_deadline is not None and now >= challenge_deadline:
                        leader_alive = (
                            transfer_leader is not None
                            and transfer_leader not in completed
                            and processes[transfer_leader].is_alive()
                        )
                        active_challengers = [
                            provider
                            for provider in active_provider_scope
                            if provider != transfer_leader
                            and provider not in completed
                            and processes[provider].is_alive()
                        ]
                        challenge_growth = {
                            provider: max(
                                0,
                                progress_by_provider.get(provider, 0)
                                - challenge_baseline.get(provider, 0),
                            )
                            for provider in (
                                [transfer_leader] if transfer_leader else []
                            )
                            + active_challengers
                        }
                        promoted: str | None = None
                        if active_challengers:
                            fastest_challenger = _select_transfer_leader(
                                active_challengers,
                                baseline_bytes=challenge_baseline,
                                current_bytes=progress_by_provider,
                            )
                            if not leader_alive or _challenger_is_materially_faster(
                                leader_growth_bytes=challenge_growth.get(
                                    transfer_leader or "", 0
                                ),
                                challenger_growth_bytes=challenge_growth.get(
                                    fastest_challenger, 0
                                ),
                            ):
                                promoted = fastest_challenger
                        for challenger in active_challengers:
                            if challenger == promoted:
                                continue
                            if (
                                challenger == "loader"
                                and _provider_conversion_active(
                                    provider_dirs[challenger], now
                                )
                            ):
                                continue
                            _terminate_process_tree(processes[challenger])
                            completed.add(challenger)
                            attempt = {
                                "provider": challenger,
                                "attempt_id": provider_attempt_ids[challenger],
                                "status": "cancelled-after-slow-rate-challenge",
                                "error": "challenger did not beat the active transfer",
                            }
                            attempts.append(attempt)
                            current_diagnostic = provider_diagnostics[challenger][
                                "attempts"
                            ][-1]
                            current_diagnostic["outcome"] = attempt["status"]
                            current_diagnostic["error"] = attempt["error"]
                            current_diagnostic["ended_elapsed_seconds"] = round(
                                max(0.0, now - started_at), 6
                            )
                        if promoted is not None and not leader_alive:
                            transfer_leader = promoted
                            leader_rate_sample_started_at = now
                            leader_rate_sample_bytes = progress_by_provider.get(
                                promoted, 0
                            )
                        if challenge_audit is not None:
                            challenge_audit["growth_bytes"] = challenge_growth
                            challenge_audit["promoted_challenger"] = promoted
                            challenge_audit["mode"] = (
                                "hedged-completion-race"
                                if promoted is not None and leader_alive
                                else "challenger-only"
                                if promoted is not None
                                else "leader-retained"
                            )
                            challenge_audit.setdefault(
                                "media_transfer_started", False
                            )
                            if (
                                promoted is None
                                and leader_alive
                                and challenge_audit.get("trigger_reason")
                                == "projected-completion-exceeds-budget"
                                and challenge_started_at is not None
                            ):
                                post_challenge_seconds = max(
                                    0.001, now - challenge_started_at
                                )
                                post_challenge_rate = challenge_growth.get(
                                    transfer_leader or "", 0
                                ) / post_challenge_seconds
                                expected_total = _provider_expected_total_bytes(
                                    provider_dirs[transfer_leader]
                                )
                                still_at_risk = (
                                    expected_total is not None
                                    and _projected_completion_exceeds_budget(
                                        transferred_bytes=progress_by_provider.get(
                                            transfer_leader, 0
                                        ),
                                        expected_total_bytes=expected_total,
                                        bytes_per_second=post_challenge_rate,
                                        now=now,
                                        transfer_time_budget_deadline=(
                                            transfer_time_budget_deadline
                                        ),
                                    )
                                )
                                challenge_audit["post_challenge_bytes_per_second"] = (
                                    post_challenge_rate
                                )
                                challenge_audit["post_challenge_still_at_risk"] = (
                                    still_at_risk
                                )
                                if still_at_risk:
                                    projected_completion_abort = True
                                    progress_deadline = now
                                    challenge_audit["mode"] = (
                                        "candidate-aborted-after-unrecoverable-projection"
                                    )
                        challenge_deadline = None
                    for provider, process in processes.items():
                        if provider not in completed and not process.is_alive():
                            completed.add(provider)
                            attempt = {
                                "provider": provider,
                                "attempt_id": provider_attempt_ids[provider],
                                "status": "worker-exited-without-result",
                                "exit_code": process.exitcode,
                            }
                            attempts.append(attempt)
                            current_diagnostic = provider_diagnostics[provider][
                                "attempts"
                            ][-1]
                            current_diagnostic["outcome"] = attempt["status"]
                            current_diagnostic["exit_code"] = process.exitcode
                            current_diagnostic["ended_elapsed_seconds"] = round(
                                max(0.0, now - started_at), 6
                            )
                    continue
                provider = str(message.get("provider") or "unknown")
                if str(message.get("attempt_id") or "") != provider_attempt_ids.get(
                    provider
                ):
                    continue
                if provider in completed:
                    continue
                if message.get("status") == "heartbeat":
                    phase = str(message.get("phase") or "unknown")
                    heartbeat_at = time.monotonic()
                    record_provider_phase(
                        provider,
                        str(message.get("attempt_id") or ""),
                        phase,
                        heartbeat_at,
                    )
                    if phase in {
                        "browser_started",
                        "page_loaded",
                        "conversion_submitted",
                        "media_url_resolved",
                        "transfer_started",
                    }:
                        progress_deadline = max(
                            progress_deadline,
                            heartbeat_at + transfer_idle_seconds,
                        )
                    continue
                message_asset = message.get("asset")
                terminal_progress = _provider_transfer_bytes(provider_dirs[provider])
                if isinstance(
                    message_asset,
                    (DownloadedYouTubeAsset, DownloadedYouTubeAudioAsset),
                ):
                    terminal_progress = max(
                        terminal_progress,
                        int(message_asset.byte_size),
                    )
                if terminal_progress > int(
                    provider_diagnostics[provider]["last_progress_bytes"]
                ):
                    provider_diagnostics[provider]["last_progress_bytes"] = (
                        terminal_progress
                    )
                    provider_diagnostics[provider][
                        "last_progress_elapsed_seconds"
                    ] = round(max(0.0, time.monotonic() - started_at), 6)
                completed.add(provider)
                attempt = {
                    "provider": provider,
                    "attempt_id": str(message.get("attempt_id") or ""),
                    "status": str(message.get("status") or "failed"),
                    "elapsed_seconds": float(message.get("elapsed_seconds") or 0.0),
                }
                if message.get("error"):
                    attempt["error"] = str(message["error"])[:1200]
                if message.get("error_type"):
                    attempt["error_type"] = str(message["error_type"])
                if message.get("terminal_reason"):
                    attempt["terminal_reason"] = str(message["terminal_reason"])
                if message.get("provider_audit"):
                    attempt["provider_audit"] = list(message["provider_audit"])
                attempts.append(attempt)
                current_diagnostic = provider_diagnostics[provider]["attempts"][-1]
                current_diagnostic["outcome"] = attempt["status"]
                current_diagnostic["ended_elapsed_seconds"] = round(
                    max(0.0, time.monotonic() - started_at), 6
                )
                if attempt.get("error"):
                    current_diagnostic["error"] = attempt["error"]
                message_terminal_reason = terminal_download_rejection_reason(message)
                if message_terminal_reason:
                    terminal_reason = message_terminal_reason
                    break
                asset = message_asset
                if message.get("status") == "success" and isinstance(
                    asset, (DownloadedYouTubeAsset, DownloadedYouTubeAudioAsset)
                ):
                    checked = self._verify_asset(
                        asset.local_path,
                        candidate,
                        ffprobe,
                        staged=asset,
                    )
                    winner = (
                        provider,
                        _bind_download_provider(
                            checked, provider, _provider_page(provider)
                        ),
                    )
                    break

            for process in processes.values():
                _terminate_process_tree(process)

            if winner is None:
                transfer_budget_exceeded = (
                    time.monotonic() >= transfer_time_budget_deadline
                    or projected_completion_abort
                )
                pending = [
                    provider
                    for provider in processes
                    if not any(
                        value.get("provider") == provider
                        and value.get("attempt_id")
                        == provider_attempt_ids.get(provider)
                        for value in attempts
                    )
                ]
                for provider in pending:
                    attempt = {
                        "provider": provider,
                        "attempt_id": provider_attempt_ids[provider],
                        "status": (
                            "cancelled-after-terminal-size-limit"
                            if terminal_reason == DOWNLOAD_SIZE_LIMIT_REASON
                            else "cancelled-after-terminal-video-orientation"
                            if terminal_reason == DOWNLOAD_VIDEO_ORIENTATION_REASON
                            else "cancelled-after-terminal-video-decode-corruption"
                            if terminal_reason == DOWNLOAD_VIDEO_DECODE_REASON
                            else "progress-time-budget-exceeded"
                            if transfer_budget_exceeded
                            else "timeout"
                        ),
                        "error": (
                            "candidate already exceeded the configured size limit"
                            if terminal_reason == DOWNLOAD_SIZE_LIMIT_REASON
                            else "candidate was verified as non-landscape video"
                            if terminal_reason == DOWNLOAD_VIDEO_ORIENTATION_REASON
                            else "candidate video stream failed distributed decode samples"
                            if terminal_reason == DOWNLOAD_VIDEO_DECODE_REASON
                            else "progress-time-budget-exceeded: challenge found no "
                            "provider likely to complete within the remaining budget"
                            if projected_completion_abort
                            else "candidate exceeded the configured transfer opportunity-cost budget"
                            if transfer_budget_exceeded
                            else "provider did not return before the race deadline"
                        ),
                    }
                    attempts.append(attempt)
                    current_diagnostic = provider_diagnostics[provider][
                        "attempts"
                    ][-1]
                    current_diagnostic["outcome"] = attempt["status"]
                    current_diagnostic["error"] = attempt["error"]
                    current_diagnostic["ended_elapsed_seconds"] = round(
                        max(0.0, time.monotonic() - started_at), 6
                    )
                record = {
                    "video_id": candidate.video_id,
                    "winner": None,
                    "provider_scope": list(active_provider_scope),
                    "transfer_leader": transfer_leader,
                    "timeout_policy": {
                        "startup_absolute_seconds": self.config.timeout_seconds,
                        "transfer_absolute_seconds": self.config.max_transfer_seconds,
                        "transfer_opportunity_cost_seconds": (
                            self.config.max_transfer_seconds
                        ),
                        "startup_no_progress_seconds": min(
                            180.0, max(30.0, self.config.timeout_seconds)
                        ),
                        "transfer_idle_seconds": transfer_idle_seconds,
                        "leader_threshold_bytes": transfer_leader_threshold,
                        "throughput_benchmark_seconds": transfer_benchmark_seconds,
                    },
                    "throughput_benchmark_growth_bytes": transfer_benchmark_growth,
                    "slow_rate_challenge": challenge_audit,
                    "terminal_reason": terminal_reason,
                    "startup_recovery": {
                        "clean_session_started": clean_recovery_started,
                        "restart_events": restart_events,
                        "diagnostic_path": (
                            str(diagnostic_path) if diagnostic_path else None
                        ),
                    },
                    "attempts": attempts,
                }
                if terminal_reason:
                    error = _terminal_download_error(
                        terminal_reason,
                        "candidate has a terminal media rejection; remaining "
                        "providers cancelled",
                    )
                else:
                    error = RuntimeError(
                        "all parallel YouTube download providers failed: "
                        + "; ".join(
                            f"{value['provider']}={value['status']}"
                            for value in attempts
                        )
                    )
                setattr(error, "terminal_reason", terminal_reason or "")
                setattr(error, "race_record", record)
                raise error

            provider, staged = winner
            for loser in processes:
                current_attempt_recorded = any(
                    value.get("provider") == loser
                    and value.get("attempt_id")
                    == provider_attempt_ids.get(loser)
                    for value in attempts
                )
                if not current_attempt_recorded:
                    attempt = {
                        "provider": loser,
                        "attempt_id": provider_attempt_ids[loser],
                        "status": "cancelled-after-winner",
                        "error": f"{provider} produced the first FFprobe-verified asset",
                    }
                    attempts.append(attempt)
                    current_diagnostic = provider_diagnostics[loser]["attempts"][-1]
                    current_diagnostic["outcome"] = attempt["status"]
                    current_diagnostic["error"] = attempt["error"]
                    current_diagnostic["ended_elapsed_seconds"] = round(
                        max(0.0, time.monotonic() - started_at), 6
                    )
            destination = assets / self._destination_name(candidate)
            os.replace(staged.local_path, destination)
            verified = self._verify_asset(
                destination, candidate, ffprobe, staged=staged
            )
            verified = _bind_download_provider(
                verified, provider, _provider_page(provider), destination
            )
            return verified, {
                "video_id": candidate.video_id,
                "winner": provider,
                "provider_scope": list(active_provider_scope),
                "transfer_leader": transfer_leader,
                "timeout_policy": {
                    "startup_absolute_seconds": self.config.timeout_seconds,
                    "transfer_absolute_seconds": self.config.max_transfer_seconds,
                    "transfer_opportunity_cost_seconds": (
                        self.config.max_transfer_seconds
                    ),
                    "startup_no_progress_seconds": min(
                        180.0, max(30.0, self.config.timeout_seconds)
                    ),
                    "transfer_idle_seconds": transfer_idle_seconds,
                    "leader_threshold_bytes": transfer_leader_threshold,
                    "throughput_benchmark_seconds": transfer_benchmark_seconds,
                },
                "throughput_benchmark_growth_bytes": transfer_benchmark_growth,
                "slow_rate_challenge": challenge_audit,
                "startup_recovery": {
                    "clean_session_started": clean_recovery_started,
                    "restart_events": restart_events,
                    "diagnostic_path": (
                        str(diagnostic_path) if diagnostic_path else None
                    ),
                },
                "attempts": attempts,
            }
        finally:
            for process in processes.values():
                _terminate_process_tree(process)
            result_queue.close()
            result_queue.join_thread()
            if diagnostic_path is not None:
                try:
                    write_json_atomic(
                        diagnostic_path,
                        {
                            "schema_version": "1.0.0",
                            "media_kind": self.media_kind,
                            "video_id": candidate.video_id,
                            "elapsed_seconds": round(
                                max(0.0, time.monotonic() - started_at), 6
                            ),
                            "winner": winner[0] if winner is not None else None,
                            "transfer_leader": transfer_leader,
                            "terminal_reason": terminal_reason,
                            "policy": {
                                "provider_stall_restart_seconds": (
                                    _AUDIO_PROVIDER_STALL_RESTART_SECONDS
                                ),
                                "no_leader_clean_recovery_seconds": (
                                    _AUDIO_NO_LEADER_CLEAN_RECOVERY_SECONDS
                                ),
                                "clean_recovery_quiet_seconds": (
                                    _AUDIO_CLEAN_RECOVERY_QUIET_SECONDS
                                ),
                                "post_recovery_no_leader_seconds": (
                                    _AUDIO_POST_RECOVERY_NO_LEADER_SECONDS
                                ),
                                "maximum_startup_restarts_per_provider": 1,
                            },
                            "clean_session_started": clean_recovery_started,
                            "restart_events": restart_events,
                            "providers": list(provider_diagnostics.values()),
                            "attempts": attempts,
                        },
                    )
                except Exception:
                    # The verified media result remains authoritative if an
                    # auxiliary diagnostic cannot be persisted.
                    pass
            _cleanup_candidate_race(candidate_root, race_root)


class ParallelYouTubeAudioDownloadBackend(ParallelYouTubeDownloadBackend):
    """Audio-only facade over the shared provider race and recovery scheduler."""

    name = "cross-site-youtube-audio-race+recovery-v2"

    def __init__(self, config: YouTubeAcquisitionConfig) -> None:
        super().__init__(config, media_kind="audio")


def _merge_slot_and_recovery_records(
    video_id: str,
    site_slot_history: Sequence[Mapping[str, Any]],
    recovery_record: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Build one stable audit record from slot attempts and tail recovery."""

    if not site_slot_history and recovery_record is not None:
        merged = dict(recovery_record)
        merged["scheduler_mode"] = "single-candidate-parallel-race"
        return merged

    slot_records = [dict(record) for record in site_slot_history]
    attempts: list[dict[str, Any]] = []
    for record in slot_records:
        slot_provider = str(record.get("site_slot_provider") or "")
        for raw_attempt in record.get("attempts") or ():
            if not isinstance(raw_attempt, Mapping):
                continue
            attempt = dict(raw_attempt)
            attempt.setdefault("site_slot_provider", slot_provider)
            attempts.append(attempt)

    recovery = dict(recovery_record) if recovery_record is not None else None
    if recovery is not None:
        for raw_attempt in recovery.get("attempts") or ():
            if isinstance(raw_attempt, Mapping):
                attempt = dict(raw_attempt)
                attempt.setdefault("phase", "parallel-tail-recovery")
                attempts.append(attempt)

    winner = recovery.get("winner") if recovery is not None else None
    if not winner:
        winner = next(
            (
                record.get("winner")
                for record in reversed(slot_records)
                if record.get("winner")
            ),
            None,
        )
    return {
        "video_id": video_id,
        "winner": winner,
        "scheduler_mode": "cross-video-independent-site-slots",
        "site_slot_providers": [
            str(record.get("site_slot_provider") or "")
            for record in slot_records
        ],
        "site_slot_attempts": slot_records,
        "parallel_tail_recovery": recovery,
        "attempts": attempts,
    }


def _provider_transfer_bytes(provider_dir: Path) -> int:
    """Return current media-transfer bytes without counting directories."""

    total = 0
    duplicate_transfer_races: dict[Path, dict[str, dict[str, int]]] = {}
    try:
        for path in provider_dir.rglob("*"):
            if not path.is_file():
                continue
            name = path.name.casefold()
            if name.endswith(".headers"):
                continue
            if not (
                name.endswith(
                    (
                        ".mp4",
                        ".webm",
                        ".mkv",
                        ".part",
                        ".crdownload",
                        ".download",
                    )
                )
                or ".part." in name
            ):
                continue
            byte_size = max(0, path.stat().st_size)
            transfer_race_root = next(
                (
                    parent
                    for parent in path.parents
                    if parent != provider_dir
                    and ".transfer-race." in parent.name
                ),
                None,
            )
            if transfer_race_root is not None:
                # Clipto's curl, Playwright-request and Python/OpenSSL workers
                # transfer duplicate copies of the same media. Count the most
                # advanced method, not their aggregate, when comparing sites.
                # The curl method may itself contain non-overlapping parallel
                # segments; sum those segments within curl before taking the
                # maximum across the three duplicate Clipto methods.
                method = name.split(".part", 1)[0]
                method_stats = duplicate_transfer_races.setdefault(
                    transfer_race_root, {}
                ).setdefault(method, {"single": 0, "segments": 0})
                if ".segment-" in name and not name.endswith(".headers"):
                    method_stats["segments"] += byte_size
                else:
                    method_stats["single"] = max(
                        method_stats["single"], byte_size
                    )
            else:
                total += byte_size
    except OSError:
        pass
    for methods in duplicate_transfer_races.values():
        total += max(
            (
                max(stats["single"], stats["segments"])
                for stats in methods.values()
            ),
            default=0,
        )
    return total


def _provider_expected_total_bytes(provider_dir: Path) -> int | None:
    """Read the largest exact object size advertised by active Range transfers."""

    totals: list[int] = []
    try:
        for header_path in provider_dir.rglob("*.headers"):
            if not header_path.is_file():
                continue
            headers = header_path.read_text(
                encoding="iso-8859-1", errors="replace"
            )
            for match in re.finditer(
                r"(?im)^content-range:\s*bytes\s+\d+-\d+/(\d+)\s*$",
                headers,
            ):
                total = int(match.group(1))
                if total > 0:
                    totals.append(total)
    except OSError:
        pass
    return max(totals) if totals else None


def _provider_conversion_active(
    provider_dir: Path, now_monotonic: float | None = None
) -> bool:
    """Return whether a Loader.to conversion heartbeat is still fresh."""

    del now_monotonic  # Wall-clock mtime is the cross-process signal available here.
    try:
        heartbeat = next(provider_dir.glob("*.loader-conversion.heartbeat"), None)
        if heartbeat is None or not heartbeat.is_file():
            return False
        return time.time() - heartbeat.stat().st_mtime <= 120.0
    except OSError:
        return False


def _projected_completion_exceeds_budget(
    *,
    transferred_bytes: int,
    expected_total_bytes: int,
    bytes_per_second: float,
    now: float,
    transfer_time_budget_deadline: float,
    safety_fraction: float = 0.85,
) -> bool:
    """Return whether observed throughput is unlikely to finish in budget."""

    if (
        expected_total_bytes <= 0
        or bytes_per_second <= 0
        or transfer_time_budget_deadline <= now
        or not 0.0 < safety_fraction <= 1.0
    ):
        return transfer_time_budget_deadline <= now or (
            expected_total_bytes > max(0, transferred_bytes)
            and bytes_per_second <= 0
        )
    remaining_bytes = max(0, expected_total_bytes - max(0, transferred_bytes))
    if remaining_bytes == 0:
        return False
    projected_seconds = remaining_bytes / bytes_per_second
    available_seconds = transfer_time_budget_deadline - now
    return projected_seconds > available_seconds * safety_fraction


def _provider_race_window_open(
    *,
    now: float,
    startup_absolute_deadline: float,
    progress_deadline: float,
    transfer_leader: str | None,
    transfer_benchmark_started: bool,
    transfer_time_budget_deadline: float,
    completed_count: int,
    provider_count: int,
) -> bool:
    """Keep a healthy transfer alive beyond the provider startup deadline."""

    return (
        (
            transfer_leader is not None
            or transfer_benchmark_started
            or now < startup_absolute_deadline
        )
        and now < progress_deadline
        and now < transfer_time_budget_deadline
        and completed_count < provider_count
    )


def _select_transfer_leader(
    providers: Sequence[str],
    *,
    baseline_bytes: Mapping[str, int],
    current_bytes: Mapping[str, int],
) -> str:
    """Choose sustained throughput first, then total progress, deterministically."""

    if not providers:
        raise ValueError("transfer leader selection requires at least one provider")
    return max(
        providers,
        key=lambda provider: (
            max(
                0,
                int(current_bytes.get(provider, 0))
                - int(baseline_bytes.get(provider, 0)),
            ),
            int(current_bytes.get(provider, 0)),
            -_PROVIDERS.index(provider),
        ),
    )


def _challenger_is_materially_faster(
    *,
    leader_growth_bytes: int,
    challenger_growth_bytes: int,
) -> bool:
    """Avoid promoting a challenger on noise or a marginal speed difference."""

    minimum_challenger_bytes = 1024 * 1024
    return challenger_growth_bytes >= max(
        minimum_challenger_bytes,
        int(max(0, leader_growth_bytes) * 1.5),
    )


@managed_download_worker
def _provider_worker(
    provider: str,
    config: YouTubeAcquisitionConfig,
    candidate: YouTubeCandidate,
    assets_dir: Path,
    ffmpeg: Path,
    ffprobe: Path,
    attempt_id: str | Any,
    result_queue: Any | None = None,
    media_kind: str = "video",
) -> None:
    if result_queue is None:
        # A long-running parent may spawn a fresh Windows child after this
        # module has been updated on disk. Accept the pre-attempt-id calling
        # convention so such a child fails gracefully instead of crashing at
        # process bootstrap. Normal runs always pass an explicit attempt id.
        result_queue = attempt_id
        attempt_id = f"{provider}:legacy"
    started = time.monotonic()

    def emit_phase(phase: str) -> None:
        try:
            result_queue.put(
                {
                    "provider": provider,
                    "attempt_id": attempt_id,
                    "status": "heartbeat",
                    "phase": phase,
                    "elapsed_seconds": time.monotonic() - started,
                }
            )
        except Exception:
            # Diagnostics must never turn a viable provider attempt into a
            # download failure.
            return

    try:
        if media_kind == "audio":
            emit_phase("worker_started")
        backend = _new_provider(provider, config, media_kind=media_kind)
        if media_kind == "audio":
            setattr(backend, "_provider_phase_callback", emit_phase)
        if media_kind == "audio":
            rows = backend.download_audio(
                (candidate,),
                assets_dir=assets_dir,
                ffprobe_path=ffprobe,
            )
        else:
            rows = backend.download(
                (candidate,),
                assets_dir=assets_dir,
                ffmpeg_path=ffmpeg,
                ffprobe_path=ffprobe,
            )
        if not rows:
            failures = list(getattr(backend, "failure_records", ()))
            detail = failures[-1].get("error") if failures else "no verified asset"
            terminal_reason = (
                terminal_download_rejection_reason(failures[-1])
                if failures
                else None
            )
            if terminal_reason:
                raise _terminal_download_error(terminal_reason, str(detail))
            raise RuntimeError(str(detail))
        result_queue.put(
            {
                "provider": provider,
                "attempt_id": attempt_id,
                "status": "success",
                "elapsed_seconds": time.monotonic() - started,
                "asset": rows[0],
                "provider_audit": list(
                    getattr(backend, "transfer_race_records", ())
                ),
            }
        )
    except Exception as exc:
        failure = {
            "provider": provider,
            "attempt_id": attempt_id,
            "status": "failed",
            "elapsed_seconds": time.monotonic() - started,
            "error_type": type(exc).__name__,
            "error": f"{type(exc).__name__}: {str(exc).splitlines()[0]}",
        }
        terminal_reason = terminal_download_rejection_reason(exc)
        if terminal_reason:
            failure["terminal_reason"] = terminal_reason
        result_queue.put(failure)


def _new_provider(
    provider: str,
    config: YouTubeAcquisitionConfig,
    *,
    media_kind: str = "video",
) -> Any:
    if media_kind == "audio":
        if provider == "clipto":
            return CliptoYouTubeAudioDownloadBackend(config)
        if provider == "ssyou":
            return SSYouAudioDownloadBackend(config)
        if provider == "yt1s":
            return Yt1sAudioDownloadBackend(config)
        if provider == "loader":
            return LoaderToAudioDownloadBackend(config)
        raise ValueError(f"unknown YouTube audio download provider: {provider}")
    if provider == "clipto":
        return CliptoBrowserDownloadBackend(config)
    if provider == "ssyou":
        return SSYouBrowserDownloadBackend(config)
    if provider == "yt1s":
        return Yt1sBrowserDownloadBackend(config)
    if provider == "loader":
        return LoaderToBrowserDownloadBackend(config)
    raise ValueError(f"unknown YouTube download provider: {provider}")


def _terminate_process_tree(process: multiprocessing.Process) -> None:
    terminate_download_process_tree(process)


def _cleanup_candidate_race(candidate_root: Path, race_root: Path) -> None:
    """Best-effort cleanup must never invalidate an already verified winner."""
    if candidate_root.parent != race_root or not candidate_root.exists():
        return
    for attempt in range(4):
        try:
            shutil.rmtree(candidate_root)
            return
        except OSError:
            if attempt == 3:
                return
            time.sleep(0.25 * (attempt + 1))


def _require_media_tools(ffmpeg: Path, ffprobe: Path) -> None:
    for name, executable in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)):
        if not executable.is_file():
            raise FileNotFoundError(f"{name} executable does not exist: {executable}")


def _verify_candidate(
    path: Path,
    candidate: YouTubeCandidate,
    config: YouTubeAcquisitionConfig,
    ffprobe: Path,
    *,
    ffmpeg: Path | None = None,
    selected_height: int | None = None,
    audio_strategy: str = "existing-verified",
) -> DownloadedYouTubeAsset:
    return _verify_download(
        path,
        candidate,
        ffprobe,
        ffmpeg=ffmpeg,
        selected_height=selected_height or config.max_height,
        max_bytes=config.max_file_size_bytes,
        min_duration=config.min_duration_seconds,
        max_duration=config.max_duration_seconds,
        require_audio=True,
        audio_strategy=audio_strategy,
    )


def _with_provider(
    asset: DownloadedYouTubeAsset,
    provider: str,
    provider_page: str,
    destination: Path | None = None,
) -> DownloadedYouTubeAsset:
    return DownloadedYouTubeAsset(
        video_id=asset.video_id,
        source_url=asset.source_url,
        source_title=asset.source_title,
        local_path=(destination or asset.local_path).expanduser().resolve(),
        selected_height=asset.selected_height,
        byte_size=asset.byte_size,
        sha256=asset.sha256,
        duration_seconds=asset.duration_seconds,
        width=asset.width,
        height=asset.height,
        audio_stream_count=asset.audio_stream_count,
        audio_strategy=asset.audio_strategy,
        download_provider=provider,
        provider_page=provider_page,
    )


def _with_audio_provider(
    asset: DownloadedYouTubeAudioAsset,
    provider: str,
    provider_page: str,
    destination: Path | None = None,
) -> DownloadedYouTubeAudioAsset:
    return DownloadedYouTubeAudioAsset(
        video_id=asset.video_id,
        source_url=asset.source_url,
        source_title=asset.source_title,
        source_channel=asset.source_channel,
        local_path=(destination or asset.local_path).expanduser().resolve(),
        byte_size=asset.byte_size,
        sha256=asset.sha256,
        duration_seconds=asset.duration_seconds,
        audio_stream_count=asset.audio_stream_count,
        download_provider=provider,
        provider_page=provider_page,
    )


def _bind_download_provider(
    asset: DownloadedYouTubeAsset | DownloadedYouTubeAudioAsset,
    provider: str,
    provider_page: str,
    destination: Path | None = None,
) -> DownloadedYouTubeAsset | DownloadedYouTubeAudioAsset:
    if isinstance(asset, DownloadedYouTubeAudioAsset):
        return _with_audio_provider(asset, provider, provider_page, destination)
    return _with_provider(asset, provider, provider_page, destination)


def _provider_page(provider: str) -> str:
    return {
        "clipto": CLIPTO_YOUTUBE_URL,
        "ssyou": SSYOU_YOUTUBE_URL,
        "yt1s": YT1S_YOUTUBE_URL,
        "loader": LOADER_TO_YOUTUBE_URL,
    }.get(provider, "")


def _failure(
    candidate: YouTubeCandidate, provider: str, exc: BaseException
) -> dict[str, Any]:
    row = {
        "video_id": candidate.video_id,
        "title": candidate.title,
        "provider": provider,
        "error_type": type(exc).__name__,
        "error": str(exc).splitlines()[0][:1200],
    }
    terminal_reason = terminal_download_rejection_reason(exc)
    if terminal_reason:
        row["terminal_reason"] = terminal_reason
    return row
