from __future__ import annotations

import hashlib
import multiprocessing
import os
import queue as queue_module
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlencode, urlparse
from urllib.request import ProxyHandler, Request, build_opener

from auto_video.shot_intelligence.render_tools import (
    VideoDecodeCorruptionError,
    audio_streams,
    media_duration,
    probe_media,
    require_landscape_video_stream,
    sha256_file,
    verify_sampled_video_decode,
    video_streams,
)

from .query_planner import normalize_youtube_search_query
from .process_cleanup import managed_download_worker, terminate_download_process_tree

from .schema import (
    DOWNLOAD_SIZE_LIMIT_REASON,
    DownloadVideoDecodeRejected,
    DownloadVideoOrientationRejected,
    DownloadSizeLimitExceeded,
    DownloadedYouTubeAudioAsset,
    DownloadedYouTubeAsset,
    YouTubeAcquisitionConfig,
    YouTubeCandidate,
    is_download_size_limit_failure,
)


CLIPTO_YOUTUBE_URL = (
    "https://www.clipto.com/zh-TW/media-downloader/youtube-downloader?via=ytb"
)
# Clipto emits both conventional ``720p60`` labels and malformed
# ``720s60``/``480s`` labels for some high-frame-rate YouTube formats.  It may
# also append codec metadata such as ``avc1`` after the closing parenthesis.
_QUALITY = re.compile(
    r"^mp4\s*\((\d+)[ps](?:\d+)?\)(?:\s+[a-z0-9][a-z0-9._+-]*)*$",
    re.IGNORECASE,
)
CLIPTO_TRANSFER_METHODS = ("curl", "playwright-request", "python-openssl")
CLIPTO_PARALLEL_RANGE_MIN_BYTES = 32 * 1024 * 1024
CLIPTO_PARALLEL_RANGE_TARGET_BYTES = 64 * 1024 * 1024
CLIPTO_PARALLEL_RANGE_MAX_SEGMENTS = 4


def _emit_provider_phase(owner: Any, phase: str) -> None:
    """Emit a compact worker phase without coupling backends to the scheduler."""

    callback = getattr(owner, "_provider_phase_callback", None)
    if callable(callback):
        callback(phase)


class PlaywrightYouTubeSearchBackend:
    name = "youtube-browser-search-v1"

    def __init__(self, config: YouTubeAcquisitionConfig) -> None:
        config.validate()
        self.config = config
        self.browser_executable = resolve_browser_executable(config.browser_executable)
        self.failure_records: list[dict[str, Any]] = []
        self.transfer_race_records: list[dict[str, Any]] = []
        self.failure_records: list[dict[str, Any]] = []
        self.last_search_diagnostics: list[dict[str, Any]] = []

    def search(
        self,
        queries: Sequence[str],
        *,
        max_results_per_query: int,
    ) -> tuple[dict[str, Any], ...]:
        sync_playwright = _sync_playwright()
        rows: list[dict[str, Any]] = []
        self.last_search_diagnostics = []
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=str(self.browser_executable),
                headless=self.config.headless,
                **_playwright_proxy_launch_options(),
            )
            context = browser.new_context(locale="en-US", viewport={"width": 1440, "height": 1000})
            try:
                search_timeout_ms = int(
                    min(
                        self.config.search_page_timeout_seconds,
                        self.config.timeout_seconds,
                    )
                    * 1000
                )
                prior_query_failed = False
                for query_index, raw_query in enumerate(queries):
                    query = normalize_youtube_search_query(raw_query)
                    if not query:
                        self.last_search_diagnostics.append(
                            {
                                "query_index": query_index,
                                "original_query": str(raw_query),
                                "effective_query": "",
                                "status": "skipped_invalid_query",
                                "row_count": 0,
                            }
                        )
                        continue
                    page = context.new_page()
                    query_timeout_ms = (
                        min(search_timeout_ms, 20_000)
                        if prior_query_failed
                        else search_timeout_ms
                    )
                    page.set_default_timeout(query_timeout_ms)
                    url = "https://www.youtube.com/results?" + urlencode(
                        {"search_query": query, "hl": "en"}
                    )
                    started_at = time.monotonic()
                    try:
                        _open_youtube_search_results(page, url, query_timeout_ms)
                        for _ in range(4):
                            if page.locator("ytd-video-renderer").count() >= max_results_per_query:
                                break
                            page.mouse.wheel(0, 1800)
                            page.wait_for_timeout(700)
                        found = page.locator("ytd-video-renderer").evaluate_all(
                            """
                            (cards) => cards.map((card, index) => {
                              const title = card.querySelector('a#video-title');
                              const channel = card.querySelector('#channel-name a') ||
                                card.querySelector('ytd-channel-name yt-formatted-string');
                              const duration = card.querySelector(
                                'ytd-thumbnail-overlay-time-status-renderer span'
                              );
                              const image = card.querySelector('ytd-thumbnail img');
                              const description = card.querySelector('#description-text');
                              const badges = Array.from(card.querySelectorAll(
                                'ytd-badge-supported-renderer, badge-shape'
                              )).map((node) => node.innerText || node.textContent || '').join(' ');
                              return {
                                rank: index + 1,
                                title: (title && (title.innerText || title.textContent) || '').trim(),
                                url: title && title.href || '',
                                channel: (channel && (channel.innerText || channel.textContent) || '').trim(),
                                duration_text: (duration && duration.textContent || '').trim(),
                                thumbnail_url: image && (image.currentSrc || image.src) || '',
                                description: (description && description.textContent || '').trim(),
                                badges: badges.trim(),
                              };
                            })
                            """
                        )
                    except Exception as exc:
                        prior_query_failed = True
                        self.last_search_diagnostics.append(
                            {
                                "query_index": query_index,
                                "original_query": str(raw_query),
                                "effective_query": query,
                                "status": "failed",
                                "row_count": 0,
                                "timeout_seconds": query_timeout_ms / 1000.0,
                                "elapsed_seconds": round(time.monotonic() - started_at, 3),
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            }
                        )
                        if "youtube_search_challenge:" in str(exc).casefold():
                            raise
                        continue
                    finally:
                        page.close()
                    selected = found[:max_results_per_query]
                    for item in selected:
                        rows.append({"query": query, **dict(item)})
                    prior_query_failed = False
                    self.last_search_diagnostics.append(
                        {
                            "query_index": query_index,
                            "original_query": str(raw_query),
                            "effective_query": query,
                            "status": "succeeded",
                            "row_count": len(selected),
                            "timeout_seconds": query_timeout_ms / 1000.0,
                            "elapsed_seconds": round(time.monotonic() - started_at, 3),
                        }
                    )
            finally:
                context.close()
                browser.close()
        if not rows:
            errors = [
                value
                for value in self.last_search_diagnostics
                if value.get("status") == "failed"
            ]
            detail = "; ".join(
                f"query_{int(value['query_index']) + 1}={value.get('error', 'unavailable')}"
                for value in errors[:3]
            )
            raise RuntimeError(
                "youtube_search_all_queries_failed"
                + (f": {detail}" if detail else ": no valid query returned results")
            )
        return tuple(rows)


_YOUTUBE_CHALLENGE_MARKERS = (
    "sign in to confirm you’re not a bot",
    "sign in to confirm you're not a bot",
    "unusual traffic",
    "our systems have detected",
    "before you continue to youtube",
    "验证您不是机器人",
    "检测到异常流量",
    "继续前往 youtube 之前",
)


def _youtube_search_challenge(page: Any) -> str | None:
    current_url = str(getattr(page, "url", "") or "").casefold()
    if "consent.youtube.com" in current_url:
        return "consent_page"
    if "google.com/sorry" in current_url or "/sorry/" in current_url:
        return "traffic_challenge"
    try:
        body = page.locator("body").inner_text(timeout=5_000).casefold()
    except Exception:
        return None
    return next((value for value in _YOUTUBE_CHALLENGE_MARKERS if value in body), None)


def _dismiss_youtube_consent(page: Any) -> bool:
    labels = (
        "Reject all",
        "Accept all",
        "I agree",
        "全部拒绝",
        "全部接受",
        "同意",
    )
    for label in labels:
        button = page.get_by_role("button", name=label, exact=True)
        try:
            if button.count() and button.first.is_visible():
                button.first.click(timeout=5_000)
                return True
        except Exception:
            continue
    return False


def _open_youtube_search_results(page: Any, url: str, timeout_ms: int) -> None:
    page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
    challenge = _youtube_search_challenge(page)
    if challenge == "consent_page" or challenge == "before you continue to youtube":
        if _dismiss_youtube_consent(page):
            page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            challenge = _youtube_search_challenge(page)
    if challenge:
        raise RuntimeError(f"youtube_search_challenge: {challenge}")
    try:
        page.locator("a#video-title").first.wait_for(timeout=timeout_ms)
    except Exception as exc:
        challenge = _youtube_search_challenge(page)
        if challenge:
            raise RuntimeError(f"youtube_search_challenge: {challenge}") from exc
        raise RuntimeError(
            f"youtube_search_results_unavailable after {timeout_ms / 1000:.0f}s"
        ) from exc


class CliptoBrowserDownloadBackend:
    name = "clipto-browser-download-v1"

    def __init__(self, config: YouTubeAcquisitionConfig) -> None:
        config.validate()
        self.config = config
        self.browser_executable = resolve_browser_executable(config.browser_executable)
        self.failure_records: list[dict[str, Any]] = []
        self.transfer_race_records: list[dict[str, Any]] = []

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
        ffprobe = ffprobe_path.expanduser().resolve()
        ffmpeg = ffmpeg_path.expanduser().resolve()
        for name, executable in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)):
            if not executable.is_file():
                raise FileNotFoundError(f"{name} executable does not exist: {executable}")

        sync_playwright = _sync_playwright()
        downloaded: list[DownloadedYouTubeAsset] = []
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(
                executable_path=str(self.browser_executable),
                headless=self.config.headless,
                downloads_path=str(assets),
                **_playwright_proxy_launch_options(),
            )
            _emit_provider_phase(self, "browser_started")
            context = browser.new_context(
                accept_downloads=True,
                locale="zh-TW",
                viewport={"width": 1440, "height": 1000},
            )
            try:
                for candidate in candidates:
                    page = context.new_page()
                    page.set_default_timeout(int(self.config.timeout_seconds * 1000))
                    try:
                        try:
                            downloaded.append(
                                self._download_one(
                                    page, candidate, assets, ffmpeg, ffprobe
                                )
                            )
                        except Exception as exc:
                            self.failure_records.append(
                                {
                                    "video_id": candidate.video_id,
                                    "title": candidate.title,
                                    "error_type": type(exc).__name__,
                                    "error": str(exc).splitlines()[0][:800],
                                }
                            )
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
        assets_dir: Path,
        ffmpeg: Path,
        ffprobe: Path,
    ) -> DownloadedYouTubeAsset:
        destination = assets_dir / _asset_filename(candidate)
        if destination.exists():
            return _verify_download(
                destination,
                candidate,
                ffprobe,
                ffmpeg=ffmpeg,
                selected_height=self.config.max_height,
                max_bytes=self.config.max_file_size_bytes,
                min_duration=self.config.min_duration_seconds,
                max_duration=self.config.max_duration_seconds,
                require_audio=True,
                audio_strategy="existing-verified",
            )

        page.goto(CLIPTO_YOUTUBE_URL, wait_until="domcontentloaded")
        _emit_provider_phase(self, "page_loaded")
        source_input = page.locator("input[name=videoUrl]:visible")
        source_input.wait_for()
        # The form exists in server-rendered HTML before React attaches its submit
        # handler. Clicking during that gap performs a plain GET and skips parsing.
        page.wait_for_function(
            """
            () => {
              const button = Array.from(document.querySelectorAll('button[type=submit]'))
                .find((node) => node.offsetParent !== null);
              return !!button && Object.keys(button).some((key) => key.startsWith('__reactProps$'));
            }
            """
        )
        source_input.fill(candidate.url)
        submit = page.locator("button[type=submit]:visible")
        submit.click(no_wait_after=True)
        page.get_by_text("搜尋結果", exact=True).wait_for()
        page.wait_for_function(
            """
            () => {
              const labels = Array.from(document.querySelectorAll('select option'))
                .map((option) => (option.textContent || '').trim());
              const body = document.body.innerText || '';
              return labels.some((value) => /\\b(?:mp4|webm)\\s*\\(\\d+p/i.test(value)) ||
                body.includes('Video parsing failed');
            }
            """
        )
        body_text = page.locator("body").inner_text()
        if "Video parsing failed" in body_text:
            raise RuntimeError(f"Clipto could not parse YouTube video {candidate.video_id}")

        selected_height = self._select_quality(page)
        download_button = page.get_by_role("button", name="下載", exact=True)
        video_transfer = self._trigger_download(page, download_button, candidate)

        video_temporary = destination.with_name(f".{destination.name}.video.part")
        audio_temporary = destination.with_name(f".{destination.name}.audio.part")
        mux_temporary = destination.with_name(f".{destination.stem}.mux.part.mp4")
        temporaries = (video_temporary, audio_temporary, mux_temporary)
        for temporary in temporaries:
            if temporary.exists():
                temporary.unlink()
        try:
            self._save_transfer(
                page,
                video_transfer,
                video_temporary,
                expected_kind="video",
            )
            video_only = _verify_download(
                video_temporary,
                candidate,
                ffprobe,
                selected_height=selected_height,
                max_bytes=self.config.max_file_size_bytes,
                min_duration=self.config.min_duration_seconds,
                max_duration=self.config.max_duration_seconds,
                require_audio=False,
                audio_strategy="pending-audio-check",
            )
            if video_only.audio_stream_count > 0:
                verified = _verify_download(
                    video_temporary,
                    candidate,
                    ffprobe,
                    ffmpeg=ffmpeg,
                    selected_height=selected_height,
                    max_bytes=self.config.max_file_size_bytes,
                    min_duration=self.config.min_duration_seconds,
                    max_duration=self.config.max_duration_seconds,
                    require_audio=True,
                    audio_strategy="embedded",
                )
                os.replace(video_temporary, destination)
                return _relocated_asset(verified, destination)

            audio_transfer = self._download_audio(page, candidate)
            self._save_transfer(
                page,
                audio_transfer,
                audio_temporary,
                expected_kind="audio",
            )
            _verify_audio_download(
                audio_temporary,
                ffprobe,
                max_bytes=self.config.max_file_size_bytes,
            )
            _mux_video_and_audio(
                ffmpeg,
                video_path=video_temporary,
                audio_path=audio_temporary,
                output_path=mux_temporary,
            )
            verified = _verify_download(
                mux_temporary,
                candidate,
                ffprobe,
                ffmpeg=ffmpeg,
                selected_height=selected_height,
                max_bytes=self.config.max_file_size_bytes,
                min_duration=self.config.min_duration_seconds,
                max_duration=self.config.max_duration_seconds,
                require_audio=True,
                audio_strategy="clipto-separate-audio+ffmpeg-mux",
            )
            os.replace(mux_temporary, destination)
            return _relocated_asset(verified, destination)
        except Exception:
            raise
        finally:
            for temporary in temporaries:
                if temporary.exists():
                    temporary.unlink()

    def _download_audio(self, page: Any, candidate: YouTubeCandidate) -> Any:
        page.get_by_role("tab", name="Audio", exact=True).click()
        page.wait_for_timeout(500)
        download_button = page.get_by_role("button", name="下載", exact=True)
        return self._trigger_download(page, download_button, candidate)

    def _trigger_download(
        self,
        page: Any,
        button: Any,
        candidate: YouTubeCandidate,
    ) -> tuple[str, Any]:
        downloads: list[Any] = []
        popups: list[Any] = []
        navigation_requests: list[Any] = []
        media_response_urls: list[str] = []

        def on_download(value: Any) -> None:
            downloads.append(value)

        def on_popup(value: Any) -> None:
            popups.append(value)
            value.on("download", on_download)

        def on_request(value: Any) -> None:
            try:
                if value.is_navigation_request():
                    navigation_requests.append(value)
            except Exception:
                return

        def on_response(value: Any) -> None:
            try:
                response_url = str(value.url)
                content_type = str(
                    value.headers.get("content-type", "")
                ).casefold()
                if not (
                    content_type.startswith("video/")
                    or content_type.startswith("audio/")
                    or "application/octet-stream" in content_type
                ):
                    return
                _validate_download_url(response_url)
                media_response_urls.append(response_url)
            except Exception:
                return

        page.on("download", on_download)
        page.on("popup", on_popup)
        page.context.on("request", on_request)
        page.context.on("response", on_response)
        try:
            button.click(no_wait_after=True)
            deadline = time.monotonic() + self.config.timeout_seconds
            while (
                time.monotonic() < deadline
                and not downloads
                and not popups
                and not media_response_urls
            ):
                page.wait_for_timeout(200)
            if downloads:
                return "browser-download", downloads[0]
            if media_response_urls:
                return "media-url", (None, media_response_urls[-1])
            if popups:
                popup = popups[0]
                popup_event_deadline = min(deadline, time.monotonic() + 5.0)
                while time.monotonic() < popup_event_deadline and not downloads:
                    if popup.url not in {"", "about:blank"}:
                        popup.wait_for_timeout(200)
                    else:
                        popup.wait_for_timeout(100)
                if downloads:
                    return "browser-download", downloads[0]
                while time.monotonic() < deadline and popup.url in {"", "about:blank"}:
                    popup.wait_for_timeout(100)
                popup_url = popup.url
                if urlparse(popup_url).scheme != "https":
                    popup_navigation_urls: list[str] = []
                    for request in navigation_requests:
                        try:
                            if request.frame.page is popup:
                                request_url = str(request.url)
                                if urlparse(request_url).scheme == "https":
                                    popup_navigation_urls.append(request_url)
                        except Exception:
                            continue
                    if popup_navigation_urls:
                        popup_url = popup_navigation_urls[-1]
                if popup_url in {"", "about:blank"}:
                    raise RuntimeError("Clipto opened a download page without a URL")
                return "popup-url", (popup, popup_url)
            raise RuntimeError(
                f"Clipto produced no download or media popup for {candidate.video_id}"
            )
        finally:
            page.remove_listener("download", on_download)
            page.remove_listener("popup", on_popup)
            page.context.remove_listener("request", on_request)
            page.context.remove_listener("response", on_response)
            for popup in popups:
                try:
                    popup.remove_listener("download", on_download)
                except Exception:
                    continue

    def _save_transfer(
        self,
        page: Any,
        transfer: tuple[str, Any],
        destination: Path,
        *,
        expected_kind: str,
    ) -> None:
        kind, value = transfer
        if kind == "browser-download":
            failure = value.failure()
            if failure:
                raise RuntimeError(f"Clipto browser download failed: {failure}")
            value.save_as(destination)
            if destination.stat().st_size > self.config.max_file_size_bytes:
                raise DownloadSizeLimitExceeded(
                    "Clipto browser download exceeds the configured size limit"
                )
            self.transfer_race_records.append(
                {
                    "expected_kind": expected_kind,
                    "winner": "browser-download-event",
                    "attempts": [],
                }
            )
            return
        if kind not in {"popup-url", "media-url"}:
            raise AssertionError(f"unsupported Clipto transfer type: {kind}")
        if isinstance(value, tuple):
            popup, url = value
        else:
            popup = value
            url = popup.url
        cookies = page.context.cookies([url])
        user_agent = page.evaluate("navigator.userAgent")
        try:
            record = _race_clipto_media_transfers(
                url,
                destination,
                cookies=cookies,
                user_agent=str(user_agent),
                expected_kind=expected_kind,
                max_bytes=self.config.max_file_size_bytes,
                timeout_seconds=self.config.timeout_seconds,
                browser_executable=self.browser_executable,
                headless=self.config.headless,
            )
            self.transfer_race_records.append(record)
        finally:
            if popup is not None:
                popup.close()

    def _select_quality(self, page: Any) -> int:
        select = page.locator("select").first
        option_rows = select.locator("option").evaluate_all(
            """
            options => options.map(option => ({
              label: (option.textContent || '').trim(),
              value: option.value || '',
            }))
            """
        )
        chosen = _choose_clipto_quality_option(option_rows, self.config.max_height)
        if chosen is None:
            safe_labels = [
                re.sub(r"\s+", " ", value).strip()[:80]
                for value in select.locator("option").all_inner_texts()
                if re.sub(r"\s+", " ", value).strip()
            ]
            raise RuntimeError(
                f"Clipto returned no MP4 quality options; available={safe_labels[:12]}"
            )
        chosen_height = int(chosen["height"])
        chosen_value = str(chosen["value"])
        if chosen_value and select.input_value() == chosen_value:
            return chosen_height
        current = page.locator("button:visible").filter(has_text=_QUALITY)
        if current.count() != 1:
            raise RuntimeError("Clipto quality selector was not uniquely identifiable")
        current_text = current.inner_text().strip()
        match = _QUALITY.fullmatch(current_text)
        if not chosen_value and match and int(match.group(1)) == chosen_height:
            return chosen_height
        current.click()
        label_pattern = re.compile(
            rf"^{re.escape(str(chosen['label']))}$", re.IGNORECASE
        )
        visible_options = page.locator("[role=option]:visible").filter(
            has_text=label_pattern
        )
        occurrence = int(chosen["occurrence"])
        if visible_options.count() <= occurrence:
            raise RuntimeError(
                "Clipto quality option occurrence was not available: "
                f"label={chosen['label']!r}, occurrence={occurrence}, "
                f"visible_count={visible_options.count()}"
            )
        visible_options.nth(occurrence).click()
        if chosen_value and select.input_value() != chosen_value:
            raise RuntimeError(
                "Clipto quality selector did not retain the requested direct format: "
                f"expected={chosen_value!r}, actual={select.input_value()!r}"
            )
        return chosen_height


class CliptoYouTubeAudioDownloadBackend(CliptoBrowserDownloadBackend):
    """Download only Clipto's audio rendition for a YouTube result."""

    name = "clipto-youtube-audio-only-v1"

    def download_audio(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        assets_dir: Path,
        ffprobe_path: Path,
    ) -> tuple[DownloadedYouTubeAudioAsset, ...]:
        if not candidates:
            return ()
        assets = assets_dir.expanduser().resolve()
        assets.mkdir(parents=True, exist_ok=True)
        ffprobe = ffprobe_path.expanduser().resolve()
        if not ffprobe.is_file():
            raise FileNotFoundError(f"ffprobe executable does not exist: {ffprobe}")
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
            context = browser.new_context(
                accept_downloads=True,
                locale="zh-TW",
                viewport={"width": 1440, "height": 1000},
            )
            try:
                for candidate in candidates:
                    page = context.new_page()
                    page.set_default_timeout(int(self.config.timeout_seconds * 1000))
                    try:
                        downloaded.append(
                            self._download_one_audio(page, candidate, assets, ffprobe)
                        )
                    except Exception as exc:
                        self.failure_records.append(
                            {
                                "video_id": candidate.video_id,
                                "title": candidate.title,
                                "error_type": type(exc).__name__,
                                "error": str(exc).splitlines()[0][:800],
                            }
                        )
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
        assets_dir: Path,
        ffprobe: Path,
    ) -> DownloadedYouTubeAudioAsset:
        destination = assets_dir / _audio_asset_filename(candidate)
        if destination.is_file():
            return _verify_youtube_audio_asset(
                destination, candidate, self.config, ffprobe
            )
        page.goto(CLIPTO_YOUTUBE_URL, wait_until="domcontentloaded")
        _emit_provider_phase(self, "page_loaded")
        source_input = page.locator("input[name=videoUrl]:visible")
        source_input.wait_for()
        page.wait_for_function(
            """
            () => {
              const button = Array.from(document.querySelectorAll('button[type=submit]'))
                .find((node) => node.offsetParent !== null);
              return !!button && Object.keys(button).some((key) => key.startsWith('__reactProps$'));
            }
            """
        )
        source_input.fill(candidate.url)
        page.locator("button[type=submit]:visible").click(no_wait_after=True)
        _emit_provider_phase(self, "conversion_submitted")
        page.get_by_text("鎼滃皨绲愭灉", exact=True).wait_for()
        page.wait_for_function(
            """
            () => {
              const body = document.body.innerText || '';
              return Array.from(document.querySelectorAll('[role=tab],button'))
                .some((node) => (node.textContent || '').trim() === 'Audio') ||
                body.includes('Video parsing failed');
            }
            """
        )
        if "Video parsing failed" in page.locator("body").inner_text():
            raise RuntimeError(f"Clipto could not parse YouTube video {candidate.video_id}")
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.part")
        try:
            transfer = self._download_audio(page, candidate)
            _emit_provider_phase(self, "media_url_resolved")
            _emit_provider_phase(self, "transfer_started")
            self._save_transfer(page, transfer, temporary, expected_kind="audio")
            verified = _verify_youtube_audio_asset(
                temporary, candidate, self.config, ffprobe
            )
            os.replace(temporary, destination)
            return DownloadedYouTubeAudioAsset(
                **{
                    **verified.__dict__,
                    "local_path": destination.resolve(),
                }
            )
        finally:
            temporary.unlink(missing_ok=True)


def _choose_clipto_quality_option(
    options: Sequence[Mapping[str, Any]], max_height: int
) -> dict[str, Any] | None:
    """Prefer a real media URL over Clipto's occasionally inert merge button."""

    choices: list[dict[str, Any]] = []
    occurrences: dict[str, int] = {}
    for option in options:
        label = re.sub(r"\s+", " ", str(option.get("label") or "")).strip()
        match = _QUALITY.fullmatch(label)
        if not match:
            continue
        value = str(option.get("value") or "")
        normalized_label = label.casefold()
        occurrence = occurrences.get(normalized_label, 0)
        occurrences[normalized_label] = occurrence + 1
        itag_text = value.split("_", 1)[0]
        try:
            itag = int(itag_text)
        except ValueError:
            itag = None
        choices.append(
            {
                "height": int(match.group(1)),
                "label": label,
                "value": value,
                "occurrence": occurrence,
                # Live Clipto currently marks raw adaptive streams with an
                # ``undefined`` suffix. They open a signed media URL directly;
                # this backend can fetch audio separately and mux it locally.
                # YouTube itags 18/22 are progressive A/V fallbacks.
                "direct": value.endswith("_undefined") or itag in {18, 22},
            }
        )
    if not choices:
        return None
    bounded = [choice for choice in choices if choice["height"] <= max_height]
    pool = bounded or choices
    direct = [choice for choice in pool if choice["direct"]]
    ranked = direct or pool
    if bounded:
        return max(ranked, key=lambda choice: choice["height"])
    return min(ranked, key=lambda choice: choice["height"])


def resolve_browser_executable(explicit: Path | None = None) -> Path:
    if explicit is not None:
        path = explicit.expanduser().resolve()
        if path.is_file():
            return path
        raise FileNotFoundError(f"browser executable does not exist: {path}")
    configured = os.environ.get("PLAYWRIGHT_CHROMIUM_EXECUTABLE", "").strip()
    if configured:
        path = Path(configured).expanduser().resolve()
        if path.is_file():
            return path
        raise FileNotFoundError(
            f"PLAYWRIGHT_CHROMIUM_EXECUTABLE does not exist: {path}"
        )
    discovered = (
        shutil.which("msedge")
        or shutil.which("google-chrome")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
        or shutil.which("chrome")
    )
    candidates = [
        Path(discovered) if discovered else None,
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        "YouTube/Clipto browser automation requires a supported browser; set "
        "PLAYWRIGHT_CHROMIUM_EXECUTABLE or install Edge, Chrome, or Chromium"
    )


def _sync_playwright() -> Any:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "YouTube/Clipto automation requires playwright; install "
            "auto_video/requirements-web-search.txt in the active Python environment"
        ) from exc
    from .local_browser_runtime import install_local_browser_runtime, install_local_browser_scratch

    install_local_browser_runtime()
    install_local_browser_scratch()
    return sync_playwright


def _visible_text_pattern(page: Any, pattern: re.Pattern[str]) -> Any:
    matches = page.get_by_text(pattern)
    for index in range(matches.count()):
        candidate = matches.nth(index)
        if candidate.is_visible():
            return candidate
    raise RuntimeError(f"Clipto option is not visible: {pattern.pattern}")


def _race_clipto_media_transfers(
    url: str,
    destination: Path,
    *,
    cookies: Sequence[Mapping[str, Any]],
    user_agent: str,
    expected_kind: str,
    max_bytes: int,
    timeout_seconds: float,
    browser_executable: Path,
    headless: bool,
) -> dict[str, Any]:
    """Race curl, a fresh Playwright request context, and Python/OpenSSL."""
    _validate_download_url(url)
    race_root = destination.parent / (
        f".{destination.name}.transfer-race.{uuid.uuid4().hex}"
    )
    race_root.mkdir(parents=True, exist_ok=False)
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    methods = CLIPTO_TRANSFER_METHODS
    processes: dict[str, multiprocessing.Process] = {}
    attempts: list[dict[str, Any]] = []
    winner: tuple[str, Path] | None = None
    started_at = time.monotonic()
    startup_deadline = started_at + min(
        180.0, max(30.0, timeout_seconds)
    )
    progress_deadline = startup_deadline
    progress_by_method = {method: 0 for method in methods}
    transfer_leader: str | None = None
    transfer_threshold = 1024 * 1024
    transfer_idle_seconds = 120.0
    benchmark_seconds = 15.0
    benchmark_started_at: float | None = None
    benchmark_deadline: float | None = None
    benchmark_baseline: dict[str, int] = {}
    benchmark_growth: dict[str, int] = {}
    terminal_reason: str | None = None
    try:
        for method in methods:
            target = race_root / f"{method}.part"
            process = context.Process(
                target=_clipto_transfer_worker,
                args=(
                    method,
                    url,
                    target,
                    tuple(dict(value) for value in cookies),
                    user_agent,
                    expected_kind,
                    max_bytes,
                    timeout_seconds,
                    browser_executable,
                    headless,
                    result_queue,
                ),
                name=f"clipto-{method}-{expected_kind}",
            )
            process.start()
            processes[method] = process
        completed: set[str] = set()
        while (
            (
                transfer_leader is not None
                or benchmark_started_at is not None
                or time.monotonic() < startup_deadline
            )
            and time.monotonic() < progress_deadline
            and len(completed) < len(methods)
        ):
            try:
                message = result_queue.get(timeout=0.2)
            except queue_module.Empty:
                now = time.monotonic()
                for method, process in processes.items():
                    if method in completed or not process.is_alive():
                        continue
                    transferred = _clipto_method_transfer_bytes(race_root, method)
                    prior = progress_by_method[method]
                    progress_by_method[method] = transferred
                    if transferred > prior and transferred >= transfer_threshold:
                        progress_deadline = now + transfer_idle_seconds
                if (
                    transfer_leader is None
                    and benchmark_started_at is None
                    and any(
                        value >= transfer_threshold
                        for value in progress_by_method.values()
                    )
                ):
                    benchmark_started_at = now
                    benchmark_deadline = now + benchmark_seconds
                    benchmark_baseline = dict(progress_by_method)
                    progress_deadline = now + transfer_idle_seconds
                active_methods = [
                    method
                    for method, process in processes.items()
                    if method not in completed and process.is_alive()
                ]
                if (
                    transfer_leader is None
                    and benchmark_deadline is not None
                    and (now >= benchmark_deadline or len(active_methods) <= 1)
                    and active_methods
                ):
                    transfer_leader = _select_clipto_transfer_method(
                        active_methods,
                        baseline_bytes=benchmark_baseline,
                        current_bytes=progress_by_method,
                    )
                    benchmark_growth = {
                        method: max(
                            0,
                            progress_by_method.get(method, 0)
                            - benchmark_baseline.get(method, 0),
                        )
                        for method in active_methods
                    }
                    for loser, loser_process in processes.items():
                        if loser == transfer_leader or loser in completed:
                            continue
                        _terminate_clipto_transfer_tree(loser_process)
                        completed.add(loser)
                        attempts.append(
                            {
                                "method": loser,
                                "status": "cancelled-after-throughput-benchmark",
                                "error": (
                                    f"{transfer_leader} won the "
                                    f"{benchmark_seconds:.0f}s Clipto transfer sample"
                                ),
                            }
                        )
                for method, process in processes.items():
                    if method not in completed and not process.is_alive():
                        completed.add(method)
                        attempts.append(
                            {
                                "method": method,
                                "status": "worker-exited-without-result",
                                "exit_code": process.exitcode,
                            }
                        )
                continue
            method = str(message.get("method") or "unknown")
            if method in completed:
                continue
            completed.add(method)
            attempt = {
                "method": method,
                "status": str(message.get("status") or "failed"),
                "elapsed_seconds": float(message.get("elapsed_seconds") or 0.0),
            }
            if message.get("error"):
                attempt["error"] = str(message["error"])[:1200]
            if message.get("error_type"):
                attempt["error_type"] = str(message["error_type"])
            if message.get("terminal_reason"):
                attempt["terminal_reason"] = str(message["terminal_reason"])
            attempts.append(attempt)
            if is_download_size_limit_failure(message):
                terminal_reason = DOWNLOAD_SIZE_LIMIT_REASON
                break
            path = Path(str(message.get("path") or ""))
            if (
                message.get("status") == "success"
                and path.is_file()
                and 0 < path.stat().st_size <= max_bytes
            ):
                winner = (method, path)
                break
        for process in processes.values():
            _terminate_clipto_transfer_tree(process)
        if winner is None:
            recorded = {str(value.get("method") or "") for value in attempts}
            for method in methods:
                if method not in recorded:
                    attempts.append(
                        {
                            "method": method,
                            "status": (
                                "cancelled-after-terminal-size-limit"
                                if terminal_reason
                                else "timeout"
                            ),
                        }
                    )
            if terminal_reason:
                raise DownloadSizeLimitExceeded(
                    "Clipto media exceeds the configured size limit; "
                    "remaining transfer methods cancelled"
                )
            failure = RuntimeError(
                "all parallel Clipto transfer methods failed: "
                + "; ".join(
                    f"{value['method']}={value['status']}" for value in attempts
                )
            )
            failure.transfer_attempts = attempts
            failure.expected_kind = expected_kind
            raise failure
        method, staged = winner
        recorded = {str(value.get("method") or "") for value in attempts}
        for loser in methods:
            if loser not in recorded:
                attempts.append(
                    {
                        "method": loser,
                        "status": "cancelled-after-winner",
                        "error": f"{method} completed the first valid byte transfer",
                    }
                )
        os.replace(staged, destination)
        return {
            "expected_kind": expected_kind,
            "winner": method,
            "transfer_leader": transfer_leader,
            "timeout_policy": {
                "startup_no_progress_seconds": min(
                    180.0, max(30.0, timeout_seconds)
                ),
                "transfer_absolute_seconds": None,
                "transfer_idle_seconds": transfer_idle_seconds,
                "throughput_benchmark_seconds": benchmark_seconds,
            },
            "throughput_benchmark_growth_bytes": benchmark_growth,
            "attempts": attempts,
        }
    finally:
        for process in processes.values():
            _terminate_clipto_transfer_tree(process)
        result_queue.close()
        result_queue.join_thread()
        _cleanup_clipto_transfer_race(race_root, destination.parent)


@managed_download_worker
def _clipto_transfer_worker(
    method: str,
    url: str,
    destination: Path,
    cookies: Sequence[Mapping[str, Any]],
    user_agent: str,
    expected_kind: str,
    max_bytes: int,
    timeout_seconds: float,
    browser_executable: Path,
    headless: bool,
    result_queue: Any,
) -> None:
    started = time.monotonic()
    try:
        if method == "curl":
            _stream_media_url(
                url,
                destination,
                cookies=cookies,
                user_agent=user_agent,
                expected_kind=expected_kind,
                max_bytes=max_bytes,
                timeout_seconds=timeout_seconds,
            )
        elif method == "playwright-request":
            _stream_media_url_via_fresh_playwright_request(
                url,
                destination,
                cookies=cookies,
                user_agent=user_agent,
                expected_kind=expected_kind,
                max_bytes=max_bytes,
                timeout_seconds=timeout_seconds,
                browser_executable=browser_executable,
                headless=headless,
            )
        elif method == "python-openssl":
            _stream_media_url_via_python_proxy(
                url,
                destination,
                cookies=cookies,
                user_agent=user_agent,
                expected_kind=expected_kind,
                max_bytes=max_bytes,
                timeout_seconds=timeout_seconds,
                prior_errors=(),
            )
        else:
            raise ValueError(f"unknown Clipto transfer method: {method}")
        result_queue.put(
            {
                "method": method,
                "status": "success",
                "elapsed_seconds": time.monotonic() - started,
                "path": str(destination),
            }
        )
    except Exception as exc:
        failure = {
            "method": method,
            "status": "failed",
            "elapsed_seconds": time.monotonic() - started,
            "error_type": type(exc).__name__,
            "error": f"{type(exc).__name__}: {str(exc).splitlines()[0]}",
        }
        if is_download_size_limit_failure(exc):
            failure["terminal_reason"] = DOWNLOAD_SIZE_LIMIT_REASON
        result_queue.put(failure)


def _clipto_method_transfer_bytes(race_root: Path, method: str) -> int:
    """Measure one internal Clipto path without counting headers or logs."""

    sizes: list[int] = []
    segment_sizes: list[int] = []
    try:
        for path in race_root.glob(f"{method}.part*"):
            if not path.is_file() or path.name.endswith(".headers"):
                continue
            byte_size = max(0, path.stat().st_size)
            if ".segment-" in path.name:
                segment_sizes.append(byte_size)
            else:
                sizes.append(byte_size)
    except OSError:
        pass
    return max([*sizes, sum(segment_sizes)], default=0)


def _select_clipto_transfer_method(
    methods: Sequence[str],
    *,
    baseline_bytes: Mapping[str, int],
    current_bytes: Mapping[str, int],
) -> str:
    if not methods:
        raise ValueError("Clipto transfer selection requires at least one method")
    return max(
        methods,
        key=lambda method: (
            max(
                0,
                int(current_bytes.get(method, 0))
                - int(baseline_bytes.get(method, 0)),
            ),
            int(current_bytes.get(method, 0)),
            -CLIPTO_TRANSFER_METHODS.index(method),
        ),
    )


def _terminate_clipto_transfer_tree(process: multiprocessing.Process) -> None:
    terminate_download_process_tree(process)


def _cleanup_clipto_transfer_race(race_root: Path, parent: Path) -> None:
    if race_root.parent != parent or not race_root.exists():
        return
    for attempt in range(4):
        try:
            shutil.rmtree(race_root)
            return
        except OSError:
            if attempt == 3:
                return
            time.sleep(0.25 * (attempt + 1))


def _stream_media_url(
    url: str,
    destination: Path,
    *,
    cookies: Sequence[Mapping[str, Any]],
    user_agent: str,
    expected_kind: str,
    max_bytes: int,
    timeout_seconds: float,
) -> None:
    _validate_download_url(url)
    curl = shutil.which("curl.exe") or shutil.which("curl")
    if not curl:
        raise RuntimeError("Clipto popup transfer requires curl on PATH")
    system_proxy = _windows_system_proxy()
    cookie_header = "; ".join(
        f"{str(cookie.get('name') or '')}={str(cookie.get('value') or '')}"
        for cookie in cookies
        if str(cookie.get("name") or "") and str(cookie.get("value") or "")
    )
    common_command = [
        str(curl),
        "--fail",
        "--location",
        # GoogleVideo signed URLs are occasionally rejected by the Windows
        # Schannel/HTTP2 path when reached through the local VPN proxy.  Pin
        # the media transfer to the broadly compatible HTTP/1.1 + TLS 1.2
        # path and avoid an unrelated Windows revocation lookup failure.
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
        # Do not let a signed media request sit on a dead connection for the
        # entire acquisition timeout. A stalled Clipto audio request used to
        # consume the full timeout and was then repeated as a Range request.
        "--speed-limit",
        "1024",
        "--speed-time",
        "20",
        "--user-agent",
        user_agent,
        "--referer",
        CLIPTO_YOUTUBE_URL,
        "--header",
        "Accept: video/*,audio/*,application/octet-stream;q=0.9,*/*;q=0.1",
        "--header",
        "Accept-Encoding: identity",
    ]
    if cookie_header:
        common_command.extend(["--cookie", cookie_header])
    if system_proxy:
        parsed_proxy = urlparse(system_proxy)
        # Clash/V2Ray-style local VPN ports commonly expose a mixed
        # HTTP+SOCKS listener.  GoogleVideo occasionally resets the Schannel
        # TLS tunnel created through HTTP CONNECT, while the same route is
        # stable through SOCKS5 with remote DNS resolution.
        common_command.extend(
            [
                "--socks5-hostname",
                f"{parsed_proxy.hostname}:{parsed_proxy.port}",
            ]
        )

    # A small, bounded set of parallel byte ranges can aggregate throughput on
    # hosts that throttle each connection.  Probe Range support first and fall
    # back to the continuous transfer whenever the URL or proxy does not honor
    # exact byte ranges.  The low segment cap also limits pressure on signed
    # media URLs and the local proxy.
    chunk_bytes = max_bytes
    per_chunk_timeout = max(30, int(timeout_seconds))
    offset = 0
    total_size: int | None = None
    if destination.exists():
        destination.unlink()
    chunk_path = destination.with_name(destination.name + ".range")
    header_path = destination.with_name(destination.name + ".headers")
    normalized_type = ""
    try:
        segmented_complete = False
        try:
            segmented_type = _stream_media_url_parallel_ranges(
                url,
                destination,
                common_command=common_command,
                expected_kind=expected_kind,
                max_bytes=max_bytes,
                timeout_seconds=timeout_seconds,
            )
        except (RuntimeError, OSError):
            # Range support can vary across CDNs and proxies. A failed
            # segmented attempt is an optimization miss, not an acquisition
            # failure, so cleanly retry through the proven continuous path.
            if destination.exists():
                destination.unlink()
        else:
            if segmented_type is not None:
                normalized_type = segmented_type
                offset = destination.stat().st_size
                total_size = offset
                segmented_complete = True

        if not segmented_complete:
            try:
                normalized_type = _stream_media_url_without_range(
                    url,
                    destination,
                    common_command=common_command,
                    chunk_path=chunk_path,
                    header_path=header_path,
                    expected_kind=expected_kind,
                    max_bytes=max_bytes,
                    timeout_seconds=timeout_seconds,
                )
            except RuntimeError as whole_object_error:
                for temporary in (destination, chunk_path, header_path):
                    if temporary.exists():
                        temporary.unlink()
                # A timeout/stall or an authorization failure will not be repaired
                # by immediately repeating the same signed URL with Range. Return
                # to _save_transfer so its browser-context request can reuse the
                # working Chromium network path instead.
                error_text = str(whole_object_error)
                if "curl=28" in error_text or "http=403" in error_text:
                    raise
            else:
                offset = destination.stat().st_size
                total_size = offset
        while total_size is None or offset < total_size:
            if offset >= max_bytes:
                raise DownloadSizeLimitExceeded(
                    f"Clipto {expected_kind} download exceeds the size limit"
                )
            range_end = min(offset + chunk_bytes - 1, max_bytes - 1)
            completed = False
            last_error = "unknown"
            for attempt in range(1, 5):
                for temporary in (chunk_path, header_path):
                    if temporary.exists():
                        temporary.unlink()
                command = [
                    *common_command,
                    "--max-time",
                    str(per_chunk_timeout),
                    "--max-filesize",
                    str(min(chunk_bytes, max_bytes - offset)),
                    "--range",
                    f"{offset}-{range_end}",
                    "--dump-header",
                    str(header_path),
                    "--output",
                    str(chunk_path),
                    "--write-out",
                    "%{http_code}\n%{url_effective}\n%{content_type}\n%{size_download}",
                    url,
                ]
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                metadata = result.stdout.splitlines()
                http_code = metadata[-4] if len(metadata) >= 4 else "unknown"
                effective_url = metadata[-3] if len(metadata) >= 3 else ""
                content_type = metadata[-2] if len(metadata) >= 2 else ""
                effective_host = (
                    urlparse(effective_url).hostname or "unknown"
                ).casefold()
                last_error = (
                    f"curl={result.returncode}; http={http_code}; "
                    f"host={effective_host[:253]}"
                )
                if effective_url:
                    _validate_download_url(effective_url)
                normalized_type = content_type.split(";", 1)[0].casefold()
                content_range = _read_content_range(header_path)
                chunk_size = chunk_path.stat().st_size if chunk_path.is_file() else 0

                if result.returncode == 0 and http_code == "200":
                    if offset != 0:
                        raise RuntimeError(
                            "Clipto range resume was ignored after partial transfer"
                        )
                    if chunk_size <= 0:
                        raise ValueError(f"Clipto {expected_kind} produced an empty response")
                    os.replace(chunk_path, destination)
                    offset = destination.stat().st_size
                    total_size = offset
                    completed = True
                    break

                if (
                    result.returncode == 0
                    and http_code == "206"
                    and content_range is not None
                    and chunk_size > 0
                ):
                    response_start, response_end, response_total = content_range
                    if response_start != offset:
                        raise RuntimeError("Clipto returned a mismatched byte range")
                    expected_max = response_end - response_start + 1
                    if chunk_size > expected_max:
                        raise RuntimeError("Clipto returned an oversized byte range")
                    if response_total > max_bytes:
                        raise DownloadSizeLimitExceeded(
                            f"Clipto {expected_kind} download exceeds the size limit"
                        )
                    with destination.open("ab") as output_stream, chunk_path.open("rb") as input_stream:
                        shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
                    offset += chunk_size
                    total_size = response_total
                    completed = True
                    break

                if http_code == "403":
                    break
                if attempt < 4:
                    time.sleep(min(2.0 * attempt, 6.0))
            if not completed:
                raise RuntimeError(
                    f"Clipto {expected_kind} ranged transfer failed after retries; {last_error}"
                )
    finally:
        for temporary in (chunk_path, header_path):
            if temporary.exists():
                temporary.unlink()

    if not (
        normalized_type.startswith(("video/", "audio/"))
        or normalized_type == "application/octet-stream"
    ):
        raise ValueError(
            f"Clipto {expected_kind} URL returned unsupported MIME type: {normalized_type}"
        )
    if not destination.is_file() or destination.stat().st_size <= 0:
        raise ValueError(f"Clipto {expected_kind} download produced an empty file")
    if destination.stat().st_size > max_bytes:
        raise DownloadSizeLimitExceeded(
            f"Clipto {expected_kind} download exceeds the size limit"
        )


def _plan_parallel_byte_ranges(
    total_size: int,
    *,
    target_segment_bytes: int = CLIPTO_PARALLEL_RANGE_TARGET_BYTES,
    max_segments: int = CLIPTO_PARALLEL_RANGE_MAX_SEGMENTS,
) -> tuple[tuple[int, int], ...]:
    """Return complete, non-overlapping inclusive ranges for one media object."""

    if total_size <= 0:
        raise ValueError("parallel byte-range planning requires a positive size")
    if target_segment_bytes <= 0 or max_segments <= 0:
        raise ValueError("parallel byte-range planning limits must be positive")
    segment_count = min(
        max_segments,
        max(1, (total_size + target_segment_bytes - 1) // target_segment_bytes),
    )
    base_size, remainder = divmod(total_size, segment_count)
    ranges: list[tuple[int, int]] = []
    start = 0
    for index in range(segment_count):
        length = base_size + (1 if index < remainder else 0)
        end = start + length - 1
        ranges.append((start, end))
        start = end + 1
    return tuple(ranges)


def _stream_media_url_parallel_ranges(
    url: str,
    destination: Path,
    *,
    common_command: Sequence[str],
    expected_kind: str,
    max_bytes: int,
    timeout_seconds: float,
    provider_label: str = "Clipto",
    on_segments_started: Any | None = None,
) -> str | None:
    """Download a Range-capable media URL in a few parallel byte segments.

    ``None`` means the object is too small or the endpoint does not advertise
    exact Range semantics; callers should use the normal continuous transfer.
    Runtime failures after segmentation starts are safe to retry continuously.
    """

    probe_path = destination.with_name(destination.name + ".segment-probe")
    probe_headers = destination.with_name(
        destination.name + ".segment-probe.headers"
    )
    assembled_path = destination.with_name(destination.name + ".segments-assembled")
    segment_paths: list[Path] = []
    header_paths: list[Path] = []
    processes: list[subprocess.Popen[str]] = []
    for temporary in (probe_path, probe_headers, assembled_path):
        if temporary.exists():
            temporary.unlink()
    try:
        probe_command = [
            *common_command,
            "--max-time",
            str(max(15, min(30, int(timeout_seconds)))),
            "--max-filesize",
            "1024",
            "--range",
            "0-0",
            "--dump-header",
            str(probe_headers),
            "--output",
            str(probe_path),
            url,
        ]
        probe = subprocess.run(
            probe_command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        content_range = _read_content_range(probe_headers)
        if (
            probe.returncode != 0
            or content_range is None
            or content_range[0:2] != (0, 0)
            or not probe_path.is_file()
            or probe_path.stat().st_size != 1
        ):
            return None
        total_size = content_range[2]
        if total_size > max_bytes:
            raise DownloadSizeLimitExceeded(
                f"{provider_label} {expected_kind} download exceeds the size limit"
            )
        if total_size < CLIPTO_PARALLEL_RANGE_MIN_BYTES:
            return None
        normalized_type = _read_last_header_value(
            probe_headers, "content-type"
        ).split(";", 1)[0].casefold()
        if not (
            normalized_type.startswith(("video/", "audio/"))
            or normalized_type == "application/octet-stream"
        ):
            raise ValueError(
                f"{provider_label} {expected_kind} URL returned unsupported MIME type: "
                f"{normalized_type}"
            )

        ranges = _plan_parallel_byte_ranges(total_size)
        if len(ranges) <= 1:
            return None
        if on_segments_started is not None:
            on_segments_started()
        for index, (start, end) in enumerate(ranges):
            segment_path = destination.with_name(
                f"{destination.name}.segment-{index:03d}"
            )
            segment_headers = destination.with_name(
                f"{destination.name}.segment-{index:03d}.headers"
            )
            for temporary in (segment_path, segment_headers):
                if temporary.exists():
                    temporary.unlink()
            segment_paths.append(segment_path)
            header_paths.append(segment_headers)
            command = [
                *common_command,
                "--max-time",
                "0",
                "--max-filesize",
                str(end - start + 1),
                "--range",
                f"{start}-{end}",
                "--dump-header",
                str(segment_headers),
                "--output",
                str(segment_path),
                url,
            ]
            processes.append(
                subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            )

        pending = set(range(len(processes)))
        errors: list[str] = []
        while pending:
            for index in tuple(pending):
                process = processes[index]
                return_code = process.poll()
                if return_code is None:
                    continue
                _stdout, stderr = process.communicate()
                pending.remove(index)
                if return_code != 0:
                    errors.append(
                        f"segment={index}; curl={return_code}; "
                        f"error={stderr.strip()[:300]}"
                    )
            if errors:
                break
            if pending:
                time.sleep(0.2)
        if errors:
            raise RuntimeError(
                f"{provider_label} {expected_kind} parallel ranged transfer failed; "
                + "; ".join(errors)
            )

        for index, ((start, end), segment_path, segment_headers) in enumerate(
            zip(ranges, segment_paths, header_paths)
        ):
            response_range = _read_content_range(segment_headers)
            expected_size = end - start + 1
            actual_size = segment_path.stat().st_size if segment_path.is_file() else 0
            if response_range != (start, end, total_size) or actual_size != expected_size:
                raise RuntimeError(
                    f"{provider_label} {expected_kind} returned invalid parallel "
                    f"segment {index}; "
                    f"range={response_range}; bytes={actual_size}; expected={expected_size}"
                )

        with assembled_path.open("wb") as output_stream:
            for segment_path in segment_paths:
                with segment_path.open("rb") as input_stream:
                    shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)
        if assembled_path.stat().st_size != total_size:
            raise RuntimeError(
                f"{provider_label} {expected_kind} parallel range assembly size mismatch"
            )
        os.replace(assembled_path, destination)
        return normalized_type
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2.0)
        for temporary in (
            probe_path,
            probe_headers,
            assembled_path,
            *segment_paths,
            *header_paths,
        ):
            if temporary.exists():
                temporary.unlink()


def _stream_media_url_via_playwright_request(
    page: Any,
    url: str,
    destination: Path,
    *,
    user_agent: str,
    expected_kind: str,
    max_bytes: int,
    timeout_seconds: float,
    prior_error: Exception,
) -> None:
    _validate_download_url(url)
    response = page.context.request.get(
        url,
        headers={
            "User-Agent": user_agent,
            "Referer": CLIPTO_YOUTUBE_URL,
            "Accept": "video/*,audio/*,application/octet-stream;q=0.9,*/*;q=0.1",
            "Accept-Encoding": "identity",
        },
        timeout=max(30_000, int(timeout_seconds * 1000)),
        fail_on_status_code=False,
    )
    status = int(response.status)
    content_type = str(response.headers.get("content-type") or "")
    normalized_type = content_type.split(";", 1)[0].casefold()
    if status not in {200, 206}:
        raise RuntimeError(
            "Clipto browser-context media transfer failed after curl fallback; "
            f"status={status}; curl_error={prior_error}"
        )
    if not (
        normalized_type.startswith(("video/", "audio/"))
        or normalized_type == "application/octet-stream"
    ):
        raise ValueError(
            f"Clipto {expected_kind} browser-context transfer returned unsupported "
            f"MIME type: {normalized_type}"
        )
    declared_length = response.headers.get("content-length")
    if declared_length:
        try:
            if int(declared_length) > max_bytes:
                raise DownloadSizeLimitExceeded(
                    f"Clipto {expected_kind} download exceeds the size limit"
                )
        except ValueError as exc:
            if "exceeds" in str(exc):
                raise
    payload = response.body()
    if not payload:
        raise ValueError(f"Clipto {expected_kind} browser-context transfer is empty")
    if len(payload) > max_bytes:
        raise DownloadSizeLimitExceeded(
            f"Clipto {expected_kind} download exceeds the size limit"
        )
    destination.write_bytes(payload)


def _stream_media_url_via_fresh_playwright_request(
    url: str,
    destination: Path,
    *,
    cookies: Sequence[Mapping[str, Any]],
    user_agent: str,
    expected_kind: str,
    max_bytes: int,
    timeout_seconds: float,
    browser_executable: Path,
    headless: bool,
) -> None:
    _validate_download_url(url)
    cookie_header = "; ".join(
        f"{str(cookie.get('name') or '')}={str(cookie.get('value') or '')}"
        for cookie in cookies
        if str(cookie.get("name") or "") and str(cookie.get("value") or "")
    )
    headers = {
        "User-Agent": user_agent,
        "Referer": CLIPTO_YOUTUBE_URL,
        "Accept": "video/*,audio/*,application/octet-stream;q=0.9,*/*;q=0.1",
        "Accept-Encoding": "identity",
    }
    if cookie_header:
        headers["Cookie"] = cookie_header
    sync_playwright = _sync_playwright()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=str(browser_executable),
            headless=headless,
            **_playwright_proxy_launch_options(),
        )
        context = browser.new_context()
        try:
            response = context.request.get(
                url,
                headers=headers,
                timeout=max(30_000, int(timeout_seconds * 1000)),
                fail_on_status_code=False,
            )
            _write_playwright_response(
                response,
                destination,
                expected_kind=expected_kind,
                max_bytes=max_bytes,
            )
        finally:
            context.close()
            browser.close()


def _write_playwright_response(
    response: Any,
    destination: Path,
    *,
    expected_kind: str,
    max_bytes: int,
) -> None:
    if getattr(response, "url", None):
        _validate_download_url(str(response.url))
    status = int(response.status)
    normalized_type = str(response.headers.get("content-type") or "").split(
        ";", 1
    )[0].casefold()
    if status not in {200, 206}:
        raise RuntimeError(f"Clipto Playwright request returned HTTP {status}")
    if not (
        normalized_type.startswith(("video/", "audio/"))
        or normalized_type == "application/octet-stream"
    ):
        raise ValueError(
            f"Clipto {expected_kind} Playwright request returned unsupported "
            f"MIME type: {normalized_type}"
        )
    declared_length = response.headers.get("content-length")
    if declared_length and int(declared_length) > max_bytes:
        raise DownloadSizeLimitExceeded(
            f"Clipto {expected_kind} download exceeds the size limit"
        )
    payload = response.body()
    if not payload:
        raise ValueError(f"Clipto {expected_kind} Playwright request is empty")
    if len(payload) > max_bytes:
        raise DownloadSizeLimitExceeded(
            f"Clipto {expected_kind} download exceeds the size limit"
        )
    destination.write_bytes(payload)


def _stream_media_url_via_python_proxy(
    url: str,
    destination: Path,
    *,
    cookies: Sequence[Mapping[str, Any]],
    user_agent: str,
    expected_kind: str,
    max_bytes: int,
    timeout_seconds: float,
    prior_errors: Sequence[Exception],
) -> None:
    _validate_download_url(url)
    proxy = _windows_system_proxy()
    if not proxy:
        raise RuntimeError(
            "Clipto Python/OpenSSL fallback requires an explicit Windows proxy; "
            f"prior_errors={[str(value) for value in prior_errors]}"
        )
    cookie_header = "; ".join(
        f"{str(cookie.get('name') or '')}={str(cookie.get('value') or '')}"
        for cookie in cookies
        if str(cookie.get("name") or "") and str(cookie.get("value") or "")
    )
    headers = {
        "User-Agent": user_agent,
        "Referer": CLIPTO_YOUTUBE_URL,
        "Accept": "video/*,audio/*,application/octet-stream;q=0.9,*/*;q=0.1",
        "Accept-Encoding": "identity",
    }
    if cookie_header:
        headers["Cookie"] = cookie_header
    opener = build_opener(ProxyHandler({"http": proxy, "https": proxy}))
    request = Request(url, headers=headers, method="GET")
    temporary = destination.with_name(destination.name + ".urllib")
    if temporary.exists():
        temporary.unlink()
    try:
        with opener.open(request, timeout=max(30.0, timeout_seconds)) as response:
            status = int(getattr(response, "status", 200))
            content_type = str(response.headers.get("Content-Type") or "")
            normalized_type = content_type.split(";", 1)[0].casefold()
            if status not in {200, 206}:
                raise RuntimeError(
                    f"Clipto Python/OpenSSL transfer returned HTTP {status}"
                )
            if not (
                normalized_type.startswith(("video/", "audio/"))
                or normalized_type == "application/octet-stream"
            ):
                raise ValueError(
                    f"Clipto {expected_kind} Python/OpenSSL transfer returned "
                    f"unsupported MIME type: {normalized_type}"
                )
            declared_length = response.headers.get("Content-Length")
            if declared_length and int(declared_length) > max_bytes:
                raise DownloadSizeLimitExceeded(
                    f"Clipto {expected_kind} download exceeds the size limit"
                )
            received = 0
            with temporary.open("wb") as output_stream:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    received += len(chunk)
                    if received > max_bytes:
                        raise DownloadSizeLimitExceeded(
                            f"Clipto {expected_kind} download exceeds the size limit"
                        )
                    output_stream.write(chunk)
        if received <= 0:
            raise ValueError(f"Clipto {expected_kind} Python/OpenSSL transfer is empty")
        os.replace(temporary, destination)
    except Exception as exc:
        if temporary.exists():
            temporary.unlink()
        if isinstance(exc, ValueError):
            raise
        raise RuntimeError(
            "Clipto Python/OpenSSL proxy transfer failed after curl and Playwright "
            f"fallbacks: {type(exc).__name__}: {exc}; "
            f"prior_errors={[str(value) for value in prior_errors]}"
        ) from exc


def _stream_media_url_without_range(
    url: str,
    destination: Path,
    *,
    common_command: Sequence[str],
    chunk_path: Path,
    header_path: Path,
    expected_kind: str,
    max_bytes: int,
    timeout_seconds: float,
) -> str:
    for temporary in (chunk_path, header_path):
        if temporary.exists():
            temporary.unlink()
    command = [
        *common_command,
        # A healthy slow transfer must not be killed by a fixed wall-clock
        # limit. curl's --speed-limit/--speed-time pair above still terminates
        # a genuinely stalled connection.
        "--max-time",
        "0",
        "--max-filesize",
        str(max_bytes),
        "--dump-header",
        str(header_path),
        "--output",
        str(chunk_path),
        "--write-out",
        "%{http_code}\n%{url_effective}\n%{content_type}\n%{size_download}",
        url,
    ]
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    metadata = result.stdout.splitlines()
    http_code = metadata[-4] if len(metadata) >= 4 else "unknown"
    effective_url = metadata[-3] if len(metadata) >= 3 else ""
    content_type = metadata[-2] if len(metadata) >= 2 else ""
    effective_host = (urlparse(effective_url).hostname or "unknown").casefold()
    if effective_url:
        _validate_download_url(effective_url)
    chunk_size = chunk_path.stat().st_size if chunk_path.is_file() else 0
    content_range = _read_content_range(header_path)
    complete_206 = (
        http_code == "206"
        and content_range is not None
        and content_range[0] == 0
        and content_range[1] + 1 == content_range[2] == chunk_size
    )
    if result.returncode != 0 or (http_code != "200" and not complete_206):
        raise RuntimeError(
            f"Clipto {expected_kind} whole-object transfer fallback failed; "
            f"curl={result.returncode}; http={http_code}; host={effective_host[:253]}"
        )
    if chunk_size <= 0:
        raise ValueError(f"Clipto {expected_kind} produced an empty response")
    if chunk_size > max_bytes:
        raise DownloadSizeLimitExceeded(
            f"Clipto {expected_kind} download exceeds the size limit"
        )
    os.replace(chunk_path, destination)
    return content_type.split(";", 1)[0].casefold()


def _read_content_range(header_path: Path) -> tuple[int, int, int] | None:
    if not header_path.is_file():
        return None
    headers = header_path.read_text(encoding="iso-8859-1", errors="replace")
    matches = re.findall(
        r"(?im)^content-range:\s*bytes\s+(\d+)-(\d+)/(\d+)\s*$",
        headers,
    )
    if not matches:
        return None
    start, end, total = matches[-1]
    return int(start), int(end), int(total)


def _read_last_header_value(header_path: Path, name: str) -> str:
    if not header_path.is_file():
        return ""
    headers = header_path.read_text(encoding="iso-8859-1", errors="replace")
    matches = re.findall(
        rf"(?im)^{re.escape(name)}:\s*([^\r\n]+)\s*$",
        headers,
    )
    return matches[-1].strip() if matches else ""


def _validate_download_url(url: str) -> None:
    parsed = urlparse(url)
    host = (parsed.hostname or "").casefold()
    allowed = any(
        host == suffix or host.endswith("." + suffix)
        for suffix in ("googlevideo.com", "clipto.com")
    )
    if parsed.scheme != "https" or not allowed:
        safe_host = host[:253] if host else "<missing>"
        raise ValueError(
            "Clipto download redirected to an unsupported host: " + safe_host
        )


def _windows_system_proxy() -> str | None:
    if os.name != "nt":
        return None
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as key:
            enabled = int(winreg.QueryValueEx(key, "ProxyEnable")[0])
            raw = str(winreg.QueryValueEx(key, "ProxyServer")[0]).strip()
    except (FileNotFoundError, OSError, TypeError, ValueError):
        return None
    if enabled != 1 or not raw:
        return None
    if ";" in raw or "=" in raw:
        entries = {}
        for item in raw.split(";"):
            if "=" in item:
                name, value = item.split("=", 1)
                entries[name.strip().casefold()] = value.strip()
        raw = entries.get("https") or entries.get("http") or ""
    if not raw:
        return None
    proxy = raw if "://" in raw else f"http://{raw}"
    parsed = urlparse(proxy)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or not parsed.port:
        return None
    return proxy


def _playwright_proxy_launch_options() -> dict[str, Any]:
    """Make Playwright honor the explicit proxy contract used by HTTP clients."""

    raw = next(
        (
            str(os.getenv(name) or "").strip()
            for name in ("HTTPS_PROXY", "HTTP_PROXY", "ALL_PROXY")
            if str(os.getenv(name) or "").strip()
        ),
        "",
    )
    proxy = raw or (_windows_system_proxy() or "")
    if not proxy:
        return {}
    if "://" not in proxy:
        proxy = f"http://{proxy}"
    parsed = urlparse(proxy)
    if (
        parsed.scheme not in {"http", "https", "socks4", "socks5"}
        or not parsed.hostname
        or not parsed.port
    ):
        return {}
    return {"proxy": {"server": proxy}}


def _asset_filename(candidate: YouTubeCandidate) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate.title).strip("._")[:64]
    slug = slug or "video"
    return f"youtube_{candidate.video_id}_{slug}.mp4"


def _audio_asset_filename(candidate: YouTubeCandidate) -> str:
    return Path(_asset_filename(candidate)).with_suffix(".mp3").name


def _verify_youtube_audio_asset(
    path: Path,
    candidate: YouTubeCandidate,
    config: YouTubeAcquisitionConfig,
    ffprobe: Path,
) -> DownloadedYouTubeAudioAsset:
    resolved = path.expanduser().resolve()
    _verify_audio_download(
        resolved,
        ffprobe,
        max_bytes=config.max_file_size_bytes,
    )
    probe = probe_media(ffprobe, resolved)
    duration = media_duration(probe)
    if not config.min_duration_seconds <= duration <= config.max_duration_seconds:
        raise ValueError(
            f"Clipto audio duration {duration:.3f}s is outside the configured "
            f"range [{config.min_duration_seconds:.3f}, "
            f"{config.max_duration_seconds:.3f}]"
        )
    return DownloadedYouTubeAudioAsset(
        video_id=candidate.video_id,
        source_url=candidate.url,
        source_title=candidate.title,
        source_channel=candidate.channel,
        local_path=resolved,
        byte_size=resolved.stat().st_size,
        sha256=sha256_file(resolved),
        duration_seconds=duration,
        audio_stream_count=len(audio_streams(probe)),
    )


def _verify_download(
    path: Path,
    candidate: YouTubeCandidate,
    ffprobe: Path,
    *,
    ffmpeg: Path | None = None,
    selected_height: int,
    max_bytes: int,
    min_duration: float,
    max_duration: float,
    require_audio: bool,
    audio_strategy: str,
) -> DownloadedYouTubeAsset:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    byte_size = resolved.stat().st_size
    if byte_size <= 0:
        raise ValueError(f"downloaded asset is empty: {resolved}")
    if byte_size > max_bytes:
        raise DownloadSizeLimitExceeded(
            f"downloaded asset exceeds the {max_bytes}-byte limit: {resolved} ({byte_size})"
        )
    with resolved.open("rb") as stream:
        signature = stream.read(32)
    if b"ftyp" not in signature:
        raise ValueError(f"Clipto result is not an MP4 file: {resolved}")
    probe = probe_media(ffprobe, resolved)
    videos = video_streams(probe)
    if not videos:
        raise ValueError(f"Clipto result has no decodable video stream: {resolved}")
    audios = audio_streams(probe)
    if require_audio and not audios:
        raise ValueError(f"Clipto result has no decodable audio stream: {resolved}")
    duration = media_duration(probe)
    if duration <= 0:
        raise ValueError(f"Clipto result has no positive media duration: {resolved}")
    if not min_duration <= duration <= max_duration:
        raise ValueError(
            f"Clipto result duration {duration:.3f}s is outside the configured "
            f"range [{min_duration:.3f}, {max_duration:.3f}]"
        )
    video = videos[0]
    try:
        width, height = require_landscape_video_stream(video, source=resolved)
    except ValueError as exc:
        if "only landscape video footage is allowed" not in str(exc).casefold():
            raise
        raise DownloadVideoOrientationRejected(str(exc)) from exc
    if ffmpeg is not None:
        try:
            verify_sampled_video_decode(
                ffmpeg,
                resolved,
                duration_seconds=duration,
            )
        except VideoDecodeCorruptionError as exc:
            raise DownloadVideoDecodeRejected(str(exc)) from exc
    # The transfer may still be changing while FFprobe or the sampled decode
    # runs. Record size and digest from the same stable read, after those checks.
    byte_size, digest = stable_file_identity(resolved, max_bytes=max_bytes)
    return DownloadedYouTubeAsset(
        video_id=candidate.video_id,
        source_url=candidate.url,
        source_title=candidate.title,
        local_path=resolved,
        selected_height=selected_height,
        byte_size=byte_size,
        sha256=digest,
        duration_seconds=duration,
        width=width,
        height=height,
        audio_stream_count=len(audios),
        audio_strategy=audio_strategy,
    )


def stable_file_identity(path: Path, *, max_bytes: int) -> tuple[int, str]:
    """Read a media file's size and SHA-256 from one unchanged inode snapshot."""

    resolved = path.expanduser().resolve()
    digest = hashlib.sha256()
    byte_size = 0
    with resolved.open("rb") as stream:
        before = os.fstat(stream.fileno())
        while chunk := stream.read(1024 * 1024):
            byte_size += len(chunk)
            if byte_size > max_bytes:
                raise DownloadSizeLimitExceeded(
                    f"downloaded asset exceeds the {max_bytes}-byte limit: {resolved} ({byte_size})"
                )
            digest.update(chunk)
        after = os.fstat(stream.fileno())
    current = resolved.stat()
    identity = lambda row: (
        row.st_dev, row.st_ino, row.st_size, row.st_mtime_ns, row.st_ctime_ns
    )
    if identity(before) != identity(after) or identity(after) != identity(current):
        raise ValueError(f"downloaded asset changed during verification: {resolved}")
    if byte_size <= 0 or byte_size != after.st_size:
        raise ValueError(f"downloaded asset size is inconsistent: {resolved}")
    return byte_size, digest.hexdigest()


def _verify_audio_download(path: Path, ffprobe: Path, *, max_bytes: int) -> None:
    resolved = path.expanduser().resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise ValueError(f"Clipto audio download is missing or empty: {resolved}")
    if resolved.stat().st_size > max_bytes:
        raise DownloadSizeLimitExceeded(
            f"Clipto audio download exceeds the size limit: {resolved}"
        )
    probe = probe_media(ffprobe, resolved)
    if not audio_streams(probe):
        raise ValueError(f"Clipto audio download has no decodable audio stream: {resolved}")
    if media_duration(probe) <= 0:
        raise ValueError(f"Clipto audio download has no positive duration: {resolved}")


def _mux_video_and_audio(
    ffmpeg: Path,
    *,
    video_path: Path,
    audio_path: Path,
    output_path: Path,
) -> None:
    command = [
        str(ffmpeg),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(audio_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 or not output_path.is_file():
        detail = result.stderr.strip() or "FFmpeg produced no muxed output"
        raise RuntimeError(f"failed to mux Clipto video and audio: {detail}")


def _relocated_asset(
    asset: DownloadedYouTubeAsset,
    destination: Path,
) -> DownloadedYouTubeAsset:
    return DownloadedYouTubeAsset(
        video_id=asset.video_id,
        source_url=asset.source_url,
        source_title=asset.source_title,
        local_path=destination,
        selected_height=asset.selected_height,
        byte_size=asset.byte_size,
        sha256=asset.sha256,
        duration_seconds=asset.duration_seconds,
        width=asset.width,
        height=asset.height,
        audio_stream_count=asset.audio_stream_count,
        audio_strategy=asset.audio_strategy,
        download_provider=asset.download_provider,
        provider_page=asset.provider_page,
    )
