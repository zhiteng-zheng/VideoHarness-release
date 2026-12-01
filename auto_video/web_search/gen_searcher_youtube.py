"""Browser-free YouTube metadata precheck, not media or visual evidence.

Gen-Searcher's Serper adapter discovers watch URLs; official YouTube oEmbed
verifies their title and author. No credentials are sent to YouTube, and no
license, upload date, duration, availability for download, or pixels are inferred.
"""
from __future__ import annotations

import math
import json
import re
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Sequence
from urllib.parse import parse_qs, urlparse

import requests

from .gen_searcher import GenSearcherError


_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}\Z")
_OEMBED_ENDPOINT = "https://www.youtube.com/oembed"


def _official_watch_metadata(text: str, video_id: str) -> dict[str, str]:
    """Read the requested player's metadata, never unrelated recommendation dates."""
    for match in re.finditer(r'ytInitialPlayerResponse\s*(?:=|"\s*:)\s*', text):
        try:
            data, _ = json.JSONDecoder().raw_decode(text[match.end():])
            details = data.get("videoDetails", {})
            if details.get("videoId") != video_id:
                continue
            micro = data.get("microformat", {}).get("playerMicroformatRenderer", {})
            value = micro.get("publishDate") or micro.get("uploadDate")
            if not isinstance(value, str):
                continue
            datetime.fromisoformat(value.replace("Z", "+00:00"))
            return {"published_at": value[:100],
                    "published_at_status": "official_youtube_watch_page",
                    "official_description": str(details.get("shortDescription") or "")[:3000]}
        except (ValueError, TypeError, AttributeError):
            continue
    return {}


def _watch_id(value: Any) -> str | None:
    try:
        parsed = urlparse(str(value))
        if (parsed.scheme != "https" or parsed.hostname not in
                {"youtube.com", "www.youtube.com", "m.youtube.com"}
                or parsed.username or parsed.password or parsed.port not in (None, 443)
                or parsed.path != "/watch"):
            return None
        values = parse_qs(parsed.query).get("v", [])
        return values[0] if len(values) == 1 and _VIDEO_ID.fullmatch(values[0]) else None
    except (ValueError, TypeError):
        return None


class GenSearcherYouTubeSearch:
    name = "gen-searcher-serper-youtube-oembed-v1"

    def __init__(self, search_backend: Any, *, timeout_seconds: float = 40,
                 workers: int = 3, session: Any = None,
                 resolve_publish_dates: bool = False) -> None:
        if not math.isfinite(float(timeout_seconds)) or not 0 < timeout_seconds <= 120:
            raise ValueError("YouTube metadata timeout must be finite and at most 120 seconds")
        self.search_backend = search_backend
        self.timeout_seconds = float(timeout_seconds)
        self.workers = min(3, max(1, int(workers)))
        self.session = session or requests
        self.resolve_publish_dates = resolve_publish_dates
        self.last_search_diagnostics: list[dict[str, Any]] = []

    def search(self, queries: Sequence[str], *, max_results_per_query: int
               ) -> tuple[dict[str, Any], ...]:
        self.last_search_diagnostics = []
        limit = min(8, max(1, int(max_results_per_query)))
        normalized = [str(query).strip()[:180] for query in queries if str(query).strip()]
        if not normalized:
            return ()

        def search_query(query: str) -> list[dict[str, Any]]:
            try:
                return self.search_backend.search("site:youtube.com/watch " + query,
                    limit=limit, timeout_seconds=self.timeout_seconds)
            except GenSearcherError:
                raise
            except Exception:
                raise GenSearcherError("YouTube metadata discovery transport failed") from None

        try:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                batches = list(pool.map(search_query, normalized))
        except GenSearcherError:
            self.last_search_diagnostics = [{"status": "search_failed",
                "query_count": len(normalized), "error_type": "GenSearcherError"}]
            raise

        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        raw_count = 0
        rejected_count = 0
        for query, batch in zip(normalized, batches):
            for page in batch[:limit]:
                raw_count += 1
                if not isinstance(page, dict):
                    rejected_count += 1
                    continue
                video_id = _watch_id(page.get("url", ""))
                if video_id is None:
                    rejected_count += 1
                    continue
                if video_id in seen:
                    continue
                seen.add(video_id)
                if len(candidates) < 16:
                    candidates.append({"video_id": video_id,
                        "url": "https://www.youtube.com/watch?v=" + video_id,
                        "query": query,
                        "description": str(page.get("snippet") or "")[:3000],
                        "search_reported_date": str(page.get("search_reported_date") or "")[:100]})

        def verify(candidate: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
            response = None
            try:
                response = self.session.get(_OEMBED_ENDPOINT,
                    params={"url": candidate["url"], "format": "json"},
                    timeout=self.timeout_seconds, allow_redirects=False)
                if response.status_code != 200:
                    return None, "YouTubeOEmbedHTTPError"
                data = response.json()
                if not isinstance(data, dict):
                    return None, "YouTubeOEmbedValidationError"
                title = data.get("title")
                author = data.get("author_name")
                if (data.get("provider_name") != "YouTube" or data.get("type") != "video"
                        or not isinstance(title, str) or not title.strip()
                        or not isinstance(author, str) or not author.strip()):
                    return None, "YouTubeOEmbedValidationError"
                row = {**candidate, "title": title.strip()[:1000],
                    "channel": author.strip()[:200], "duration_text": "",
                    "published_at": "", "published_at_status": "unknown",
                    "source": "serper-index+youtube-official-oembed",
                    "visual_evidence": False, "license_status": "unknown"}
                if self.resolve_publish_dates:
                    # This read-only request sends no provider credentials to YouTube.
                    # Failure leaves the publication date unknown; never infer it from
                    # Google's relative result date or from another suggested video.
                    try:
                        with self.session.get(candidate["url"], timeout=self.timeout_seconds,
                                              stream=True, allow_redirects=False) as watch:
                            if watch.status_code == 200:
                                body = bytearray()
                                for chunk in watch.iter_content(65536):
                                    body.extend(chunk)
                                    if len(body) > 3 * 1024 * 1024:
                                        raise ValueError("watch metadata response exceeds byte budget")
                                row.update(_official_watch_metadata(
                                    body.decode("utf-8", errors="replace"), candidate["video_id"]))
                    except Exception:
                        row["publication_lookup_status"] = "unavailable"
                return row, None
            except Exception as exc:
                # Never persist exception messages, response bodies, headers, or snippets.
                return None, type(exc).__name__
            finally:
                if response is not None:
                    close = getattr(response, "close", None)
                    if callable(close):
                        try:
                            close()
                        except Exception:
                            pass

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            verified = list(pool.map(verify, candidates))
        rows = tuple(row for row, error in verified if row is not None)
        errors: dict[str, int] = {}
        for row, error in verified:
            if error is not None:
                errors[error] = errors.get(error, 0) + 1
        self.last_search_diagnostics = [{"status": "completed",
            "query_count": len(normalized), "raw_result_count": raw_count,
            "rejected_url_count": rejected_count, "unique_watch_id_count": len(seen),
            "oembed_request_count": len(candidates), "verified_result_count": len(rows),
            "error_types": errors}]
        return rows
