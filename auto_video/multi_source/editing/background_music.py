from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from auto_video.multi_source.editing.common import fingerprint, load_json
from auto_video.shot_intelligence.render_tools import sha256_file, write_json_atomic
from auto_video.web_search import acquire_youtube_materials
from auto_video.web_search.query_planner import normalize_youtube_search_query
from auto_video.web_search.provider_backends import (
    ParallelYouTubeAudioDownloadBackend,
)
from auto_video.web_search.schema import (
    DownloadedYouTubeAudioAsset,
    YouTubeAcquisitionConfig,
    YouTubeCandidate,
)


BACKGROUND_MUSIC_PLAN_VERSION = "youtube-audio-render-adapter-v1"
MAX_BACKGROUND_MUSIC_QUERY_REVISIONS = 2


class BackgroundMusicCandidatesRejected(RuntimeError):
    """The planning model rejected every candidate in one bounded search pool."""

    def __init__(
        self,
        video_ids: Sequence[str],
        response: Mapping[str, Any],
    ) -> None:
        self.video_ids = tuple(dict.fromkeys(str(value) for value in video_ids))
        self.response = dict(response)
        super().__init__(
            "Astra rejected all background-music candidates: "
            + ", ".join(self.video_ids)
        )


def _exhausted_music_search_audit(
    path: Path,
    queries: Sequence[str],
    config: YouTubeAcquisitionConfig,
) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        audit = load_json(path)
    except (OSError, TypeError, ValueError):
        return None
    normalized = list(dict.fromkeys(normalize_youtube_search_query(value) for value in queries))
    attempts = audit.get("attempts") or ()
    if (
        audit.get("queries") != normalized
        or audit.get("complete") is not False
        or len(attempts) != len(config.search_retry_delays_seconds) + 1
        or not all(value.get("status") == "failed" for value in attempts)
        or attempts[-1].get("next_retry_delay_seconds") is not None
    ):
        return None
    return dict(audit)


def _music_search_failure_diagnostics(audit: Mapping[str, Any]) -> list[dict[str, Any]]:
    attempts = audit.get("attempts") or ()
    latest = attempts[-1] if attempts else {}
    return [
        {
            key: value.get(key)
            for key in (
                "query_index", "original_query", "effective_query", "status",
                "row_count", "error_type", "error",
            )
        }
        for value in latest.get("query_diagnostics", ())
        if isinstance(value, Mapping)
    ]


def _load_music_query_revision_history(
    path: Path,
    *,
    direction_fingerprint: str,
    provider_identity: Mapping[str, Any],
) -> dict[str, Any]:
    if path.is_file():
        history = load_json(path)
        expected = fingerprint({key: value for key, value in history.items() if key != "fingerprint"})
        if (
            history.get("fingerprint") != expected
            or history.get("direction_fingerprint") != direction_fingerprint
            or history.get("provider_identity") != dict(provider_identity)
            or len(history.get("revisions") or ()) > MAX_BACKGROUND_MUSIC_QUERY_REVISIONS
        ):
            raise ValueError("background-music query revision history changed")
        return dict(history)
    return {
        "schema_version": "1.0.0",
        "direction_fingerprint": direction_fingerprint,
        "provider_identity": dict(provider_identity),
        "revisions": [],
    }


@dataclass
class AstraBackgroundMusicCandidateSelector:
    planning_provider: Any
    direction: Mapping[str, Any]
    provider_identity: Mapping[str, Any]
    last_decision: dict[str, Any] | None = None

    def select(
        self,
        candidates: Sequence[YouTubeCandidate],
        *,
        instruction: str,
        queries: Sequence[str],
        limit: int,
    ) -> tuple[YouTubeCandidate, ...]:
        del instruction, queries
        result = dict(
            self.planning_provider.rank_background_music_candidates(
                direction=self.direction,
                candidates=[value.to_dict() for value in candidates],
            )
        )
        by_id = {value.video_id: value for value in candidates}
        ranked_ids = [
            str(value.get("video_id") or "")
            for value in result.get("ranked_candidates", ())
            if isinstance(value, Mapping)
        ]
        if len(ranked_ids) != len(set(ranked_ids)):
            raise ValueError("Astra returned invalid background-music candidate IDs")
        if any(value not in by_id for value in ranked_ids):
            raise ValueError("Astra invented a background-music candidate ID")
        selected_ids = ranked_ids[: max(1, int(limit))]
        self.last_decision = {
            "response": result,
            "selected_video_ids": selected_ids,
            "rejected_video_ids": (
                [] if selected_ids else list(by_id)
            ),
        }
        if not selected_ids:
            raise BackgroundMusicCandidatesRejected(tuple(by_id), result)
        return tuple(by_id[value] for value in selected_ids)

    def identity(self) -> dict[str, Any]:
        result = {
            "name": "astra-youtube-background-music-selector-v1",
            "type": "llm",
            "provider": dict(self.provider_identity),
            "direction_fingerprint": fingerprint(dict(self.direction)),
            "fallback_used": False,
        }
        if self.last_decision is not None:
            result["decision"] = dict(self.last_decision)
        return result


def acquire_youtube_background_music(
    *,
    output_root: Path,
    instruction: str,
    direction: Mapping[str, Any],
    planning_provider: Any,
    provider_identity: Mapping[str, Any],
    ffmpeg_path: Path,
    ffprobe_path: Path,
    acquisition_config: YouTubeAcquisitionConfig,
) -> dict[str, Any]:
    """Acquire one Astra-ranked, verified YouTube audio track with shared recovery."""

    queries = tuple(str(value).strip() for value in direction["search_queries"])
    if not queries or any(not value for value in queries):
        raise ValueError("background-music direction requires search queries")
    root = output_root.expanduser().resolve() / "background_music"
    config = replace(acquisition_config, max_downloads=1)
    selector = AstraBackgroundMusicCandidateSelector(
        planning_provider,
        direction,
        provider_identity,
    )
    direction_fingerprint = fingerprint(dict(direction))
    history_path = root / "query_revisions" / f"{direction_fingerprint}.json"
    history = _load_music_query_revision_history(
        history_path,
        direction_fingerprint=direction_fingerprint,
        provider_identity=provider_identity,
    )
    revisions = list(history["revisions"])
    if revisions:
        queries = tuple(revisions[-1]["revised_queries"])
    search_audit_path = root / "web_acquisition" / "youtube_search_attempts.json"
    result = None
    rejected_video_ids: set[str] = set()
    for revision_index in range(len(revisions), MAX_BACKGROUND_MUSIC_QUERY_REVISIONS + 1):
        exhausted = _exhausted_music_search_audit(search_audit_path, queries, config)
        search_error: RuntimeError | None = None
        if exhausted is not None:
            search_error = RuntimeError(str(exhausted["attempts"][-1].get("error") or "youtube_search_all_queries_failed"))
        else:
            while True:
                try:
                    result = acquire_youtube_materials(
                        instruction=(
                            "Instrumental background music for: "
                            + str(direction["creative_direction"])
                        ),
                        output_dir=root,
                        assets_dir=root / "assets",
                        config=config,
                        explicit_queries=queries,
                        candidate_selector=selector,
                        download_backend=ParallelYouTubeAudioDownloadBackend(config),
                        download=True,
                        ffmpeg_path=ffmpeg_path,
                        ffprobe_path=ffprobe_path,
                        max_queries=len(queries),
                        excluded_video_ids=tuple(sorted(rejected_video_ids)),
                    )
                    break
                except BackgroundMusicCandidatesRejected as exc:
                    new_rejections = set(exc.video_ids) - rejected_video_ids
                    if not new_rejections:
                        raise RuntimeError(
                            "Astra repeatedly rejected the same background-music pool"
                        ) from exc
                    rejected_video_ids.update(new_rejections)
                    continue
                except RuntimeError as exc:
                    if not (
                        str(exc).startswith("youtube_search_all_queries_failed")
                        or str(exc).startswith(
                            "YouTube search returned no new eligible video candidates"
                        )
                    ):
                        raise
                    search_error = exc
                    break
            if result is not None:
                break
        if revision_index >= MAX_BACKGROUND_MUSIC_QUERY_REVISIONS:
            assert search_error is not None
            raise search_error
        audit = load_json(search_audit_path) if search_audit_path.is_file() else {}
        if not isinstance(audit, Mapping):
            audit = {}
        reviser = getattr(planning_provider, "revise_background_music_search_queries", None)
        if not callable(reviser):
            raise RuntimeError("Astra background-music query revision is unavailable") from search_error
        decision = dict(
            reviser(
                direction=direction,
                failed_queries=queries,
                failure_diagnostics=_music_search_failure_diagnostics(audit),
            )
        )
        revised_queries = tuple(str(value).strip() for value in decision["search_queries"])
        if not revised_queries or revised_queries == queries:
            raise ValueError("Astra did not revise background-music search queries")
        archive_path = history_path.parent / f"{direction_fingerprint}.attempts_{revision_index:03d}.json"
        if archive_path.is_file():
            if load_json(archive_path) != audit:
                raise ValueError("archived background-music search audit changed")
        else:
            write_json_atomic(archive_path, dict(audit))
        revisions.append(
            {
                "revision": revision_index + 1,
                "failed_queries": list(queries),
                "revised_queries": list(revised_queries),
                "search_error": str(search_error),
                "search_audit_fingerprint": fingerprint(dict(audit)),
                "search_audit_archive": str(archive_path.relative_to(output_root)),
                "model_response": decision,
            }
        )
        history["revisions"] = revisions
        history["fingerprint"] = fingerprint({key: value for key, value in history.items() if key != "fingerprint"})
        write_json_atomic(history_path, history)
        queries = revised_queries
    assert result is not None
    if len(result.downloads) != 1 or not isinstance(
        result.downloads[0], DownloadedYouTubeAudioAsset
    ):
        raise RuntimeError("background-music acquisition produced no verified audio asset")
    asset = result.downloads[0]
    if sha256_file(asset.local_path) != asset.sha256:
        raise ValueError("background-music asset changed after verification")
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "policy_version": BACKGROUND_MUSIC_PLAN_VERSION,
        "instruction": instruction.strip(),
        "direction": dict(direction),
        "search_queries_used": list(queries),
        "query_revision_history_fingerprint": history.get("fingerprint"),
        "candidate_selector": result.candidate_selector,
        "selected_candidate": next(
            value.to_dict()
            for value in result.selected
            if value.video_id == asset.video_id
        ),
        "audio_asset": asset.to_dict(),
        "mix": {
            key: direction[key]
            for key in (
                "gain_db",
                "ducking_strength",
                "fade_in_seconds",
                "fade_out_seconds",
            )
        },
        "rights": {
            "license_verified": False,
            "user_reuse_authority_required": True,
        },
    }
    payload["fingerprint"] = fingerprint(payload)
    write_json_atomic(output_root / "background_music_plan.json", payload)
    return payload
