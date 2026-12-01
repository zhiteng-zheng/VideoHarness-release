from __future__ import annotations

import hashlib
import base64
import json
import mimetypes
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Protocol, Sequence
from urllib.parse import quote

import requests

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows fixture environments.
    fcntl = None  # type: ignore[assignment]

if TYPE_CHECKING:
    from .media_prefetch import RelayMediaPrefetcher


PUBLIC_MEDIA_MANIFEST_VERSION = "1.0.0"
PUBLIC_MEDIA_TRANSPORT_VERSION = "huggingface-dataset-content-addressed-v1"
GITHUB_PUBLIC_MEDIA_TRANSPORT_VERSION = "github-repository-content-addressed-v1"
LOAD_BALANCED_PUBLIC_MEDIA_TRANSPORT_VERSION = "sha256-public-media-split-v1"
DEFAULT_HF_UPLOAD_MAX_CONCURRENCY = 2048
MAX_HF_UPLOAD_CONCURRENCY = 2048
MAX_HF_REQUEST_ATTEMPTS = 10
DEFAULT_GITHUB_UPLOAD_MAX_CONCURRENCY = 16
MAX_GITHUB_UPLOAD_CONCURRENCY = 64
MAX_GITHUB_REQUEST_ATTEMPTS = 10
_GITHUB_REF_LOCK_ROOT_ENV = "AUTO_VIDEO_GITHUB_REF_LOCK_ROOT"


@contextmanager
def _github_ref_update_lock(repo_id: str, revision: str):
    """Serialize the non-atomic GitHub read-tree-commit-ref transaction.

    Blob creation remains fully concurrent.  Only the short branch-head
    transaction is serialized across pipeline processes, preventing a busy
    batch from repeatedly exhausting GitHub's 409/422 optimistic retries.
    """

    if fcntl is None:
        yield
        return
    lock_root = Path(
        os.environ.get(
            _GITHUB_REF_LOCK_ROOT_ENV,
            "/dev/shm/auto_video_github_ref_locks",
        )
    )
    lock_root.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(
        f"{repo_id.strip()}@{revision.strip()}".encode("utf-8")
    ).hexdigest()[:24]
    descriptor = os.open(lock_root / f"{identity}.lock", os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


@dataclass(frozen=True)
class PublicMediaReference:
    local_path: Path
    sha256: str
    byte_size: int
    media_type: str
    repo_path: str
    url: str


class PublicMediaStore(Protocol):
    identity: Mapping[str, Any]
    audit_records: list[dict[str, Any]]
    prefetcher: RelayMediaPrefetcher | None

    def publish(self, path: Path | str) -> PublicMediaReference: ...

    def publish_many(
        self, paths: Sequence[Path | str]
    ) -> tuple[PublicMediaReference, ...]: ...


@dataclass(frozen=True)
class HuggingFacePublicMediaConfig:
    repo_id: str
    manifest_path: Path
    revision: str = "main"
    path_prefix: str = "auto-video-media"
    token: str | None = None
    max_upload_concurrency: int = DEFAULT_HF_UPLOAD_MAX_CONCURRENCY

    def validate(self) -> None:
        repo_id = self.repo_id.strip()
        if not repo_id or repo_id.count("/") != 1:
            raise ValueError("Hugging Face media repo_id must be owner/name")
        if not self.revision.strip():
            raise ValueError("Hugging Face media revision must not be empty")
        if (
            isinstance(self.max_upload_concurrency, bool)
            or not isinstance(self.max_upload_concurrency, int)
            or not 1 <= self.max_upload_concurrency <= MAX_HF_UPLOAD_CONCURRENCY
        ):
            raise ValueError(
                "Hugging Face upload max concurrency must be an integer in [1, 2048]"
            )
        prefix = self.path_prefix.strip().strip("/")
        if not prefix or any(part in {"", ".", ".."} for part in prefix.split("/")):
            raise ValueError("Hugging Face media path_prefix is invalid")


@dataclass(frozen=True)
class GitHubPublicMediaConfig:
    repo_id: str
    manifest_path: Path
    token: str
    revision: str = "main"
    path_prefix: str = "auto-video-media"
    api_base_url: str = "https://api.github.com"
    raw_base_url: str = "https://raw.githubusercontent.com"
    max_upload_concurrency: int = DEFAULT_GITHUB_UPLOAD_MAX_CONCURRENCY

    def validate(self) -> None:
        repo_id = self.repo_id.strip()
        if not repo_id or repo_id.count("/") != 1:
            raise ValueError("GitHub media repo_id must be owner/name")
        if not self.revision.strip():
            raise ValueError("GitHub media revision must not be empty")
        if not self.token.strip():
            raise ValueError("GitHub public media transport requires a write token")
        if not self.api_base_url.strip().startswith("https://"):
            raise ValueError("GitHub media api_base_url must be HTTPS")
        if not self.raw_base_url.strip().startswith("https://"):
            raise ValueError("GitHub media raw_base_url must be HTTPS")
        if (
            isinstance(self.max_upload_concurrency, bool)
            or not isinstance(self.max_upload_concurrency, int)
            or not 1 <= self.max_upload_concurrency <= MAX_GITHUB_UPLOAD_CONCURRENCY
        ):
            raise ValueError(
                "GitHub upload max concurrency must be an integer in [1, 64]"
            )
        prefix = self.path_prefix.strip().strip("/")
        if not prefix or any(part in {"", ".", ".."} for part in prefix.split("/")):
            raise ValueError("GitHub media path_prefix is invalid")


class HuggingFacePublicMediaStore:
    """Publish immutable local images through a public Hugging Face Dataset.

    Remote filenames are content addressed. The local manifest contains no token
    and is safe to persist with a production run. Uploads are grouped into one
    Hub commit per logical request so an image batch does not create one commit
    per frame.
    """

    def __init__(
        self,
        config: HuggingFacePublicMediaConfig,
        *,
        api: Any | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self._api = api
        self._lock = threading.RLock()
        self._repo_lock = threading.Lock()
        self._repo_checked = False
        self._inflight: dict[str, threading.Event] = {}
        self._upload_errors: dict[str, BaseException] = {}
        self.audit_records: list[dict[str, Any]] = []
        self.prefetcher: RelayMediaPrefetcher | None = None
        self.provider_name = "huggingface_dataset"
        self.identity = {
            "version": PUBLIC_MEDIA_TRANSPORT_VERSION,
            "provider": self.provider_name,
            "repo_id": config.repo_id.strip(),
            "revision": config.revision.strip(),
            "path_prefix": config.path_prefix.strip().strip("/"),
            "public_required": True,
        }

    @classmethod
    def from_environment(
        cls,
        *,
        manifest_path: Path,
    ) -> "HuggingFacePublicMediaStore | None":
        provider = (os.environ.get("AUTO_VIDEO_PUBLIC_MEDIA_PROVIDER") or "").strip()
        if not provider:
            return None
        if provider.casefold() not in {"huggingface", "hf"}:
            raise ValueError(
                "AUTO_VIDEO_PUBLIC_MEDIA_PROVIDER must be empty or huggingface"
            )
        return _huggingface_store_from_environment(manifest_path)

    def publish(self, path: Path | str) -> PublicMediaReference:
        return self.publish_many((path,))[0]

    def publish_many(
        self,
        paths: Sequence[Path | str],
    ) -> tuple[PublicMediaReference, ...]:
        if not paths:
            return ()
        prepared = tuple(self._prepare(value) for value in paths)
        if len({row.sha256 for row in prepared}) != len(prepared):
            by_digest = {row.sha256: row for row in prepared}
            unique = self.publish_many(tuple(row.local_path for row in by_digest.values()))
            resolved = {row.sha256: row for row in unique}
            return tuple(resolved[row.sha256] for row in prepared)

        claimed: list[PublicMediaReference] = []
        waiting: list[tuple[str, threading.Event]] = []
        with self._lock:
            manifest = self._load_manifest()
            existing = {
                str(row.get("sha256") or ""): row
                for row in manifest.get("items", ())
                if isinstance(row, Mapping)
            }
            for row in prepared:
                if row.sha256 in existing:
                    continue
                inflight = self._inflight.get(row.sha256)
                if inflight is not None:
                    waiting.append((row.sha256, inflight))
                    continue
                self._upload_errors.pop(row.sha256, None)
                event = threading.Event()
                self._inflight[row.sha256] = event
                claimed.append(row)

        if claimed:
            try:
                self._ensure_public_repo()
                self._upload(claimed)
            except BaseException as exc:
                with self._lock:
                    for row in claimed:
                        self._upload_errors[row.sha256] = exc
                        self._inflight.pop(row.sha256, None).set()
                raise
            with self._lock:
                manifest = self._load_manifest()
                existing = {
                    str(row.get("sha256") or ""): row
                    for row in manifest.get("items", ())
                    if isinstance(row, Mapping)
                }
                uploaded_at = datetime.now(timezone.utc).isoformat()
                for row in claimed:
                    if row.sha256 not in existing:
                        manifest["items"].append(
                            {
                                "sha256": row.sha256,
                                "byte_size": row.byte_size,
                                "media_type": row.media_type,
                                "repo_path": row.repo_path,
                                "url": row.url,
                                "uploaded_at": uploaded_at,
                            }
                        )
                manifest["items"].sort(key=lambda row: str(row["sha256"]))
                self._write_manifest(manifest)
                for row in claimed:
                    self._upload_errors.pop(row.sha256, None)
                    self._inflight.pop(row.sha256, None).set()

        for _digest, event in waiting:
            event.wait()
        if waiting:
            with self._lock:
                failed = [
                    self._upload_errors[digest]
                    for digest, _event in waiting
                    if digest in self._upload_errors
                ]
            if failed:
                raise RuntimeError("concurrent public media upload failed") from failed[0]

        with self._lock:
            manifest = self._load_manifest()
            output: list[PublicMediaReference] = []
            for row in prepared:
                cached = next(
                    (
                        item
                        for item in manifest["items"]
                        if item.get("sha256") == row.sha256
                    ),
                    None,
                )
                if not isinstance(cached, Mapping):
                    raise RuntimeError("public media manifest lost an uploaded item")
                if (
                    int(cached.get("byte_size") or -1) != row.byte_size
                    or str(cached.get("media_type") or "") != row.media_type
                    or str(cached.get("repo_path") or "") != row.repo_path
                    or str(cached.get("url") or "") != row.url
                ):
                    raise RuntimeError(
                        "public media manifest conflicts with local content identity"
                    )
                output.append(row)
            self.audit_records.append(
                {
                    "event": "public_media_resolved",
                    "provider": self.provider_name,
                    "repo_id": self.config.repo_id,
                    "item_count": len(prepared),
                    "uploaded_count": len(claimed),
                    "reused_count": len(prepared) - len(claimed),
                    "sha256": [row.sha256 for row in prepared],
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                    "secrets_recorded": False,
                }
            )
            references = tuple(output)
        if self.prefetcher is not None:
            self.prefetcher.stage(tuple(row.url for row in references))
        return references

    def _prepare(self, raw_path: Path | str) -> PublicMediaReference:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        size = path.stat().st_size
        if size <= 0:
            raise ValueError(f"public media file is empty: {path}")
        digest = _sha256_file(path)
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if not media_type.startswith("image/"):
            raise ValueError(
                f"public media transport accepts extracted images only, not video: {path}"
            )
        suffix = path.suffix.casefold()
        if not suffix or len(suffix) > 10 or not suffix[1:].isalnum():
            suffix = ".bin"
        repo_path = (
            f"{self.config.path_prefix.strip().strip('/')}/images/"
            f"{digest[:2]}/{digest}{suffix}"
        )
        revision = quote(self.config.revision.strip(), safe="")
        encoded_path = "/".join(quote(part, safe="") for part in repo_path.split("/"))
        url = (
            f"https://huggingface.co/datasets/{self.config.repo_id.strip()}"
            f"/resolve/{revision}/{encoded_path}"
        )
        return PublicMediaReference(
            local_path=path,
            sha256=digest,
            byte_size=size,
            media_type=media_type,
            repo_path=repo_path,
            url=url,
        )

    def _client(self) -> Any:
        if self._api is not None:
            return self._api
        try:
            from huggingface_hub import HfApi
        except ImportError as exc:
            raise RuntimeError(
                "Hugging Face public media transport requires huggingface_hub"
            ) from exc
        self._api = HfApi(token=self.config.token)
        return self._api

    def _ensure_public_repo(self) -> None:
        with self._repo_lock:
            if self._repo_checked:
                return
            info = self._call_hub_with_retry(
                "repo_info",
                lambda: self._client().repo_info(
                    repo_id=self.config.repo_id,
                    repo_type="dataset",
                    revision=self.config.revision,
                ),
            )
            if bool(getattr(info, "private", True)):
                raise RuntimeError(
                    "Hugging Face media Dataset must be public so the VLM can download it"
                )
            self._repo_checked = True

    def _upload(self, rows: Iterable[PublicMediaReference]) -> None:
        try:
            from huggingface_hub import CommitOperationAdd
        except ImportError as exc:
            raise RuntimeError(
                "Hugging Face public media transport requires huggingface_hub"
            ) from exc
        prepared = tuple(rows)

        def upload_once() -> Any:
            # huggingface_hub mutates CommitOperationAdd during create_commit.
            # Rebuild operations for each attempt so an interrupted upload can
            # safely reuse the same content-addressed remote paths.
            operations = [
                CommitOperationAdd(
                    path_in_repo=row.repo_path,
                    path_or_fileobj=row.local_path,
                )
                for row in prepared
            ]
            return self._client().create_commit(
                repo_id=self.config.repo_id,
                repo_type="dataset",
                revision=self.config.revision,
                operations=operations,
                commit_message=(
                    f"Upload {len(operations)} content-addressed auto-video media file(s)"
                ),
                num_threads=min(
                    self.config.max_upload_concurrency,
                    len(operations),
                ),
            )

        self._call_hub_with_retry("create_commit", upload_once)

    def _call_hub_with_retry(self, phase: str, operation: Any) -> Any:
        for attempt in range(1, MAX_HF_REQUEST_ATTEMPTS + 1):
            try:
                return operation()
            except requests.exceptions.RequestException as exc:
                response = getattr(exc, "response", None)
                status = getattr(response, "status_code", None)
                if phase == "create_commit" and _hf_commit_quota_exhausted(exc):
                    # This is an hour-scale repository quota, not a transient
                    # socket fault. Let the configured hybrid publisher use its
                    # existing sibling store without ten futile commit retries.
                    raise
                transient = (
                    status is None
                    or status in {408, 429}
                    or isinstance(status, int) and status >= 500
                )
                if not transient or attempt == MAX_HF_REQUEST_ATTEMPTS:
                    raise
                delay = _hub_retry_delay_seconds(response, attempt)
                with self._lock:
                    self.audit_records.append(
                        {
                            "event": "public_media_retry",
                            "provider": self.provider_name,
                            "phase": phase,
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                            "http_status": status,
                            "retry_delay_seconds": delay,
                            "secrets_recorded": False,
                        }
                    )
                time.sleep(delay)
        raise AssertionError("unreachable Hub retry state")

    def _load_manifest(self) -> dict[str, Any]:
        path = self.config.manifest_path.expanduser().resolve()
        if not path.exists():
            return {
                "schema_version": PUBLIC_MEDIA_MANIFEST_VERSION,
                "transport": dict(self.identity),
                "items": [],
            }
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("public media manifest must be an object")
        if raw.get("schema_version") != PUBLIC_MEDIA_MANIFEST_VERSION:
            raise ValueError("unsupported public media manifest version")
        if raw.get("transport") != self.identity:
            raise ValueError("public media manifest transport identity changed")
        items = raw.get("items")
        if not isinstance(items, list):
            raise ValueError("public media manifest items must be a list")
        digests = [
            str(row.get("sha256") or "")
            for row in items
            if isinstance(row, Mapping)
        ]
        if len(digests) != len(items) or len(set(digests)) != len(digests):
            raise ValueError("public media manifest has invalid item identities")
        return raw

    def _write_manifest(self, payload: Mapping[str, Any]) -> None:
        path = self.config.manifest_path.expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)


class GitHubPublicMediaStore(HuggingFacePublicMediaStore):
    """Publish immutable images to a public GitHub repository.

    Binary objects are created through GitHub's Git Database API, then one tree
    and one commit publish the complete logical batch. This avoids the Contents
    API's one-commit-per-file behavior. Concurrent publishers use a non-forced
    ref update and retry against the new branch head on conflicts.
    """

    config: GitHubPublicMediaConfig

    def __init__(
        self,
        config: GitHubPublicMediaConfig,
        *,
        session: Any | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self._api = session
        self._lock = threading.RLock()
        self._repo_lock = threading.Lock()
        self._repo_checked = False
        self._inflight: dict[str, threading.Event] = {}
        self._upload_errors: dict[str, BaseException] = {}
        self.audit_records: list[dict[str, Any]] = []
        self.prefetcher: RelayMediaPrefetcher | None = None
        self.provider_name = "github_repository"
        self.identity = {
            "version": GITHUB_PUBLIC_MEDIA_TRANSPORT_VERSION,
            "provider": self.provider_name,
            "repo_id": config.repo_id.strip(),
            "revision": config.revision.strip(),
            "path_prefix": config.path_prefix.strip().strip("/"),
            "raw_base_url": config.raw_base_url.strip().rstrip("/"),
            "public_required": True,
        }

    @classmethod
    def from_environment(
        cls,
        *,
        manifest_path: Path,
    ) -> "GitHubPublicMediaStore | None":
        provider = (os.environ.get("AUTO_VIDEO_PUBLIC_MEDIA_PROVIDER") or "").strip()
        if not provider:
            return None
        if provider.casefold() not in {"github", "gh"}:
            raise ValueError(
                "AUTO_VIDEO_PUBLIC_MEDIA_PROVIDER must be empty or github"
            )
        return _github_store_from_environment(manifest_path)

    def _prepare(self, raw_path: Path | str) -> PublicMediaReference:
        path = Path(raw_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        size = path.stat().st_size
        if size <= 0:
            raise ValueError(f"public media file is empty: {path}")
        digest = _sha256_file(path)
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if not media_type.startswith("image/"):
            raise ValueError(
                f"public media transport accepts extracted images only, not video: {path}"
            )
        suffix = path.suffix.casefold()
        if not suffix or len(suffix) > 10 or not suffix[1:].isalnum():
            suffix = ".bin"
        repo_path = (
            f"{self.config.path_prefix.strip().strip('/')}/images/"
            f"{digest[:2]}/{digest}{suffix}"
        )
        repo = "/".join(
            quote(part, safe="") for part in self.config.repo_id.strip().split("/")
        )
        revision = quote(self.config.revision.strip(), safe="")
        encoded_path = "/".join(quote(part, safe="") for part in repo_path.split("/"))
        url = (
            f"{self.config.raw_base_url.strip().rstrip('/')}/{repo}/"
            f"{revision}/{encoded_path}"
        )
        return PublicMediaReference(
            local_path=path,
            sha256=digest,
            byte_size=size,
            media_type=media_type,
            repo_path=repo_path,
            url=url,
        )

    def _client(self) -> Any:
        if self._api is None:
            session = requests.Session()
            session.headers.update(
                {
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {self.config.token}",
                    "X-GitHub-Api-Version": "2022-11-28",
                    "User-Agent": "auto-video-public-media",
                }
            )
            self._api = session
        return self._api

    def _ensure_public_repo(self) -> None:
        with self._repo_lock:
            if self._repo_checked:
                return
            info = self._github_json(
                "GET", f"/repos/{self.config.repo_id.strip()}"
            )
            if bool(info.get("private", True)):
                raise RuntimeError(
                    "GitHub media repository must be public so the VLM can download it"
                )
            if bool(info.get("archived", False)):
                raise RuntimeError("GitHub media repository must not be archived")
            self._github_json(
                "GET",
                "/repos/"
                f"{self.config.repo_id.strip()}/git/ref/heads/"
                f"{quote(self.config.revision.strip(), safe='')}",
            )
            self._repo_checked = True

    def _upload(self, rows: Iterable[PublicMediaReference]) -> None:
        prepared = tuple(rows)
        repo = self.config.repo_id.strip()

        def create_blob(row: PublicMediaReference) -> tuple[PublicMediaReference, str]:
            payload = self._github_json(
                "POST",
                f"/repos/{repo}/git/blobs",
                payload={
                    "content": base64.b64encode(row.local_path.read_bytes()).decode(
                        "ascii"
                    ),
                    "encoding": "base64",
                },
            )
            sha = str(payload.get("sha") or "")
            if not sha:
                raise RuntimeError("GitHub create-blob response has no sha")
            return row, sha

        with ThreadPoolExecutor(
            max_workers=min(self.config.max_upload_concurrency, len(prepared))
        ) as executor:
            blobs = tuple(executor.map(create_blob, prepared))

        ref_path = (
            f"/repos/{repo}/git/refs/heads/"
            f"{quote(self.config.revision.strip(), safe='')}"
        )
        read_ref_path = (
            f"/repos/{repo}/git/ref/heads/"
            f"{quote(self.config.revision.strip(), safe='')}"
        )
        with _github_ref_update_lock(repo, self.config.revision):
            for attempt in range(1, MAX_GITHUB_REQUEST_ATTEMPTS + 1):
                ref = self._github_json("GET", read_ref_path)
                head_sha = str((ref.get("object") or {}).get("sha") or "")
                if not head_sha:
                    raise RuntimeError("GitHub branch reference has no commit sha")
                commit = self._github_json("GET", f"/repos/{repo}/git/commits/{head_sha}")
                base_tree = str((commit.get("tree") or {}).get("sha") or "")
                if not base_tree:
                    raise RuntimeError("GitHub head commit has no tree sha")
                tree = self._github_json(
                    "POST",
                    f"/repos/{repo}/git/trees",
                    payload={
                        "base_tree": base_tree,
                        "tree": [
                            {
                                "path": row.repo_path,
                                "mode": "100644",
                                "type": "blob",
                                "sha": blob_sha,
                            }
                            for row, blob_sha in blobs
                        ],
                    },
                )
                tree_sha = str(tree.get("sha") or "")
                if not tree_sha:
                    raise RuntimeError("GitHub create-tree response has no sha")
                new_commit = self._github_json(
                    "POST",
                    f"/repos/{repo}/git/commits",
                    payload={
                        "message": (
                            f"Upload {len(prepared)} content-addressed auto-video "
                            "media file(s)"
                        ),
                        "tree": tree_sha,
                        "parents": [head_sha],
                    },
                )
                new_sha = str(new_commit.get("sha") or "")
                if not new_sha:
                    raise RuntimeError("GitHub create-commit response has no sha")
                try:
                    self._github_json(
                        "PATCH",
                        ref_path,
                        payload={"sha": new_sha, "force": False},
                    )
                    return
                except requests.exceptions.HTTPError as exc:
                    status = getattr(getattr(exc, "response", None), "status_code", None)
                    if status not in {409, 422} or attempt == MAX_GITHUB_REQUEST_ATTEMPTS:
                        raise
                    delay = min(float(2 ** (attempt - 1)), 8.0) * random.uniform(0.8, 1.2)
                    with self._lock:
                        self.audit_records.append(
                            {
                                "event": "public_media_retry",
                                "provider": self.provider_name,
                                "phase": "update_ref_conflict",
                                "attempt": attempt,
                                "http_status": status,
                                "retry_delay_seconds": delay,
                                "secrets_recorded": False,
                            }
                        )
                    time.sleep(delay)
        raise AssertionError("unreachable GitHub commit state")

    def _github_json(
        self,
        method: str,
        path: str,
        *,
        payload: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.config.api_base_url.strip().rstrip('/')}{path}"
        for attempt in range(1, MAX_GITHUB_REQUEST_ATTEMPTS + 1):
            try:
                response = self._client().request(
                    method,
                    url,
                    json=dict(payload) if payload is not None else None,
                    timeout=120.0,
                )
            except requests.exceptions.RequestException as exc:
                if attempt == MAX_GITHUB_REQUEST_ATTEMPTS:
                    raise
                delay = _github_retry_delay_seconds(None, attempt)
                with self._lock:
                    self.audit_records.append(
                        {
                            "event": "public_media_retry",
                            "provider": self.provider_name,
                            "phase": f"{method.casefold()}:{path.rsplit('/', 1)[-1]}",
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                            "http_status": None,
                            "retry_delay_seconds": delay,
                            "secrets_recorded": False,
                        }
                    )
                time.sleep(delay)
                continue
            status = int(getattr(response, "status_code", 0) or 0)
            try:
                response.raise_for_status()
            except requests.exceptions.RequestException as exc:
                retryable = status in {408, 429} or status >= 500
                if status == 403:
                    headers = getattr(response, "headers", {}) or {}
                    retryable = str(headers.get("X-RateLimit-Remaining", "")) == "0"
                if not retryable or attempt == MAX_GITHUB_REQUEST_ATTEMPTS:
                    raise
                delay = _github_retry_delay_seconds(response, attempt)
                with self._lock:
                    self.audit_records.append(
                        {
                            "event": "public_media_retry",
                            "provider": self.provider_name,
                            "phase": f"{method.casefold()}:{path.rsplit('/', 1)[-1]}",
                            "attempt": attempt,
                            "error_type": type(exc).__name__,
                            "http_status": status,
                            "retry_delay_seconds": delay,
                            "secrets_recorded": False,
                        }
                    )
                time.sleep(delay)
                continue
            body = response.json()
            if not isinstance(body, dict):
                raise RuntimeError("GitHub API response must be an object")
            return body
        raise AssertionError("unreachable GitHub request state")


class LoadBalancedPublicMediaStore:
    """Route immutable images across HF and GitHub by stable content hash."""

    def __init__(
        self,
        huggingface: HuggingFacePublicMediaStore,
        github: GitHubPublicMediaStore,
        *,
        github_percent: int = 50,
    ) -> None:
        if isinstance(github_percent, bool) or not 1 <= github_percent <= 99:
            raise ValueError("GitHub public media percentage must be in [1, 99]")
        self.huggingface = huggingface
        self.github = github
        self.github_percent = github_percent
        self.audit_records: list[dict[str, Any]] = []
        self.prefetcher: RelayMediaPrefetcher | None = None
        self.identity = {
            "version": LOAD_BALANCED_PUBLIC_MEDIA_TRANSPORT_VERSION,
            "provider": "sha256_load_balanced",
            "allocation": {
                "algorithm": "sha256-prefix-modulo-100",
                "github_percent": github_percent,
            },
            "backends": {
                "huggingface": dict(huggingface.identity),
                "github": dict(github.identity),
            },
            "public_required": True,
        }

    def publish(self, path: Path | str) -> PublicMediaReference:
        return self.publish_many((path,))[0]

    def publish_many(
        self,
        paths: Sequence[Path | str],
    ) -> tuple[PublicMediaReference, ...]:
        if not paths:
            return ()
        groups: dict[str, list[tuple[int, Path | str]]] = {
            "huggingface": [],
            "github": [],
        }
        for index, path in enumerate(paths):
            digest = _sha256_file(Path(path).expanduser().resolve())
            provider = (
                "github"
                if int(digest[:8], 16) % 100 < self.github_percent
                else "huggingface"
            )
            groups[provider].append((index, path))

        output: list[PublicMediaReference | None] = [None] * len(paths)
        child_stores = {
            "huggingface": self.huggingface,
            "github": self.github,
        }
        child_audit_offsets = {
            name: len(store.audit_records) for name, store in child_stores.items()
        }
        resolved_counts = {"huggingface": 0, "github": 0}

        def publish_group(provider: str) -> tuple[str, str, tuple[PublicMediaReference, ...]]:
            store = child_stores[provider]
            rows = groups[provider]
            paths = tuple(path for _index, path in rows)
            actual_provider = provider
            try:
                references = store.publish_many(paths)
            except requests.exceptions.RequestException as exc:
                if provider != "huggingface" or not _hf_commit_quota_exhausted(exc):
                    raise
                # Keep the original content-addressed images. The sibling store
                # performs its own public-repo, upload and manifest checks; no
                # unverified or guessed URL is returned to a visual request.
                references = self.github.publish_many(paths)
                actual_provider = "github"
                self.audit_records.append({
                    "event": "public_media_commit_quota_fallback",
                    "from": "huggingface_dataset", "to": "github_repository",
                    "reason": "huggingface_repository_commit_quota_429",
                    "item_count": len(references),
                    "sha256": [row.sha256 for row in references],
                    "secrets_recorded": False,
                })
            return provider, actual_provider, references

        providers = tuple(name for name, rows in groups.items() if rows)
        with ThreadPoolExecutor(max_workers=len(providers)) as executor:
            futures = tuple(
                executor.submit(publish_group, name) for name in providers
            )
            for future in as_completed(futures):
                provider, actual_provider, references = future.result()
                resolved_counts[actual_provider] += len(references)
                rows = groups[provider]
                if len(rows) != len(references):
                    raise RuntimeError("public media backend returned an incomplete batch")
                for (index, _path), reference in zip(rows, references, strict=True):
                    output[index] = reference
                if self.prefetcher is not None:
                    self.prefetcher.stage(tuple(row.url for row in references))

        if any(row is None for row in output):
            raise RuntimeError("public media load balancer lost an uploaded item")
        references = tuple(row for row in output if row is not None)
        for name, store in child_stores.items():
            self.audit_records.extend(
                dict(row)
                for row in store.audit_records[child_audit_offsets[name] :]
            )
        self.audit_records.append(
            {
                "event": "public_media_resolved",
                "provider": "sha256_load_balanced",
                "item_count": len(references),
                "huggingface_count": resolved_counts["huggingface"],
                "github_count": resolved_counts["github"],
                "sha256": [row.sha256 for row in references],
                "finished_at": datetime.now(timezone.utc).isoformat(),
                "secrets_recorded": False,
            }
        )
        return references


def _hf_commit_quota_exhausted(error: BaseException) -> bool:
    response = getattr(error, "response", None)
    return (getattr(response, "status_code", None) == 429
            and "rate limit for repository commits" in str(error).casefold())


def public_media_store_from_environment(
    *,
    manifest_dir: Path,
    base_url: str | None = None,
) -> PublicMediaStore | None:
    # A local CLIProxy accepts the original JPEG bytes directly in Responses.
    # Keep the configured external stores untouched for the Tailscale relay.
    if base_url is not None:
        from .openai_api import is_loopback_base_url, is_tailscale_relay_base_url
        if is_loopback_base_url(base_url) and not is_tailscale_relay_base_url(base_url):
            return None
    provider = (os.environ.get("AUTO_VIDEO_PUBLIC_MEDIA_PROVIDER") or "").strip()
    if not provider:
        return None
    normalized = provider.casefold().replace("-", "_")
    manifest_dir = manifest_dir.expanduser().resolve()
    if normalized in {"huggingface", "hf"}:
        return _huggingface_store_from_environment(
            manifest_dir / "huggingface_manifest.json"
        )
    if normalized in {"github", "gh"}:
        return _github_store_from_environment(manifest_dir / "github_manifest.json")
    if normalized in {
        "hybrid",
        "load_balanced",
        "huggingface+github",
        "hf+github",
    }:
        raw_percent = os.environ.get("AUTO_VIDEO_GITHUB_MEDIA_PERCENT") or "50"
        try:
            github_percent = int(raw_percent)
        except ValueError as exc:
            raise ValueError(
                "AUTO_VIDEO_GITHUB_MEDIA_PERCENT must be an integer in [1, 99]"
            ) from exc
        return LoadBalancedPublicMediaStore(
            _huggingface_store_from_environment(
                manifest_dir / "huggingface_manifest.json"
            ),
            _github_store_from_environment(manifest_dir / "github_manifest.json"),
            github_percent=github_percent,
        )
    raise ValueError(
        "AUTO_VIDEO_PUBLIC_MEDIA_PROVIDER must be empty, huggingface, github, "
        "or hybrid"
    )


def public_media_transport_label(
    store: PublicMediaStore,
    *,
    batch: bool,
) -> str:
    provider = str(store.identity.get("provider") or "public_media")
    labels = {
        "huggingface_dataset": (
            "huggingface_image_urls" if batch else "huggingface_public_url"
        ),
        "github_repository": (
            "github_image_urls" if batch else "github_public_url"
        ),
        "sha256_load_balanced": (
            "load_balanced_public_image_urls"
            if batch
            else "load_balanced_public_url"
        ),
    }
    return labels.get(
        provider,
        "public_image_urls" if batch else "public_url",
    )


def _huggingface_store_from_environment(
    manifest_path: Path,
) -> HuggingFacePublicMediaStore:
    repo_id = (os.environ.get("AUTO_VIDEO_HF_MEDIA_REPO_ID") or "").strip()
    if not repo_id:
        raise ValueError(
            "Hugging Face public media transport requires AUTO_VIDEO_HF_MEDIA_REPO_ID"
        )
    token = (os.environ.get("HF_TOKEN") or "").strip() or None
    return HuggingFacePublicMediaStore(
        HuggingFacePublicMediaConfig(
            repo_id=repo_id,
            manifest_path=manifest_path,
            revision=(
                os.environ.get("AUTO_VIDEO_HF_MEDIA_REVISION") or "main"
            ).strip(),
            path_prefix=(
                os.environ.get("AUTO_VIDEO_HF_MEDIA_PATH_PREFIX")
                or "auto-video-media"
            ).strip(),
            token=token,
            max_upload_concurrency=int(
                os.environ.get("AUTO_VIDEO_HF_UPLOAD_MAX_CONCURRENCY")
                or DEFAULT_HF_UPLOAD_MAX_CONCURRENCY
            ),
        )
    )


def _github_store_from_environment(manifest_path: Path) -> GitHubPublicMediaStore:
    repo_id = (os.environ.get("AUTO_VIDEO_GITHUB_MEDIA_REPO_ID") or "").strip()
    if not repo_id:
        raise ValueError(
            "GitHub public media transport requires AUTO_VIDEO_GITHUB_MEDIA_REPO_ID"
        )
    token = (
        (os.environ.get("GITHUB_TOKEN") or "").strip()
        or (os.environ.get("GH_TOKEN") or "").strip()
        or _read_secret_file(os.environ.get("AUTO_VIDEO_GITHUB_TOKEN_FILE"))
    )
    if not token:
        raise ValueError(
            "GitHub public media transport requires GITHUB_TOKEN, GH_TOKEN, or "
            "AUTO_VIDEO_GITHUB_TOKEN_FILE"
        )
    return GitHubPublicMediaStore(
        GitHubPublicMediaConfig(
            repo_id=repo_id,
            manifest_path=manifest_path,
            token=token,
            revision=(
                os.environ.get("AUTO_VIDEO_GITHUB_MEDIA_REVISION") or "main"
            ).strip(),
            path_prefix=(
                os.environ.get("AUTO_VIDEO_GITHUB_MEDIA_PATH_PREFIX")
                or "auto-video-media"
            ).strip(),
            api_base_url=(
                os.environ.get("AUTO_VIDEO_GITHUB_API_BASE_URL")
                or "https://api.github.com"
            ).strip(),
            raw_base_url=(
                os.environ.get("AUTO_VIDEO_GITHUB_RAW_BASE_URL")
                or "https://raw.githubusercontent.com"
            ).strip(),
            max_upload_concurrency=int(
                os.environ.get("AUTO_VIDEO_GITHUB_UPLOAD_MAX_CONCURRENCY")
                or DEFAULT_GITHUB_UPLOAD_MAX_CONCURRENCY
            ),
        )
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_secret_file(raw_path: str | None) -> str:
    if not raw_path or not raw_path.strip():
        return ""
    path = Path(raw_path).expanduser()
    if not path.is_file():
        return ""
    return path.read_text(encoding="utf-8").strip()


def _hub_retry_delay_seconds(response: Any, attempt: int) -> float:
    headers = getattr(response, "headers", None) or {}
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is not None:
        try:
            return min(max(float(raw), 0.0), 60.0)
        except (TypeError, ValueError):
            pass
    return min(2.0 ** (attempt - 1), 16.0) * random.uniform(0.8, 1.2)


def _github_retry_delay_seconds(response: Any, attempt: int) -> float:
    headers = getattr(response, "headers", None) or {}
    raw = headers.get("Retry-After") if hasattr(headers, "get") else None
    if raw is not None:
        try:
            return min(max(float(raw), 0.0), 60.0)
        except (TypeError, ValueError):
            pass
    reset = headers.get("X-RateLimit-Reset") if hasattr(headers, "get") else None
    if reset is not None:
        try:
            return min(max(float(reset) - time.time(), 0.0), 60.0)
        except (TypeError, ValueError):
            pass
    return min(2.0 ** (attempt - 1), 16.0) * random.uniform(0.8, 1.2)
