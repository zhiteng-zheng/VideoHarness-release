"""Execute byte-identical media tools from an explicitly enabled local cache.

Tool paths in requests, fingerprints and provenance remain the original paths.
Only physical process launch uses the validated executable copy.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Mapping, Sequence

_VALIDATION_LOCK = threading.Lock()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def manifest_identity(manifest: dict) -> str:
    payload = {k: v for k, v in manifest.items() if k != 'bundle_id'}
    return hashlib.sha256(json.dumps(payload, sort_keys=True,
                                  separators=(',', ':')).encode()).hexdigest()


@lru_cache(maxsize=4)
def _validated_mapping(manifest_path: str) -> dict[str, str]:
    try:
        manifest = json.loads(Path(manifest_path).read_text())
        if manifest.get('version') != 1 or manifest_identity(manifest) != manifest['bundle_id']:
            raise ValueError('invalid media runtime manifest')
        root = Path(manifest['local_root']) / manifest['bundle_id']
        if not root.is_dir():
            raise FileNotFoundError('local media runtime is not staged')
        for item in manifest['files']:
            relative = Path(item['relative_path'])
            if relative.is_absolute() or '..' in relative.parts:
                raise ValueError('invalid cache-relative path')
            cached = root / relative
            original = Path(item['source_path'])
            # Check both copies once per process, before using any cached code.
            if file_sha256(cached) != item['sha256'] or file_sha256(original) != item['sha256']:
                raise ValueError('media runtime file hash mismatch')
        result = {}
        for name in ('ffmpeg', 'ffprobe'):
            source = str(Path(manifest['executables'][name]['source_path']).resolve())
            target = root / manifest['executables'][name]['relative_path']
            if not os.access(target, os.X_OK):
                raise ValueError('cached media executable is not executable')
            result[source] = str(target)
        print('[media-runtime] validated byte-identical local FFmpeg/FFprobe cache: '
              + manifest['bundle_id'][:16], file=sys.stderr, flush=True)
        return result
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # A cache is an optimization. The original known tool remains the
        # ordinary execution route if this optional cache cannot be verified.
        print('[media-runtime] using original tools: ' + type(exc).__name__,
              file=sys.stderr, flush=True)
        return {}


def cached_media_command(command: Sequence[str]) -> list[str]:
    result = list(command)
    manifest = os.environ.get('AUTO_VIDEO_LOCAL_MEDIA_RUNTIME_MANIFEST', '')
    if not result or not manifest or os.environ.get('AUTO_VIDEO_LOCAL_MEDIA_RUNTIME', '0') != '1':
        return result
    with _VALIDATION_LOCK:
        mapping = _validated_mapping(manifest)
    # Existing commands use the frozen, resolved explicit tool path. Avoid
    # resolving anything on the network filesystem in this per-frame hot path.
    result[0] = mapping.get(str(result[0]), result[0])
    return result


def cached_media_environment(
    command: Sequence[str], environment: Mapping[str, str] | None,
) -> dict[str, str] | None:
    """Make GPU dlopen use the verified local driver and dependency copies."""
    if environment is None:
        return None
    result = dict(environment)
    cached = cached_media_command(command)
    if cached and cached[0] != command[0]:
        library = str(Path(cached[0]).parent.parent / 'lib')
        existing = result.get('LD_LIBRARY_PATH', '')
        result['LD_LIBRARY_PATH'] = library + (':' + existing if existing else '')
    return result
