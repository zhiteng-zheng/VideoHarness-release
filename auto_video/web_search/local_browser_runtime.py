"""Use a sealed, byte-identical Playwright driver on the local filesystem."""
from __future__ import annotations

import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from auto_video.shot_intelligence.local_media_runtime import file_sha256, manifest_identity

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / 'ui/.runtime/playwright_driver_cache.json'


def install_local_browser_scratch() -> bool:
    """Keep disposable browser profiles off the persistent media filesystem."""
    if not sys.platform.startswith('linux'):
        return False
    from playwright._impl import _transport
    current = _transport.get_driver_env
    if getattr(current, '_auto_video_local_scratch', False):
        return True
    root = Path(os.environ.get('AUTO_VIDEO_BROWSER_SCRATCH_ROOT', '/tmp/auto-video-browser-scratch'))
    if not root.is_absolute():
        return False
    try:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        if not root.is_dir() or not os.access(root, os.W_OK | os.X_OK):
            return False
    except OSError:
        return False

    def local_environment():
        # Override only the Node child's ephemeral directories. Asset save_as
        # destinations and the Python pipeline environment remain unchanged.
        env = dict(current())
        env.update(TMPDIR=str(root), TMP=str(root), TEMP=str(root))
        return env

    local_environment._auto_video_local_scratch = True
    _transport.get_driver_env = local_environment
    return True


@lru_cache(maxsize=4)
def validated_driver(manifest_path: str, original_node: str, original_cli: str, version: str):
    try:
        manifest = json.loads(Path(manifest_path).read_text())
        if not manifest.get('enabled') or manifest['version'] != 1:
            return None
        if manifest_identity(manifest) != manifest['bundle_id']:
            return None
        if (manifest['original_node'], manifest['original_cli'], manifest['playwright_version']) != (
                original_node, original_cli, version):
            return None
        root = Path(manifest['local_root']) / manifest['bundle_id']
        # Boot restoration checks the complete installed source tree once.
        # Workers check every local byte without repeated shared-directory lookups.
        for item in manifest['files']:
            relative = Path(item['relative_path'])
            if relative.is_absolute() or '..' in relative.parts:
                return None
            if file_sha256(root / relative) != item['sha256']:
                return None
        node, cli = str(root / 'node'), str(root / 'package/cli.js')
        if not os.access(node, os.X_OK):
            return None
        return node, cli
    except (OSError, ValueError, KeyError, TypeError):
        return None


def install_local_browser_runtime() -> bool:
    from playwright._impl import _transport
    from playwright._repo_version import version

    current = _transport.compute_driver_executable
    if getattr(current, '_auto_video_local_cache', False):
        return True
    original_node, original_cli = current()
    path = str(DEFAULT_MANIFEST)
    cached = validated_driver(path, original_node, original_cli, version)
    if cached is None:
        return False

    def local_driver():
        # Preserve explicit Node overrides and the original driver's selection.
        selected = current()
        return cached if selected == (original_node, original_cli) else selected

    local_driver._auto_video_local_cache = True
    _transport.compute_driver_executable = local_driver
    print('[browser-runtime] validated byte-identical local Playwright driver', flush=True)
    return True
