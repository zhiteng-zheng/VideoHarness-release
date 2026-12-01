from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from .analyzers import VisualAnalyzer
from .schema import FrameSample, VisualAnalysis
from .semantic_schema import visual_analysis_from_dict


class AnalysisCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir.expanduser().resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def analyze(
        self,
        frames: Sequence[FrameSample],
        analyzer: VisualAnalyzer,
        *,
        force: bool = False,
    ) -> tuple[VisualAnalysis, bool, str]:
        cached, image_hash = self.lookup(frames, analyzer, force=force)
        if cached is not None:
            return cached, True, image_hash

        analysis = analyzer.analyze_frames(frames)
        analysis.validate()
        self.store(frames, analyzer, analysis, image_hash=image_hash)
        return analysis, False, image_hash

    def lookup(
        self,
        frames: Sequence[FrameSample],
        analyzer: VisualAnalyzer,
        *,
        force: bool = False,
    ) -> tuple[VisualAnalysis | None, str]:
        image_hash = hash_frames(frames)
        namespace = str(getattr(analyzer, "cache_namespace", analyzer.name))
        cache_key = hashlib.sha256(
            f"{namespace}:{image_hash}".encode("utf-8")
        ).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.json"
        if cache_path.is_file() and not force:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("image_hash") == image_hash
                and cached.get("analyzer_namespace") == namespace
            ):
                return visual_analysis_from_dict(cached["analysis"]), image_hash
        if not force and getattr(analyzer, "public_media_store", object()) is None:
            for previous_namespace in getattr(analyzer, "inline_transport_previous_namespaces", ()):
                prior_key = hashlib.sha256(f"{previous_namespace}:{image_hash}".encode("utf-8")).hexdigest()
                prior_path = self.cache_dir / f"{prior_key}.json"
                if not prior_path.is_file():
                    continue
                cached = json.loads(prior_path.read_text(encoding="utf-8"))
                if (cached.get("cache_version") == 1 and cached.get("cache_key") == prior_key
                        and cached.get("image_hash") == image_hash
                        and cached.get("analyzer_namespace") == previous_namespace):
                    analysis = visual_analysis_from_dict(cached["analysis"])
                    receipt = {"event": "inline_image_transport_cache_reuse", "image_hash": image_hash,
                               "previous_namespace": previous_namespace, "active_namespace": namespace,
                               "previous_cache_sha256": hashlib.sha256(prior_path.read_bytes()).hexdigest(),
                               "analysis_recomputed": False}
                    with (self.cache_dir / "inline_transport_cache_reuse.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(receipt, sort_keys=True) + "\n")
                    return analysis, image_hash
        return None, image_hash

    def store(
        self,
        frames: Sequence[FrameSample],
        analyzer: VisualAnalyzer,
        analysis: VisualAnalysis,
        *,
        image_hash: str | None = None,
    ) -> Path:
        analysis.validate()
        resolved_hash = image_hash or hash_frames(frames)
        namespace = str(getattr(analyzer, "cache_namespace", analyzer.name))
        cache_key = hashlib.sha256(
            f"{namespace}:{resolved_hash}".encode("utf-8")
        ).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.json"
        payload = {
            "cache_version": 1,
            "cache_key": cache_key,
            "image_hash": resolved_hash,
            "analyzer": analyzer.name,
            "analyzer_namespace": namespace,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "analysis": asdict(analysis),
        }
        _atomic_write(cache_path, payload)
        return cache_path


def hash_frames(frames: Sequence[FrameSample]) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        path = Path(frame.path)
        if not path.is_file():
            raise FileNotFoundError(path)
        digest.update(frame.position.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def _atomic_write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
        newline="\n",
    )
    os.replace(temporary, path)
