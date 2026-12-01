from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any


WORKER_SCHEMA_VERSION = "1.1.0"
WORD_PAYLOAD_SCHEMA_VERSION = "1.2.0"


def serialize_word_timestamps(words: Any) -> list[dict[str, Any]]:
    """Keep measured positive word intervals; never invent missing timings."""
    result = []
    for word in words:
        if word.start is None or word.end is None:
            continue
        start, end = float(word.start), float(word.end)
        text = str(word.word or "")
        if text.strip() and math.isfinite(start) and math.isfinite(end) and 0 <= start < end:
            result.append({"word": text, "start": round(start, 6), "end": round(end, 6)})
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run project-local faster-whisper without importing its vendor tree globally."
    )
    parser.add_argument("--vendor-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--compute-type", required=True)
    parser.add_argument("--language", default="en")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--vad-filter", action="store_true")
    parser.add_argument("--include-word-timestamps", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    vendor_dir = args.vendor_dir.expanduser().resolve()
    model_dir = args.model_dir.expanduser().resolve()
    source = args.source.expanduser().resolve()
    destination = args.result_json.expanduser().resolve()
    if not (vendor_dir / "faster_whisper" / "__init__.py").is_file():
        raise FileNotFoundError(f"incomplete faster-whisper vendor directory: {vendor_dir}")
    if not (model_dir / "model.bin").is_file():
        raise FileNotFoundError(f"incomplete faster-whisper model directory: {model_dir}")
    if not source.is_file():
        raise FileNotFoundError(source)
    if args.beam_size <= 0:
        raise ValueError("beam-size must be positive")
    for label, value in (
        ("source-sha256", args.source_sha256),
        ("model-sha256", args.model_sha256),
    ):
        if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
            raise ValueError(f"{label} must be a lowercase SHA-256 digest")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(vendor_dir))
    dll_handles: list[Any] = []
    if os.name == "nt" and args.device == "cuda":
        cuda_dll_dirs = (
            vendor_dir / "nvidia" / "cublas" / "bin",
            vendor_dir / "nvidia" / "cudnn" / "bin",
        )
        for directory in cuda_dll_dirs:
            if not directory.is_dir():
                raise FileNotFoundError(f"project-local CUDA runtime is incomplete: {directory}")
            dll_handles.append(os.add_dll_directory(str(directory)))
        os.environ["PATH"] = os.pathsep.join(
            [str(path) for path in cuda_dll_dirs] + [os.environ.get("PATH", "")]
        )

    import ctranslate2
    import faster_whisper
    from faster_whisper import WhisperModel

    load_started = time.perf_counter()
    model = WhisperModel(
        str(model_dir),
        device=args.device,
        compute_type=args.compute_type,
        local_files_only=True,
    )
    load_seconds = time.perf_counter() - load_started
    transcribe_started = time.perf_counter()
    raw_segments, info = model.transcribe(
        str(source),
        language=args.language or None,
        beam_size=args.beam_size,
        word_timestamps=True,
        vad_filter=args.vad_filter,
        condition_on_previous_text=False,
    )

    segments: list[dict[str, Any]] = []
    word_count = 0
    timestamped_word_count = 0
    for raw in raw_segments:
        text = str(raw.text or "").strip()
        start = float(raw.start)
        end = float(raw.end)
        if not text or not math.isfinite(start) or not math.isfinite(end) or end <= start:
            continue
        words = tuple(raw.words or ())
        word_count += len(words)
        timestamped_word_count += sum(
            1
            for word in words
            if word.start is not None
            and word.end is not None
            and math.isfinite(float(word.start))
            and math.isfinite(float(word.end))
            and float(word.end) > float(word.start)
        )
        confidence = math.exp(min(0.0, float(raw.avg_logprob)))
        segments.append(
            {
                "segment_id": f"segment_{len(segments) + 1:04d}",
                "start": round(start, 6),
                "end": round(end, 6),
                "text": text,
                "language": str(info.language or args.language or "unknown"),
                "confidence": round(min(1.0, max(0.0, confidence)), 6),
            }
        )
        if args.include_word_timestamps:
            segments[-1]["words"] = serialize_word_timestamps(words)
    if not segments:
        raise ValueError("faster-whisper returned no non-empty timestamped speech segments")

    payload = {
        "schema_version": WORD_PAYLOAD_SCHEMA_VERSION if args.include_word_timestamps else WORKER_SCHEMA_VERSION,
        "backend": "faster-whisper",
        "faster_whisper_version": str(getattr(faster_whisper, "__version__", "unknown")),
        "ctranslate2_version": str(getattr(ctranslate2, "__version__", "unknown")),
        "model": model_dir.name,
        "model_sha256": args.model_sha256,
        "source_sha256": args.source_sha256,
        "device": args.device,
        "compute_type": args.compute_type,
        "configured_language": args.language or "auto",
        "detected_language": str(info.language or "unknown"),
        "language_probability": round(float(info.language_probability), 6),
        "source_duration_seconds": round(float(info.duration), 6),
        "duration_after_vad_seconds": round(float(info.duration_after_vad), 6),
        "beam_size": args.beam_size,
        "vad_filter": bool(args.vad_filter),
        "condition_on_previous_text": False,
        "word_timestamps": True,
        "word_count": word_count,
        "timestamped_word_count": timestamped_word_count,
        "model_load_seconds": round(load_seconds, 6),
        "transcribe_seconds": round(time.perf_counter() - transcribe_started, 6),
        "segments": segments,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    temporary.replace(destination)
    del dll_handles
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
