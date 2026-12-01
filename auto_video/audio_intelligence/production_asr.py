from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import requests

from auto_video.model_inference.openai_api import requests_session_for_base_url

from .asr_pipeline import ASRBackend, LocalASRBackend


@dataclass(frozen=True)
class LocalFasterWhisperConfig:
    vendor_path: Path
    model_path: Path
    work_dir: Path
    worker_path: Path
    python_path: Path = Path(sys.executable)
    device: str = "cuda"
    compute_type: str = "int8_float16"
    language: str = "en"
    beam_size: int = 5
    vad_filter: bool = True
    timeout_seconds: float = 7200.0
    model_revision: str = "c3058b475261292e64a0412df1d2681c06260fab"

    def validate(self) -> None:
        vendor = self.vendor_path.expanduser().resolve()
        model = self.model_path.expanduser().resolve()
        required = (
            vendor / "faster_whisper" / "__init__.py",
            model / "model.bin",
            model / "config.json",
            model / "tokenizer.json",
            self.worker_path.expanduser().resolve(),
            self.python_path.expanduser().resolve(),
        )
        if self.device == "cuda" and os.name == "nt":
            required += (
                vendor / "nvidia" / "cublas" / "bin" / "cublas64_12.dll",
                vendor / "nvidia" / "cudnn" / "bin" / "cudnn64_9.dll",
            )
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
        if self.device not in {"cpu", "cuda"}:
            raise ValueError("faster-whisper device must be cpu or cuda")
        if not self.compute_type.strip():
            raise ValueError("faster-whisper compute_type is required")
        if not self.language.strip():
            raise ValueError("faster-whisper language is required")
        if self.beam_size <= 0 or self.timeout_seconds <= 0:
            raise ValueError("faster-whisper beam size and timeout must be positive")


class LocalFasterWhisperBackend(LocalASRBackend):
    """Isolated project-local faster-whisper backend with no network access."""

    def __init__(self, config: LocalFasterWhisperConfig) -> None:
        config.validate()
        self.config = config
        self.vendor_path = config.vendor_path.expanduser().resolve()
        self.model_path = config.model_path.expanduser().resolve()
        self.work_dir = config.work_dir.expanduser().resolve()
        self.worker_path = config.worker_path.expanduser().resolve()
        self.python_path = config.python_path.expanduser().resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.name = (
            f"local-faster-whisper:{self.model_path.name}:"
            f"{config.device}:{config.compute_type}:{config.language}:v1"
        )
        self._audit: list[dict[str, Any]] = []
        self._metadata: dict[str, Any] = {}
        self._model_sha256: str | None = None

    @property
    def provenance(self) -> Mapping[str, Any]:
        return {
            "backend_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "backend": self.name,
            "model": self.model_path.name,
            "model_path": str(self.model_path),
            "model_revision": self.config.model_revision,
            "model_sha256": self._model_sha256,
            "vendor_path": str(self.vendor_path),
            "faster_whisper_version": self._metadata.get("faster_whisper_version"),
            "ctranslate2_version": self._metadata.get("ctranslate2_version"),
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "configured_language": self.config.language,
            "detected_language": self._metadata.get("detected_language"),
            "language_probability": self._metadata.get("language_probability"),
            "timestamp_source": "faster-whisper segment and word timestamps",
            "confidence_policy": "exp(avg_logprob), clamped to [0, 1]",
            "beam_size": self.config.beam_size,
            "vad_filter": self.config.vad_filter,
            "word_timestamps": True,
            "condition_on_previous_text": False,
            "word_count": self._metadata.get("word_count"),
            "timestamped_word_count": self._metadata.get("timestamped_word_count"),
            "request_count": 0,
            "operation_count": len(self._audit),
            "calls": list(self._audit),
            "network_used": False,
        }

    def transcribe(self, source_video: Path, *, include_word_timestamps: bool = False) -> Sequence[Mapping[str, Any]]:
        source = source_video.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        self._model_sha256 = _sha256(self.model_path / "model.bin")
        source_sha256 = _sha256(source)
        cache_identity = {
            "worker_schema_version": "1.2.0" if include_word_timestamps else "1.1.0",
            "source_sha256": source_sha256,
            "model_sha256": self._model_sha256,
            "model_revision": self.config.model_revision,
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "language": self.config.language,
            "beam_size": self.config.beam_size,
            "vad_filter": self.config.vad_filter,
            "condition_on_previous_text": False,
            "word_timestamps": True,
        }
        cache_key = hashlib.sha256(
            json.dumps(
                cache_identity,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        result_path = self.work_dir / f"faster_whisper_{cache_key}.json"
        if result_path.is_file():
            payload, rows = self._validated_result(
                result_path,
                source_sha256=source_sha256,
                include_word_timestamps=include_word_timestamps,
            )
            self._set_metadata(payload)
            self._audit.append(
                {
                    "operation": "transcribe_cache_hit",
                    "success": True,
                    "cache_key": cache_key,
                    "source_sha256": source_sha256,
                    "result_sha256": _sha256(result_path),
                    "segment_count": len(rows),
                    "network_used": False,
                }
            )
            return _ordered_non_overlapping([dict(row) for row in rows])
        command = [
            str(self.python_path),
            str(self.worker_path),
            "--vendor-dir",
            str(self.vendor_path),
            "--model-dir",
            str(self.model_path),
            "--source",
            str(source),
            "--source-sha256",
            source_sha256,
            "--model-sha256",
            self._model_sha256,
            "--result-json",
            str(result_path),
            "--device",
            self.config.device,
            "--compute-type",
            self.config.compute_type,
            "--language",
            self.config.language,
            "--beam-size",
            str(self.config.beam_size),
        ]
        if self.config.vad_filter:
            command.append("--vad-filter")
        if include_word_timestamps:
            command.append("--include-word-timestamps")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(self.vendor_path)
        if sys.platform.startswith("linux"):
            # Linux wheels keep CUDA libraries in project-local directories.
            # Scope this search path to the isolated Whisper worker so Foley's
            # independent Torch/CUDA environment is not affected.
            native_paths = [
                self.vendor_path / "nvidia" / "cublas" / "lib",
                self.vendor_path / "nvidia" / "cudnn" / "lib",
            ]
            environment["LD_LIBRARY_PATH"] = os.pathsep.join(
                [str(path) for path in native_paths if path.is_dir()]
                + ([environment["LD_LIBRARY_PATH"]] if environment.get("LD_LIBRARY_PATH") else [])
            )
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        started = time.perf_counter()
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=environment,
            timeout=self.config.timeout_seconds,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        elapsed = round(time.perf_counter() - started, 6)
        if result.returncode != 0:
            self._audit.append(
                {
                    "operation": "transcribe",
                    "success": False,
                    "returncode": result.returncode,
                    "stderr_sha256": hashlib.sha256(
                        result.stderr.encode("utf-8")
                    ).hexdigest(),
                    "duration_seconds": elapsed,
                }
            )
            raise RuntimeError(
                f"faster-whisper worker failed with code {result.returncode}: "
                f"{result.stderr.strip()[-1000:]}"
            )
        if not result_path.is_file():
            raise RuntimeError("faster-whisper worker did not produce its result artifact")
        payload, rows = self._validated_result(
            result_path,
            source_sha256=source_sha256,
            include_word_timestamps=include_word_timestamps,
        )
        self._set_metadata(payload)
        self._audit.append(
            {
                "operation": "transcribe",
                "success": True,
                "cache_key": cache_key,
                "source_sha256": source_sha256,
                "result_sha256": _sha256(result_path),
                "segment_count": len(rows),
                "model_load_seconds": payload.get("model_load_seconds"),
                "transcribe_seconds": payload.get("transcribe_seconds"),
                "duration_seconds": elapsed,
                "network_used": False,
            }
        )
        return _ordered_non_overlapping([dict(row) for row in rows])

    def _validated_result(
        self,
        result_path: Path,
        *,
        source_sha256: str,
        include_word_timestamps: bool = False,
    ) -> tuple[Mapping[str, Any], list[Any]]:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
        expected_schema = "1.2.0" if include_word_timestamps else "1.1.0"
        if not isinstance(payload, Mapping) or payload.get("schema_version") != expected_schema:
            raise ValueError("unsupported faster-whisper worker result")
        expected = {
            "source_sha256": source_sha256,
            "model_sha256": self._model_sha256,
            "model": self.model_path.name,
            "device": self.config.device,
            "compute_type": self.config.compute_type,
            "configured_language": self.config.language,
            "beam_size": self.config.beam_size,
            "vad_filter": self.config.vad_filter,
            "condition_on_previous_text": False,
            "word_timestamps": True,
        }
        mismatches = [
            field
            for field, value in expected.items()
            if payload.get(field) != value
        ]
        if mismatches:
            raise ValueError(
                "faster-whisper cache identity mismatch: " + ", ".join(mismatches)
            )
        rows = payload.get("segments")
        if not isinstance(rows, list) or not rows:
            raise ValueError("faster-whisper worker result requires non-empty segments")
        if include_word_timestamps and any(not isinstance(row.get("words"), list) or not row["words"] for row in rows):
            raise ValueError("faster-whisper word payload requires measured words in every segment")
        return payload, rows

    def _set_metadata(self, payload: Mapping[str, Any]) -> None:
        self._metadata = {
            key: payload.get(key)
            for key in (
                "faster_whisper_version",
                "ctranslate2_version",
                "detected_language",
                "language_probability",
                "word_count",
                "timestamped_word_count",
            )
        }


@dataclass(frozen=True)
class LocalFunASRConfig:
    model_path: Path
    work_dir: Path
    ffmpeg_path: Path
    ffprobe_path: Path
    device: str = "cpu"
    language: str = "auto"
    chunk_seconds: float = 30.0
    batch_size_seconds: int = 60
    confidence_when_unavailable: float = 0.5
    cuda_worker_url: str | None = None

    def validate(self) -> None:
        model = self.model_path.expanduser().resolve()
        if not (model / "model.pt").is_file() or not (model / "config.yaml").is_file():
            raise FileNotFoundError(f"FunASR model cache is incomplete: {model}")
        for tool in (self.ffmpeg_path, self.ffprobe_path):
            if not tool.expanduser().resolve().is_file():
                raise FileNotFoundError(tool)
        if self.device not in {"cpu", "cuda", "cuda:0"}:
            raise ValueError("FunASR device must be cpu or cuda")
        if self.cuda_worker_url:
            from urllib.parse import urlparse
            endpoint = urlparse(self.cuda_worker_url)
            if (self.device not in {"cuda", "cuda:0"} or endpoint.scheme != "http"
                    or endpoint.hostname not in {"127.0.0.1", "localhost"}
                    or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
                raise ValueError("FunASR CUDA worker requires loopback HTTP and a CUDA device")
        if self.chunk_seconds <= 0 or self.batch_size_seconds <= 0:
            raise ValueError("FunASR chunk and batch durations must be positive")
        if not 0.0 <= self.confidence_when_unavailable <= 1.0:
            raise ValueError("fallback confidence must be between 0 and 1")


class LocalFunASRBackend(LocalASRBackend):
    """Production local ASR using a fully cached FunASR model and real timestamps."""

    def __init__(self, config: LocalFunASRConfig) -> None:
        config.validate()
        self.config = config
        self.model_path = config.model_path.expanduser().resolve()
        self.work_dir = config.work_dir.expanduser().resolve()
        self.ffmpeg = config.ffmpeg_path.expanduser().resolve()
        self.ffprobe = config.ffprobe_path.expanduser().resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.name = f"local-funasr:{self.model_path.name}"
        self._audit: list[dict[str, Any]] = []
        self._model_sha256: str | None = None
        self._package_version = "unknown"
        self._cuda_worker_metadata: dict[str, Any] = {}

    @property
    def supports_concurrent_transcription(self) -> bool:
        # Only the isolated worker owns separate models and per-request scratch
        # directories. In-process FunASR shares its chunk paths and stays serial.
        return bool(self.config.cuda_worker_url)

    @property
    def provenance(self) -> Mapping[str, Any]:
        return {
            "backend_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "backend": self.name,
            "model": self.model_path.name,
            "model_path": str(self.model_path),
            "model_sha256": self._model_sha256,
            "funasr_version": self._package_version,
            "device": self.config.device,
            "configured_language": self.config.language,
            "timestamp_source": "FunASR token timestamps with chunk offsets",
            "confidence_policy": (
                "backend confidence/score when available; otherwise explicit configured sentinel"
            ),
            "confidence_when_unavailable": self.config.confidence_when_unavailable,
            "chunk_seconds": self.config.chunk_seconds,
            "request_count": len(self._audit),
            "calls": list(self._audit),
            "network_used": False,
            **({"cuda_worker": dict(self._cuda_worker_metadata)} if self.config.cuda_worker_url else {}),
        }

    def transcribe(
        self,
        source_video: Path,
        *,
        include_token_timestamps: bool = False,
    ) -> Sequence[Mapping[str, Any]]:
        source = source_video.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if self.config.cuda_worker_url:
            return self._transcribe_cuda_worker(source, include_token_timestamps=include_token_timestamps)
        self._model_sha256 = _sha256(self.model_path / "model.pt")
        from funasr import AutoModel
        import funasr

        self._package_version = str(getattr(funasr, "__version__", "unknown"))
        load_started = time.perf_counter()
        model = AutoModel(
            model=str(self.model_path),
            device=self.config.device,
            disable_update=True,
            disable_pbar=True,
        )
        self._audit.append(
            {
                "operation": "load_model",
                "duration_seconds": round(time.perf_counter() - load_started, 6),
                "success": True,
            }
        )
        duration = _probe_duration(self.ffprobe, source)
        segments: list[dict[str, Any]] = []
        chunks_dir = self.work_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        for index, offset in enumerate(_chunk_offsets(duration, self.config.chunk_seconds), 1):
            chunk_duration = min(self.config.chunk_seconds, duration - offset)
            chunk_path = chunks_dir / f"chunk_{index:04d}.wav"
            command = [
                str(self.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                "-ss", _number(offset), "-t", _number(chunk_duration), "-i", str(source),
                "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(chunk_path),
            ]
            _run_command(command)
            segments.extend(
                self._transcribe_chunk(
                    model,
                    chunk_path,
                    index,
                    offset,
                    chunk_duration,
                    include_token_timestamps=include_token_timestamps,
                )
            )
        if not segments:
            raise ValueError("FunASR returned no non-empty speech segments")
        return _ordered_non_overlapping(segments)

    def _transcribe_cuda_worker(self, source: Path, *, include_token_timestamps: bool) -> Sequence[Mapping[str, Any]]:
        # The isolated worker executes this exact backend and model, including
        # the existing chunking, confidence and real timestamp conversion.
        self._model_sha256 = _sha256(self.model_path / "model.pt")
        source_sha256 = _sha256(source)
        payload = {
            "schema_version": "1.0.0", "source": str(source), "source_sha256": source_sha256,
            "model_path": str(self.model_path), "model_sha256": self._model_sha256,
            "language": self.config.language, "chunk_seconds": self.config.chunk_seconds,
            "batch_size_seconds": self.config.batch_size_seconds,
            "confidence_when_unavailable": self.config.confidence_when_unavailable,
            "include_token_timestamps": include_token_timestamps,
        }
        started = time.perf_counter()
        from .local_asr_dispatch import dispatch_configuration, HYBRID_WORKER_POLICY
        dispatch = dispatch_configuration(self.config.cuda_worker_url)
        worker_url = dispatch['worker_url'] if dispatch else self.config.cuda_worker_url
        with requests.Session() as session:
            session.trust_env = False
            response = session.post(worker_url.rstrip("/") + "/transcribe",
                                    json=payload, timeout=(10, 7200))
            if response.status_code == 422 and response.json().get("error_code") == "no_speech":
                raise ValueError("FunASR returned no non-empty speech segments")
            response.raise_for_status()
            result = response.json()
        valid_device = result.get('device') == 'cuda' or (
            dispatch is not None and result.get('device') == 'cpu'
            and result.get('worker_policy') == HYBRID_WORKER_POLICY)
        if (result.get("schema_version") != "1.0.0" or result.get("source_sha256") != source_sha256
                or result.get("model_sha256") != self._model_sha256 or not valid_device
                or not isinstance(result.get("segments"), list) or not result["segments"]):
            raise ValueError("FunASR CUDA worker returned an invalid or mismatched result")
        self._package_version = str(result["funasr_version"])
        self._cuda_worker_metadata = {key: result[key] for key in ("torch_version", "device", "worker_policy")}
        if dispatch:
            self._cuda_worker_metadata.update(requested_device=self.config.device,
                                             gpu_workers=dispatch['gpu_workers'],
                                             cpu_workers=dispatch['cpu_workers'])
        self._audit.append({"operation": "cuda_worker_transcribe" if result['device'] == 'cuda' else 'cpu_worker_transcribe',
                            "execution_device": result['device'],
                            "duration_seconds": round(time.perf_counter() - started, 6), "success": True})
        return _ordered_non_overlapping(result["segments"])

    def _transcribe_chunk(
        self,
        model: Any,
        chunk_path: Path,
        chunk_index: int,
        offset: float,
        chunk_duration: float,
        *,
        include_token_timestamps: bool = False,
    ) -> list[dict[str, Any]]:
        started = time.perf_counter()
        try:
            audio_samples = _read_pcm16_mono_wav(
                chunk_path, expected_sample_rate=16000
            )
        except _EmptyAudioChunkError:
            # A valid video can outlast its audio track (for example, a silent
            # logo/end card).  FFmpeg then emits a header-only WAV for a chunk
            # whose offset is beyond the audio stream.  This is an expected
            # transcript gap, not a corrupt source or an ASR failure.
            self._audit.append(
                {
                    "operation": "skip_empty_audio_chunk",
                    "chunk_index": chunk_index,
                    "source_offset": round(offset, 6),
                    "source_duration": round(chunk_duration, 6),
                    "input_sha256": _sha256(chunk_path),
                    "segment_count": 0,
                    "duration_seconds": round(time.perf_counter() - started, 6),
                    "success": True,
                }
            )
            return []
        result = model.generate(
            input=audio_samples,
            batch_size_s=self.config.batch_size_seconds,
            pred_timestamp=True,
        )
        elapsed = round(time.perf_counter() - started, 6)
        if not isinstance(result, list):
            raise ValueError("FunASR result must be an array")
        output: list[dict[str, Any]] = []
        for row in result:
            if not isinstance(row, Mapping):
                continue
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            local_start, local_end = _timestamp_bounds(row.get("timestamp"), chunk_duration)
            language = (
                self.config.language
                if self.config.language.casefold() != "auto"
                else _detect_language(text)
            )
            item: dict[str, Any] = {
                    "segment_id": f"segment_{chunk_index:04d}_{len(output) + 1:02d}",
                    "start": round(offset + local_start, 6),
                    "end": round(offset + local_end, 6),
                    "text": text,
                    "language": language,
                    "confidence": _result_confidence(
                        row,
                        default=self.config.confidence_when_unavailable,
                    ),
                }
            if include_token_timestamps:
                item["words"] = _funasr_timestamped_words(
                    text,
                    row.get("timestamp"),
                    offset=offset,
                    chunk_duration=chunk_duration,
                )
                if not item["words"]:
                    raise ValueError("FunASR returned no usable token timestamps")
            output.append(item)
        self._audit.append(
            {
                "operation": "transcribe_chunk",
                "chunk_index": chunk_index,
                "source_offset": round(offset, 6),
                "source_duration": round(chunk_duration, 6),
                "input_sha256": _sha256(chunk_path),
                "input_loader": "python-wave-pcm16-float32",
                "result_sha256": hashlib.sha256(
                    json.dumps(result, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest(),
                "segment_count": len(output),
                "duration_seconds": elapsed,
                "success": True,
            }
        )
        return output


class _EmptyAudioChunkError(ValueError):
    """A normalized WAV is valid but contains no audio samples."""


def _read_pcm16_mono_wav(path: Path, *, expected_sample_rate: int) -> Any:
    """Load FFmpeg-normalized PCM without FunASR performing a PATH lookup.

    The production adapter already owns and audits an explicit FFmpeg executable.
    Passing the normalized samples prevents torchaudio/TorchCodec availability or
    a second implicit ``ffmpeg`` lookup from changing ASR behavior.
    """

    import numpy as np

    try:
        with wave.open(str(path), "rb") as stream:
            channels = stream.getnchannels()
            sample_width = stream.getsampwidth()
            sample_rate = stream.getframerate()
            frame_count = stream.getnframes()
            payload = stream.readframes(frame_count)
    except (EOFError, wave.Error) as exc:
        raise ValueError(f"FunASR chunk is not a valid WAV: {path}") from exc
    if channels != 1 or sample_width != 2 or sample_rate != expected_sample_rate:
        raise ValueError(
            "FunASR chunk must be mono PCM16 at "
            f"{expected_sample_rate} Hz; got channels={channels}, width={sample_width}, rate={sample_rate}"
        )
    if frame_count <= 0 or not payload:
        raise _EmptyAudioChunkError(
            f"FunASR chunk contains no audio frames: {path}"
        )
    samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size != frame_count:
        raise ValueError(f"FunASR chunk frame count mismatch: {path}")
    return samples


@dataclass(frozen=True)
class RemoteTranscriptionConfig:
    base_url: str
    api_key: str
    model: str
    work_dir: Path
    ffmpeg_path: Path
    ffprobe_path: Path
    language: str = ""
    chunk_seconds: float = 600.0
    timeout_seconds: float = 300.0

    def validate(self) -> None:
        if not self.base_url.strip() or not self.api_key.strip() or not self.model.strip():
            raise ValueError("remote ASR base_url, api_key, and model are required")
        if self.chunk_seconds <= 0 or self.timeout_seconds <= 0:
            raise ValueError("remote ASR durations must be positive")
        for tool in (self.ffmpeg_path, self.ffprobe_path):
            if not tool.expanduser().resolve().is_file():
                raise FileNotFoundError(tool)


class OpenAICompatibleASRBackend(ASRBackend):
    """Chunked OpenAI-compatible transcription backend with segment timestamps."""

    def __init__(
        self,
        config: RemoteTranscriptionConfig,
        *,
        session: requests.Session | Any | None = None,
    ) -> None:
        config.validate()
        self.config = config
        self.name = f"openai-compatible-asr:{config.model}"
        self.work_dir = config.work_dir.expanduser().resolve()
        self.ffmpeg = config.ffmpeg_path.expanduser().resolve()
        self.ffprobe = config.ffprobe_path.expanduser().resolve()
        self.session = (
            session
            if session is not None
            else requests_session_for_base_url(config.base_url)
        )
        self._audit: list[dict[str, Any]] = []
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @property
    def provenance(self) -> Mapping[str, Any]:
        return {
            "backend_class": f"{type(self).__module__}.{type(self).__qualname__}",
            "backend": self.name,
            "model": self.config.model,
            "endpoint_type": "v1/audio/transcriptions",
            "base_url": self.config.base_url,
            "configured_language": self.config.language or "auto",
            "timestamp_source": "provider verbose_json segments with chunk offsets",
            "confidence_policy": (
                "provider confidence/logprob when available; otherwise explicit 0.5 sentinel"
            ),
            "chunk_seconds": self.config.chunk_seconds,
            "request_count": len(self._audit),
            "calls": list(self._audit),
            "network_used": True,
        }

    def transcribe(self, source_video: Path) -> Sequence[Mapping[str, Any]]:
        source = source_video.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        duration = _probe_duration(self.ffprobe, source)
        chunks_dir = self.work_dir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)
        segments: list[dict[str, Any]] = []
        for index, offset in enumerate(_chunk_offsets(duration, self.config.chunk_seconds), 1):
            chunk_duration = min(self.config.chunk_seconds, duration - offset)
            chunk_path = chunks_dir / f"chunk_{index:04d}.mp3"
            _run_command(
                [
                    str(self.ffmpeg), "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", _number(offset), "-t", _number(chunk_duration), "-i", str(source),
                    "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "64k",
                    str(chunk_path),
                ]
            )
            segments.extend(self._request_chunk(chunk_path, index, offset))
        if not segments:
            raise ValueError("remote ASR returned no non-empty timestamped segments")
        return _ordered_non_overlapping(segments)

    def _request_chunk(
        self,
        chunk_path: Path,
        chunk_index: int,
        offset: float,
    ) -> list[dict[str, Any]]:
        data: list[tuple[str, str]] = [
            ("model", self.config.model),
            ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "segment"),
        ]
        if self.config.language:
            data.append(("language", self.config.language))
        started = time.perf_counter()
        with chunk_path.open("rb") as stream:
            response = self.session.post(
                _transcription_endpoint(self.config.base_url),
                headers={"Authorization": f"Bearer {self.config.api_key}"},
                data=data,
                files={"file": (chunk_path.name, stream, "audio/mpeg")},
                timeout=self.config.timeout_seconds,
            )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, Mapping):
            raise ValueError("remote ASR response must be an object")
        rows = payload.get("segments")
        if not isinstance(rows, list):
            raise ValueError("remote ASR response requires timestamped segments")
        language = str(payload.get("language") or self.config.language or "unknown")
        output: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            text = str(row.get("text") or "").strip()
            if not text:
                continue
            start = float(row.get("start"))
            end = float(row.get("end"))
            output.append(
                {
                    "segment_id": f"segment_{chunk_index:04d}_{len(output) + 1:03d}",
                    "start": round(offset + start, 6),
                    "end": round(offset + end, 6),
                    "text": text,
                    "language": language,
                    "confidence": _result_confidence(row, default=0.5),
                }
            )
        self._audit.append(
            {
                "operation": "transcribe_chunk",
                "chunk_index": chunk_index,
                "source_offset": round(offset, 6),
                "input_sha256": _sha256(chunk_path),
                "response_sha256": hashlib.sha256(response.content).hexdigest(),
                "request_id": response.headers.get("x-request-id"),
                "segment_count": len(output),
                "duration_seconds": round(time.perf_counter() - started, 6),
                "success": True,
            }
        )
        return output


def find_cached_funasr_models() -> list[Path]:
    roots = [
        Path.home() / ".cache" / "modelscope" / "hub" / "models",
        Path(os.environ.get("MODELSCOPE_CACHE", "")) if os.environ.get("MODELSCOPE_CACHE") else None,
    ]
    output: list[Path] = []
    for root in roots:
        if root is None or not root.is_dir():
            continue
        for config in root.rglob("configuration.json"):
            model = config.parent
            if (model / "model.pt").is_file() and (model / "config.yaml").is_file():
                try:
                    payload = json.loads(config.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                task = str(payload.get("task") or "").casefold()
                if "speech" in task or "recognition" in task:
                    output.append(model.resolve())
    return sorted(set(output), key=lambda path: str(path).casefold())


def _probe_duration(ffprobe: Path, source: Path) -> float:
    result = subprocess.run(
        [
            str(ffprobe), "-v", "error", "-show_entries", "format=duration",
            "-of", "default=nw=1:nk=1", str(source),
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        raise ValueError(f"ffprobe failed with code {result.returncode}: {result.stderr.strip()}")
    duration = float(result.stdout.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("source media duration must be positive")
    return duration


def _run_command(command: list[str]) -> None:
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        raise ValueError(
            f"command failed with code {result.returncode}: "
            f"{_bounded_command_stderr(result.stderr)}"
        )


def _bounded_command_stderr(stderr: str, *, max_chars: int = 2000) -> str:
    """Keep decoder diagnostics useful without flooding task logs and the UI."""
    message = str(stderr or "").strip()
    if len(message) <= max_chars:
        return message
    digest = hashlib.sha256(message.encode("utf-8", errors="replace")).hexdigest()
    tail_chars = min(400, max_chars // 4)
    head_chars = max_chars - tail_chars
    omitted = len(message) - head_chars - tail_chars
    return (
        f"{message[:head_chars].rstrip()}\n"
        f"...[truncated {omitted} characters; stderr_sha256={digest}]...\n"
        f"{message[-tail_chars:].lstrip()}"
    )


def _chunk_offsets(duration: float, chunk_seconds: float) -> list[float]:
    return [float(index * chunk_seconds) for index in range(math.ceil(duration / chunk_seconds))]


def _timestamp_bounds(value: Any, chunk_duration: float) -> tuple[float, float]:
    rows = [
        row
        for row in value
        if isinstance(row, (list, tuple)) and len(row) >= 2
    ] if isinstance(value, list) else []
    if not rows:
        return 0.0, chunk_duration
    start = max(0.0, float(rows[0][0]) / 1000.0)
    end = min(chunk_duration, float(rows[-1][1]) / 1000.0)
    if end <= start:
        return 0.0, chunk_duration
    return start, end


def _funasr_timestamped_words(
    text: str,
    timestamps: Any,
    *,
    offset: float,
    chunk_duration: float,
) -> list[dict[str, Any]]:
    tokens = text.split()
    rows = (
        [value for value in timestamps if isinstance(value, (list, tuple)) and len(value) >= 2]
        if isinstance(timestamps, list)
        else []
    )
    if not tokens or len(tokens) != len(rows):
        raise ValueError(
            "FunASR token/timestamp cardinality mismatch: "
            f"tokens={len(tokens)}, timestamps={len(rows)}"
        )
    output: list[dict[str, Any]] = []
    for token, row in zip(tokens, rows):
        start = max(0.0, min(chunk_duration, float(row[0]) / 1000.0))
        end = max(0.0, min(chunk_duration, float(row[1]) / 1000.0))
        if end <= start:
            continue
        output.append(
            {
                "word": token,
                "start": round(offset + start, 6),
                "end": round(offset + end, 6),
                "probability": None,
            }
        )
    return output


def _result_confidence(row: Mapping[str, Any], *, default: float) -> float:
    values: list[float] = []
    for key in ("confidence", "score"):
        value = row.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            values.append(float(value))
    avg = row.get("avg_logprob")
    if isinstance(avg, (int, float)) and not isinstance(avg, bool):
        values.append(math.exp(min(0.0, float(avg))))
    if not values:
        return round(default, 6)
    return round(min(1.0, max(0.0, sum(values) / len(values))), 6)


def _ordered_non_overlapping(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ordered = sorted(rows, key=lambda row: (float(row["start"]), float(row["end"])))
    previous_end = 0.0
    output: list[dict[str, Any]] = []
    for index, row in enumerate(ordered, 1):
        item = dict(row)
        start = max(previous_end, float(item["start"]))
        end = float(item["end"])
        if end <= start:
            continue
        item["segment_id"] = f"segment_{index:04d}"
        item["start"] = round(start, 6)
        item["end"] = round(end, 6)
        output.append(item)
        previous_end = end
    if not output:
        raise ValueError("ASR timestamps did not produce a valid ordered transcript")
    return output


def _detect_language(text: str) -> str:
    chinese = sum("\u4e00" <= char <= "\u9fff" for char in text)
    latin = sum(char.isascii() and char.isalpha() for char in text)
    if chinese > latin * 0.15:
        return "zh"
    if latin:
        return "en"
    return "unknown"


def _transcription_endpoint(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if url.endswith("/audio/transcriptions"):
        return url
    return f"{url}/audio/transcriptions" if url.endswith("/v1") else f"{url}/v1/audio/transcriptions"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value: float) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".")
