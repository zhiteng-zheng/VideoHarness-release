from __future__ import annotations

import array
import json
import math
import os
import re
import subprocess
import sys
import wave
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from auto_video.shot_intelligence.render_tools import (
    audio_streams,
    media_duration,
    probe_media,
    sha256_file,
    video_streams,
)

from .assignment_schema import MultiSourceTimeline
from .common import fingerprint, load_json, write_json_atomic


FOLEY_PLAN_SCHEMA_VERSION = "1.0.0"
FOLEY_GENERATION_SCHEMA_VERSION = "1.0.0"
FOLEY_MIX_SCHEMA_VERSION = "1.0.0"
FOLEY_POLICY_VERSION = "sol-final-shot-visible-action-foley-v2-english-prompts"
FOLEY_GENERATION_POLICY_VERSION = "isolated-stable-audio-3-small-sfx-v3-density-retry"
FOLEY_MIX_POLICY_VERSION = "narration-priority-rms-normalized-foley-mix-v2"
FOLEY_MODEL_REPOSITORY = "stabilityai/stable-audio-3-small-sfx"
MINIMAX_FOLEY_SUPPORT = {
    "status": "unsupported",
    "reason": (
        "MiniMax official model/API documentation exposes speech and music APIs, "
        "but no official sound-effects generation endpoint was identified."
    ),
}


_NO_SPEECH_PATTERN = re.compile(r"\bno\s+(?:speech|dialogue|voice|vocals)\b", re.I)
_NO_MUSIC_PATTERN = re.compile(r"\bno\s+music\b", re.I)


@dataclass(frozen=True)
class FoleyGenerationConfig:
    provider: str = "stable_audio_3"
    model: str = "small-sfx"
    python: str | None = None
    device: str = "cuda"
    continuous_gain_db: float = -24.0
    transient_gain_db: float = -20.0
    master_gain_db: float = -2.0
    continuous_target_rms_dbfs: float = -28.0
    transient_target_rms_dbfs: float = -24.0
    minimum_event_gain_db: float = -30.0
    maximum_event_gain_db: float = -6.0

    @classmethod
    def from_environment(cls) -> "FoleyGenerationConfig":
        return cls(
            provider=os.environ.get("FOLEY_PROVIDER", "stable_audio_3").strip(),
            model=os.environ.get("FOLEY_MODEL", "small-sfx").strip(),
            python=(os.environ.get("FOLEY_PYTHON") or "").strip() or None,
            device=os.environ.get("FOLEY_DEVICE", "cuda").strip(),
        )

    def identity(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "python": str(Path(self.python).expanduser().resolve()) if self.python else None,
            "device": self.device,
            "continuous_gain_db": self.continuous_gain_db,
            "transient_gain_db": self.transient_gain_db,
            "master_gain_db": self.master_gain_db,
            "continuous_target_rms_dbfs": self.continuous_target_rms_dbfs,
            "transient_target_rms_dbfs": self.transient_target_rms_dbfs,
            "minimum_event_gain_db": self.minimum_event_gain_db,
            "maximum_event_gain_db": self.maximum_event_gain_db,
            "generation_policy_version": FOLEY_GENERATION_POLICY_VERSION,
            "mix_policy_version": FOLEY_MIX_POLICY_VERSION,
        }


@runtime_checkable
class FoleyProvider(Protocol):
    name: str
    model: str

    def identity(self) -> Mapping[str, Any]: ...

    def availability(self) -> tuple[bool, str | None]: ...

    def generate(
        self,
        *,
        prompt: str,
        duration_seconds: float,
        output_path: Path,
        seed: int,
    ) -> Mapping[str, Any]: ...


class StableAudio3FoleyProvider:
    name = "stable_audio_3"

    def __init__(self, config: FoleyGenerationConfig) -> None:
        self.config = config
        self.model = config.model
        self.worker = Path(__file__).with_name("stable_audio_3_worker.py").resolve()
        self._availability_cache: tuple[bool, str | None] | None = None

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "model_repository": FOLEY_MODEL_REPOSITORY,
            "device": self.config.device,
            "worker_sha256": sha256_file(self.worker),
            "python": (
                str(Path(self.config.python).expanduser().resolve())
                if self.config.python
                else None
            ),
            "policy_version": FOLEY_GENERATION_POLICY_VERSION,
        }

    def availability(self) -> tuple[bool, str | None]:
        if self._availability_cache is not None:
            return self._availability_cache
        if self.model not in {"small-sfx", FOLEY_MODEL_REPOSITORY}:
            return False, "FOLEY_MODEL must select Stable Audio 3 Small-SFX"
        if not self.config.python:
            return False, "FOLEY_PYTHON is not configured for the isolated Foley environment"
        python = Path(self.config.python).expanduser().resolve()
        if not python.is_file():
            return False, f"FOLEY_PYTHON does not exist: {python}"
        if python == Path(sys.executable).resolve():
            return False, "FOLEY_PYTHON must use an environment separate from storyline"
        result = subprocess.run(
            [
                str(python), str(self.worker), "--check", "--model", self.model,
                "--device", self.config.device,
            ],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()[-800:]
            self._availability_cache = (
                False,
                "isolated Foley environment is not ready: " + detail,
            )
        else:
            self._availability_cache = (True, None)
        return self._availability_cache

    def generate(
        self,
        *,
        prompt: str,
        duration_seconds: float,
        output_path: Path,
        seed: int,
    ) -> Mapping[str, Any]:
        available, reason = self.availability()
        if not available:
            raise RuntimeError(reason or "Stable Audio 3 Foley provider is unavailable")
        python = Path(str(self.config.python)).expanduser().resolve()
        command = [
            str(python),
            str(self.worker),
            "--model",
            self.model,
            "--device",
            self.config.device,
            "--prompt",
            prompt,
            "--duration",
            f"{duration_seconds:.6f}",
            "--seed",
            str(seed),
            "--output",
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
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()[-1200:]
            raise RuntimeError(
                f"Stable Audio 3 worker failed with code {result.returncode}: {detail}"
            )
        metrics: dict[str, Any] = {"command_exit_code": result.returncode}
        for line in reversed(result.stdout.splitlines()):
            if not line.startswith("FOLEY_WORKER_RESULT="):
                continue
            try:
                decoded = json.loads(line.split("=", 1)[1])
            except (TypeError, ValueError):
                break
            if isinstance(decoded, Mapping):
                metrics.update({str(key): value for key, value in decoded.items()})
            break
        return metrics


class UnsupportedMinimaxFoleyProvider:
    name = "minimax"
    model = "unsupported"

    def identity(self) -> Mapping[str, Any]:
        return {"name": self.name, "model": self.model, **MINIMAX_FOLEY_SUPPORT}

    def availability(self) -> tuple[bool, str | None]:
        return False, str(MINIMAX_FOLEY_SUPPORT["reason"])

    def generate(self, **_: Any) -> Mapping[str, Any]:
        raise RuntimeError(str(MINIMAX_FOLEY_SUPPORT["reason"]))


class UnavailableConfiguredFoleyProvider:
    def __init__(self, name: str, model: str, reason: str) -> None:
        self.name = name or "unconfigured"
        self.model = model or "unconfigured"
        self.reason = reason

    def identity(self) -> Mapping[str, Any]:
        return {
            "name": self.name,
            "model": self.model,
            "status": "unsupported",
            "reason": self.reason,
        }

    def availability(self) -> tuple[bool, str | None]:
        return False, self.reason

    def generate(self, **_: Any) -> Mapping[str, Any]:
        raise RuntimeError(self.reason)


def configured_foley_provider(
    config: FoleyGenerationConfig,
) -> FoleyProvider:
    if config.provider == "stable_audio_3":
        return StableAudio3FoleyProvider(config)
    if config.provider == "minimax":
        return UnsupportedMinimaxFoleyProvider()
    return UnavailableConfiguredFoleyProvider(
        config.provider,
        config.model,
        f"unsupported FOLEY_PROVIDER: {config.provider}",
    )


def foley_plan_response_schema(clip_ids: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["events", "rationale"],
        "properties": {
            "events": {
                "type": "array",
                "maxItems": max(1, len(clip_ids) * 2),
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": [
                        "clip_id", "type", "start", "end", "prompt",
                        "support_mode", "confidence",
                    ],
                    "properties": {
                        "clip_id": {"type": "string", "enum": list(clip_ids)},
                        "type": {"enum": ["continuous", "transient"]},
                        "start": {"type": "number", "minimum": 0},
                        "end": {"type": "number", "exclusiveMinimum": 0},
                        "prompt": {"type": "string", "minLength": 12, "maxLength": 360},
                        "support_mode": {"enum": ["visible_action", "editorial_accent"]},
                        "confidence": {"type": "number", "minimum": 0.7, "maximum": 1},
                    },
                },
            },
            "rationale": {"type": "string", "minLength": 1, "maxLength": 800},
        },
    }


def final_shot_rows(
    timeline: MultiSourceTimeline,
    corpus: Any,
    beats: Any,
) -> list[dict[str, Any]]:
    beat_by_id = {beat.beat_id: beat for beat in beats.beats}
    rows: list[dict[str, Any]] = []
    for clip in timeline.clips:
        shot = corpus.require_shot(clip.qualified_shot_id)
        beat = beat_by_id[clip.beat_id]
        rows.append(
            {
                "clip_id": clip.clip_id,
                "shot_id": clip.shot_id,
                "qualified_shot_id": clip.qualified_shot_id,
                "source_id": clip.source_id,
                "beat_id": clip.beat_id,
                "narration_unit_id": str(
                    getattr(beat, "narration_unit_id", None) or beat.beat_id
                ),
                "narration_text": str(beat.text),
                "timeline_start": round(clip.timeline_in, 6),
                "timeline_end": round(clip.timeline_out, 6),
                "visual_description": str(shot.visual_description),
                "actions": [str(value) for value in shot.actions],
                "scene_type": str(shot.scene_type),
                "entities": _plain_data(shot.entities),
                "camera": _plain_data(shot.camera),
                "visual_confidence": float(shot.confidence),
            }
        )
    return rows


def normalize_foley_events(
    response: Mapping[str, Any],
    shot_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    raw_events = response.get("events")
    if not isinstance(raw_events, list):
        raise ValueError("Foley response events must be an array")
    shot_by_clip = {str(row["clip_id"]): row for row in shot_rows}
    observed: set[tuple[str, str]] = set()
    normalized: list[dict[str, Any]] = []
    for raw in raw_events:
        if not isinstance(raw, Mapping):
            raise ValueError("Foley event must be an object")
        clip_id = str(raw.get("clip_id") or "")
        shot = shot_by_clip.get(clip_id)
        if shot is None:
            raise ValueError(f"Foley event references unknown clip: {clip_id}")
        event_type = str(raw.get("type") or "")
        if event_type not in {"continuous", "transient"}:
            raise ValueError("Foley event type must be continuous or transient")
        key = (clip_id, event_type)
        if key in observed:
            raise ValueError(f"Foley clip has more than one {event_type} event: {clip_id}")
        observed.add(key)
        start = _finite_number(raw.get("start"), "Foley event start")
        end = _finite_number(raw.get("end"), "Foley event end")
        lower = float(shot["timeline_start"])
        upper = float(shot["timeline_end"])
        if start < lower - 1e-6 or end > upper + 1e-6 or end <= start:
            raise ValueError(f"Foley event escapes final clip range: {clip_id}")
        duration = end - start
        if event_type == "continuous" and duration < 0.5:
            raise ValueError("continuous Foley event must last at least 0.5 seconds")
        if event_type == "transient" and not 0.1 <= duration <= 2.0:
            raise ValueError("transient Foley event duration must be in [0.1, 2.0]")
        support_mode = str(raw.get("support_mode") or "")
        if support_mode not in {"visible_action", "editorial_accent"}:
            raise ValueError("unsupported Foley support_mode")
        if event_type == "continuous" and support_mode != "visible_action":
            raise ValueError("continuous Foley requires visible_action support")
        prompt = str(raw.get("prompt") or "").strip()
        if not prompt.isascii():
            raise ValueError(
                "Foley generation prompt must be English-compatible ASCII"
            )
        if not _NO_SPEECH_PATTERN.search(prompt) or not _NO_MUSIC_PATTERN.search(prompt):
            raise ValueError("Foley prompt must explicitly say no speech/voice and no music")
        confidence = _finite_number(raw.get("confidence"), "Foley confidence")
        if not 0.7 <= confidence <= 1.0:
            raise ValueError("Foley confidence must be in [0.7, 1.0]")
        normalized.append(
            {
                "event_id": "",
                "clip_id": clip_id,
                "shot_id": str(shot["shot_id"]),
                "qualified_shot_id": str(shot["qualified_shot_id"]),
                "source_id": str(shot["source_id"]),
                "beat_id": str(shot["beat_id"]),
                "narration_unit_id": str(shot["narration_unit_id"]),
                "type": event_type,
                "start": round(start, 6),
                "end": round(end, 6),
                "prompt": prompt,
                "support_mode": support_mode,
                "confidence": round(confidence, 6),
            }
        )
    normalized.sort(key=lambda row: (row["start"], row["clip_id"], row["type"]))
    for index, event in enumerate(normalized, 1):
        event["event_id"] = f"foley_{index:04d}"
    return normalized


def load_or_prepare_foley(
    output_root: Path | str,
    *,
    timeline: MultiSourceTimeline,
    corpus: Any,
    beats: Any,
    planning_provider: Any,
    instruction: str,
    language: str,
    style: str,
    ffmpeg_path: Path | str,
    ffprobe_path: Path | str,
    config: FoleyGenerationConfig | None = None,
    provider: FoleyProvider | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    """Plan, generate, and lay out optional Foley without mutating the edit."""

    output = Path(output_root).expanduser().resolve()
    ffmpeg = Path(ffmpeg_path).expanduser().resolve()
    ffprobe = Path(ffprobe_path).expanduser().resolve()
    active_config = config or FoleyGenerationConfig.from_environment()
    active_provider = provider or configured_foley_provider(active_config)
    rows = final_shot_rows(timeline, corpus, beats)
    planner_identity = dict(planning_provider.identity())
    plan_input_fingerprint = fingerprint(
        {
            "policy_version": FOLEY_POLICY_VERSION,
            "timeline_fingerprint": timeline.fingerprint,
            "corpus_fingerprint": timeline.corpus_fingerprint,
            "final_shots": rows,
            "planner": planner_identity,
            "instruction": instruction,
            "language": language,
            "style": style,
        }
    )
    plan_path = output / "foley_plan.json"
    plan = _load_valid_foley_plan(
        plan_path, expected_input_fingerprint=plan_input_fingerprint
    ) if resume and plan_path.is_file() else None
    if plan is None:
        try:
            selected = planning_provider.plan_foley_events(
                instruction=instruction,
                language=language,
                style=style,
                shots=rows,
            )
            events = normalize_foley_events(selected, rows)
            plan = {
                "schema_version": FOLEY_PLAN_SCHEMA_VERSION,
                "policy_version": FOLEY_POLICY_VERSION,
                "status": "planned" if events else "no_events",
                "input_fingerprint": plan_input_fingerprint,
                "timeline_fingerprint": timeline.fingerprint,
                "planner": planner_identity,
                "events": events,
                "rationale": str(selected.get("rationale") or "").strip(),
                "failure": None,
            }
        except Exception as exc:  # optional adapter must fail closed
            plan = {
                "schema_version": FOLEY_PLAN_SCHEMA_VERSION,
                "policy_version": FOLEY_POLICY_VERSION,
                "status": "planning_failed",
                "input_fingerprint": plan_input_fingerprint,
                "timeline_fingerprint": timeline.fingerprint,
                "planner": planner_identity,
                "events": [],
                "rationale": "Foley planning failed; the final edit remains unchanged.",
                "failure": _failure(exc),
            }
        plan["fingerprint"] = fingerprint(plan)
        write_json_atomic(plan_path, plan)

    generation = _load_or_generate_foley_events(
        output,
        plan=plan,
        provider=active_provider,
        ffprobe=ffprobe,
        resume=resume,
    )
    mix = _load_or_build_foley_track(
        output,
        timeline=timeline,
        plan=plan,
        generation=generation,
        config=active_config,
        ffmpeg=ffmpeg,
        ffprobe=ffprobe,
        resume=resume,
    )
    return {"plan": plan, "generation": generation, "mix": mix}


def _load_valid_foley_plan(
    path: Path,
    *,
    expected_input_fingerprint: str,
) -> dict[str, Any] | None:
    try:
        value = load_json(path)
        if not isinstance(value, Mapping):
            return None
        result = dict(value)
        if result.get("schema_version") != FOLEY_PLAN_SCHEMA_VERSION:
            return None
        if result.get("policy_version") != FOLEY_POLICY_VERSION:
            return None
        if result.get("input_fingerprint") != expected_input_fingerprint:
            return None
        # A transient planner outage is a safe result for the current render,
        # but it is not a reusable plan.  A later resume must get a fresh
        # chance to ask the planner instead of permanently caching zero Foley.
        if result.get("status") == "planning_failed":
            return None
        declared = result.get("fingerprint")
        if declared != fingerprint({k: v for k, v in result.items() if k != "fingerprint"}):
            return None
        if not isinstance(result.get("events"), list):
            return None
        return result
    except (OSError, TypeError, ValueError):
        return None


def _load_or_generate_foley_events(
    output: Path,
    *,
    plan: Mapping[str, Any],
    provider: FoleyProvider,
    ffprobe: Path,
    resume: bool,
) -> dict[str, Any]:
    root = output / "foley"
    root.mkdir(parents=True, exist_ok=True)
    path = output / "foley_generation_manifest.json"
    input_fingerprint = fingerprint(
        {
            "policy_version": FOLEY_GENERATION_POLICY_VERSION,
            "plan_fingerprint": plan["fingerprint"],
            "provider": dict(provider.identity()),
        }
    )
    if resume and path.is_file():
        cached = _load_valid_generation_manifest(
            path,
            expected_input_fingerprint=input_fingerprint,
            ffprobe=ffprobe,
        )
        if cached is not None:
            return cached

    available, unavailable_reason = provider.availability()
    rows: list[dict[str, Any]] = []
    for index, event_value in enumerate(plan.get("events") or (), 1):
        event = dict(event_value)
        event_key = fingerprint(
            {"event": event, "provider": dict(provider.identity())}
        )[:16]
        destination = root / f"{event['event_id']}_{event['type']}_{event_key}.wav"
        row: dict[str, Any] = {
            "event_id": event["event_id"],
            "type": event["type"],
            "status": "skipped",
            "attempts": 0,
            "local_path": str(destination),
            "sha256": None,
            "sample_rate": None,
            "duration_seconds": None,
            "peak_dbfs": None,
            "rms_dbfs": None,
            "provider_result": None,
            "attempt_history": [],
            "content_exclusion_check": {
                "prompt_declares_no_speech": bool(_NO_SPEECH_PATTERN.search(event["prompt"])),
                "prompt_declares_no_music": bool(_NO_MUSIC_PATTERN.search(event["prompt"])),
                "automatic_voice_music_classifier": "unavailable",
            },
            "failure": None,
        }
        if not available:
            row["failure"] = {
                "type": "provider_unavailable",
                "message": unavailable_reason or "Foley provider unavailable",
            }
            rows.append(row)
            continue
        duration = float(event["end"]) - float(event["start"])
        for attempt in (1, 2):
            row["attempts"] = attempt
            attempt_seed = int(event_key[:8], 16) + index + (attempt - 1) * 1_000_003
            partial = destination.with_name(f".{destination.stem}.attempt-{attempt}.wav")
            partial.unlink(missing_ok=True)
            try:
                provider_result = provider.generate(
                    prompt=str(event["prompt"]),
                    duration_seconds=duration,
                    output_path=partial,
                    seed=attempt_seed,
                )
                metrics = validate_foley_wav(
                    partial,
                    ffprobe=ffprobe,
                    expected_duration=duration,
                    maximum_rms_dbfs=-4.0,
                )
                row["attempt_history"].append(
                    {
                        "attempt": attempt,
                        "seed": attempt_seed,
                        "status": "accepted",
                        "metrics": metrics,
                    }
                )
                os.replace(partial, destination)
                row.update(
                    {
                        "status": "generated",
                        "sha256": sha256_file(destination),
                        **metrics,
                        "provider_result": dict(provider_result),
                        "failure": None,
                    }
                )
                break
            except Exception as exc:
                partial.unlink(missing_ok=True)
                row["failure"] = _failure(exc)
                row["attempt_history"].append(
                    {
                        "attempt": attempt,
                        "seed": attempt_seed,
                        "status": "rejected",
                        "failure": row["failure"],
                    }
                )
        rows.append(row)
    generated_count = sum(row["status"] == "generated" for row in rows)
    if not plan.get("events"):
        status = "no_events"
    elif generated_count:
        status = "generated" if generated_count == len(rows) else "partial"
    elif not available:
        status = "provider_unavailable"
    else:
        status = "generation_failed"
    manifest = {
        "schema_version": FOLEY_GENERATION_SCHEMA_VERSION,
        "policy_version": FOLEY_GENERATION_POLICY_VERSION,
        "status": status,
        "input_fingerprint": input_fingerprint,
        "plan_fingerprint": plan["fingerprint"],
        "provider": dict(provider.identity()),
        "events": rows,
        "generated_count": generated_count,
        "skipped_count": len(rows) - generated_count,
    }
    manifest["fingerprint"] = fingerprint(manifest)
    write_json_atomic(path, manifest)
    return manifest


def _load_valid_generation_manifest(
    path: Path,
    *,
    expected_input_fingerprint: str,
    ffprobe: Path,
) -> dict[str, Any] | None:
    try:
        value = load_json(path)
        if not isinstance(value, Mapping):
            return None
        result = dict(value)
        if (
            result.get("schema_version") != FOLEY_GENERATION_SCHEMA_VERSION
            or result.get("input_fingerprint") != expected_input_fingerprint
        ):
            return None
        if result.get("fingerprint") != fingerprint(
            {k: v for k, v in result.items() if k != "fingerprint"}
        ):
            return None
        events = result.get("events")
        if not isinstance(events, list):
            return None
        for row in events:
            if not isinstance(row, Mapping) or row.get("status") != "generated":
                continue
            asset = Path(str(row.get("local_path") or "")).expanduser().resolve()
            if not asset.is_file() or row.get("sha256") != sha256_file(asset):
                return None
            validate_foley_wav(
                asset,
                ffprobe=ffprobe,
                expected_duration=float(row["duration_seconds"]),
            )
        return result
    except (OSError, TypeError, ValueError):
        return None


def validate_foley_wav(
    path: Path | str,
    *,
    ffprobe: Path,
    expected_duration: float,
    minimum_rms_dbfs: float = -55.0,
    maximum_rms_dbfs: float | None = None,
) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file() or source.stat().st_size <= 44:
        raise ValueError("Foley provider did not create a decodable WAV")
    probe = probe_media(ffprobe, source)
    streams = audio_streams(probe)
    if len(streams) != 1 or video_streams(probe):
        raise ValueError("Foley output must contain exactly one audio stream")
    sample_rate = int(streams[0].get("sample_rate") or 0)
    if sample_rate != 44100:
        raise ValueError(f"Foley output sample rate must be 44100 Hz, got {sample_rate}")
    duration = media_duration(probe)
    if abs(duration - expected_duration) > 0.06:
        raise ValueError(
            f"Foley output duration mismatch ({duration:.3f}s vs {expected_duration:.3f}s)"
        )
    with wave.open(str(source), "rb") as stream:
        if stream.getframerate() != 44100 or stream.getsampwidth() != 2:
            raise ValueError("Foley WAV must be 44.1 kHz PCM16")
        samples = array.array("h", stream.readframes(stream.getnframes()))
    if not samples:
        raise ValueError("Foley WAV contains no samples")
    peak = max(abs(value) for value in samples) / 32768.0
    rms = math.sqrt(sum(float(value) ** 2 for value in samples) / len(samples)) / 32768.0
    if rms <= 10 ** (minimum_rms_dbfs / 20.0):
        raise ValueError("Foley WAV is effectively silent")
    rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
    if maximum_rms_dbfs is not None and rms_dbfs >= maximum_rms_dbfs:
        raise ValueError(
            "Foley WAV is implausibly dense after peak normalization "
            f"({rms_dbfs:.3f} dBFS)"
        )
    if peak >= 0.999:
        raise ValueError("Foley WAV reaches digital full scale and may be clipped")
    return {
        "sample_rate": 44100,
        "duration_seconds": round(duration, 6),
        "peak_dbfs": round(20.0 * math.log10(max(peak, 1e-12)), 3),
        "rms_dbfs": round(rms_dbfs, 3),
        "crest_factor_db": round(
            20.0 * math.log10(max(peak, 1e-12)) - rms_dbfs,
            3,
        ),
    }


def _load_or_build_foley_track(
    output: Path,
    *,
    timeline: MultiSourceTimeline,
    plan: Mapping[str, Any],
    generation: Mapping[str, Any],
    config: FoleyGenerationConfig,
    ffmpeg: Path,
    ffprobe: Path,
    resume: bool,
) -> dict[str, Any]:
    path = output / "foley_mix_manifest.json"
    mix_input_fingerprint = fingerprint(
        {
            "policy_version": FOLEY_MIX_POLICY_VERSION,
            "timeline_fingerprint": timeline.fingerprint,
            "timeline_duration": timeline.duration,
            "plan_fingerprint": plan["fingerprint"],
            "generation_fingerprint": generation["fingerprint"],
            "config": config.identity(),
        }
    )
    if resume and path.is_file():
        cached = _load_valid_mix_manifest(
            path,
            expected_input_fingerprint=mix_input_fingerprint,
            ffprobe=ffprobe,
            timeline_duration=timeline.duration,
        )
        if cached is not None:
            return cached

    event_by_id = {
        str(value["event_id"]): dict(value)
        for value in plan.get("events") or ()
    }
    generated = [
        dict(value)
        for value in generation.get("events") or ()
        if isinstance(value, Mapping) and value.get("status") == "generated"
    ]
    placements: list[dict[str, Any]] = []
    for row in generated:
        event = event_by_id[str(row["event_id"])]
        target_rms_dbfs = (
            config.continuous_target_rms_dbfs
            if event["type"] == "continuous"
            else config.transient_target_rms_dbfs
        )
        measured_rms_dbfs = float(row["rms_dbfs"])
        adaptive_gain_db = min(
            config.maximum_event_gain_db,
            max(
                config.minimum_event_gain_db,
                target_rms_dbfs - measured_rms_dbfs,
            ),
        )
        placements.append(
            {
                "event_id": event["event_id"],
                "type": event["type"],
                "start": event["start"],
                "end": event["end"],
                "gain_db": round(adaptive_gain_db, 3),
                "source_rms_dbfs": round(measured_rms_dbfs, 3),
                "target_rms_dbfs": target_rms_dbfs,
                "fade_in_seconds": 0.04 if event["type"] == "continuous" else 0.01,
                "fade_out_seconds": 0.06 if event["type"] == "continuous" else 0.02,
                "local_path": row["local_path"],
                "sha256": row["sha256"],
            }
        )
    manifest: dict[str, Any] = {
        "schema_version": FOLEY_MIX_SCHEMA_VERSION,
        "policy_version": FOLEY_MIX_POLICY_VERSION,
        "status": "no_generated_events" if not placements else "prepared",
        "input_fingerprint": mix_input_fingerprint,
        "timeline_fingerprint": timeline.fingerprint,
        "timeline_duration": timeline.duration,
        "plan_fingerprint": plan["fingerprint"],
        "generation_fingerprint": generation["fingerprint"],
        "master_gain_db": config.master_gain_db,
        "narration_priority": True,
        "placements": placements,
        "foley_track": None,
        "pre_mix_event_peak_dbfs": (
            max(float(value["peak_dbfs"]) for value in generated)
            if generated
            else None
        ),
        "foley_track_peak_dbfs": None,
        "post_final_mix_peak_dbfs": None,
        "final_output_sha256": None,
        "failure": None,
    }
    if placements:
        try:
            track = output / "foley" / f"foley_track_{mix_input_fingerprint[:16]}.wav"
            partial = track.with_name(f".{track.stem}.partial.wav")
            partial.unlink(missing_ok=True)
            _render_foley_track(
                ffmpeg,
                placements=placements,
                timeline_duration=timeline.duration,
                destination=partial,
            )
            metrics = validate_foley_wav(
                partial,
                ffprobe=ffprobe,
                expected_duration=timeline.duration,
                minimum_rms_dbfs=-90.0,
            )
            os.replace(partial, track)
            manifest["foley_track"] = {
                "local_path": str(track),
                "sha256": sha256_file(track),
                "sample_rate": metrics["sample_rate"],
                "duration_seconds": metrics["duration_seconds"],
            }
            manifest["foley_track_peak_dbfs"] = metrics["peak_dbfs"]
        except Exception as exc:
            manifest["status"] = "mix_failed"
            manifest["failure"] = _failure(exc)
            manifest["foley_track"] = None
    manifest["fingerprint"] = fingerprint(manifest)
    write_json_atomic(path, manifest)
    return manifest


def _render_foley_track(
    ffmpeg: Path,
    *,
    placements: Sequence[Mapping[str, Any]],
    timeline_duration: float,
    destination: Path,
) -> None:
    command = [
        str(ffmpeg), "-y", "-hide_banner", "-f", "lavfi", "-t",
        _num(timeline_duration), "-i", "anullsrc=r=44100:cl=stereo",
    ]
    for placement in placements:
        command.extend(["-i", str(placement["local_path"])])
    filters: list[str] = []
    labels = ["[0:a:0]"]
    for index, placement in enumerate(placements, 1):
        duration = float(placement["end"]) - float(placement["start"])
        fade_out_start = max(0.0, duration - float(placement["fade_out_seconds"]))
        delay_ms = round(float(placement["start"]) * 1000.0)
        label = f"event{index}"
        filters.append(
            f"[{index}:a:0]atrim=duration={_num(duration)},asetpts=PTS-STARTPTS,"
            "aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"volume={_num(float(placement['gain_db']))}dB,"
            f"afade=t=in:st=0:d={_num(float(placement['fade_in_seconds']))},"
            f"afade=t=out:st={_num(fade_out_start)}:"
            f"d={_num(float(placement['fade_out_seconds']))},"
            f"adelay={delay_ms}:all=1,apad,"
            f"atrim=duration={_num(timeline_duration)}[{label}]"
        )
        labels.append(f"[{label}]")
    filters.append(
        "".join(labels)
        + f"amix=inputs={len(labels)}:duration=first:dropout_transition=0:normalize=0,"
        "alimiter=limit=0.95[foley]"
    )
    command.extend(
        [
            "-filter_complex", ";".join(filters), "-map", "[foley]",
            "-c:a", "pcm_s16le", "-ar", "44100", "-ac", "2",
            "-t", _num(timeline_duration), str(destination),
        ]
    )
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0 or not destination.is_file():
        raise RuntimeError(
            "FFmpeg Foley-track assembly failed: " + result.stderr.strip()[-1200:]
        )


def _load_valid_mix_manifest(
    path: Path,
    *,
    expected_input_fingerprint: str,
    ffprobe: Path,
    timeline_duration: float,
) -> dict[str, Any] | None:
    try:
        value = load_json(path)
        if not isinstance(value, Mapping):
            return None
        result = dict(value)
        if (
            result.get("schema_version") != FOLEY_MIX_SCHEMA_VERSION
            or result.get("input_fingerprint") != expected_input_fingerprint
            or result.get("fingerprint") != fingerprint(
                {k: v for k, v in result.items() if k != "fingerprint"}
            )
        ):
            return None
        track = result.get("foley_track")
        if track is not None:
            if not isinstance(track, Mapping):
                return None
            source = Path(str(track.get("local_path") or "")).expanduser().resolve()
            if not source.is_file() or track.get("sha256") != sha256_file(source):
                return None
            validate_foley_wav(
                source,
                ffprobe=ffprobe,
                expected_duration=timeline_duration,
                minimum_rms_dbfs=-90.0,
            )
        return result
    except (OSError, TypeError, ValueError):
        return None


def validate_foley_mix_for_render(
    value: Mapping[str, Any],
    *,
    ffprobe: Path,
    timeline: MultiSourceTimeline,
) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        raise ValueError("Foley mix manifest must be an object")
    declared = value.get("fingerprint")
    if declared != fingerprint({k: v for k, v in value.items() if k != "fingerprint"}):
        raise ValueError("Foley mix manifest fingerprint mismatch")
    if value.get("timeline_fingerprint") != timeline.fingerprint:
        raise ValueError("Foley mix manifest final Timeline mismatch")
    if abs(float(value.get("timeline_duration") or 0) - timeline.duration) > 1e-6:
        raise ValueError("Foley mix manifest duration mismatch")
    track = value.get("foley_track")
    if track is None:
        return None
    if not isinstance(track, Mapping):
        raise ValueError("Foley mix track must be an object")
    source = Path(str(track.get("local_path") or "")).expanduser().resolve()
    if not source.is_file() or track.get("sha256") != sha256_file(source):
        raise ValueError("Foley mix track is missing or changed")
    validate_foley_wav(
        source,
        ffprobe=ffprobe,
        expected_duration=timeline.duration,
        minimum_rms_dbfs=-90.0,
    )
    gain = _finite_number(value.get("master_gain_db"), "Foley master gain")
    if not -18.0 <= gain <= 0.0:
        raise ValueError("Foley master gain must be in [-18, 0] dB")
    return {"path": source, "gain_db": gain}


def finalize_foley_mix_manifest(
    path: Path | str,
    *,
    final_media_path: Path | str,
    ffmpeg_path: Path | str,
) -> dict[str, Any]:
    destination = Path(path).expanduser().resolve()
    value = load_json(destination)
    if not isinstance(value, Mapping):
        raise ValueError("Foley mix manifest must be an object")
    result = dict(value)
    if result.get("foley_track") is None:
        return result
    final_media = Path(final_media_path).expanduser().resolve()
    measurement_failure = None
    try:
        peak = measure_audio_peak_dbfs(
            Path(ffmpeg_path).expanduser().resolve(), final_media
        )
    except Exception as exc:
        peak = None
        measurement_failure = _failure(exc)
    result.pop("fingerprint", None)
    result["post_final_mix_peak_dbfs"] = peak
    result["post_final_mix_peak_check"] = (
        "passed"
        if peak is not None and peak < -0.01
        else "failed"
        if peak is not None
        else "unavailable"
    )
    result["post_final_mix_peak_measurement_failure"] = measurement_failure
    result["final_output_sha256"] = sha256_file(final_media)
    result["fingerprint"] = fingerprint(result)
    write_json_atomic(destination, result)
    return result


def record_foley_invariants(
    path: Path | str,
    invariants: Mapping[str, bool],
) -> dict[str, Any]:
    destination = Path(path).expanduser().resolve()
    value = load_json(destination)
    if not isinstance(value, Mapping):
        raise ValueError("Foley mix manifest must be an object")
    result = dict(value)
    result.pop("fingerprint", None)
    result["invariants"] = {str(key): bool(item) for key, item in invariants.items()}
    if not all(result["invariants"].values()):
        raise ValueError("Foley adapter changed an immutable editorial input")
    result["fingerprint"] = fingerprint(result)
    write_json_atomic(destination, result)
    return result


def measure_audio_peak_dbfs(ffmpeg: Path, source: Path) -> float | None:
    result = subprocess.run(
        [
            str(ffmpeg), "-hide_banner", "-nostats", "-i", str(source),
            "-map", "0:a:0", "-af", "volumedetect", "-f", "null", "-",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        raise RuntimeError("FFmpeg peak measurement failed: " + result.stderr[-800:])
    match = re.search(r"max_volume:\s*(-?(?:\d+(?:\.\d+)?|inf))\s*dB", result.stderr)
    if match is None:
        return None
    if match.group(1) == "-inf":
        return None
    return float(match.group(1))


def foley_invariants(
    *,
    before_timeline: MultiSourceTimeline,
    after_timeline: MultiSourceTimeline,
    narration_sha256_before: str,
    narration_sha256_after: str,
    subtitle_fingerprint_before: str,
    subtitle_fingerprint_after: str,
    background_music_fingerprint_before: str | None,
    background_music_fingerprint_after: str | None,
) -> dict[str, bool]:
    before = before_timeline.to_dict()
    after = after_timeline.to_dict()
    return {
        "timeline_unchanged": before == after,
        "shot_count_unchanged": len(before_timeline.clips) == len(after_timeline.clips),
        "shot_order_unchanged": [c.qualified_shot_id for c in before_timeline.clips]
        == [c.qualified_shot_id for c in after_timeline.clips],
        "shot_identity_unchanged": [c.to_dict() for c in before_timeline.clips]
        == [c.to_dict() for c in after_timeline.clips],
        "global_assignment_fingerprint_unchanged": (
            before_timeline.assignment_fingerprint
            == after_timeline.assignment_fingerprint
        ),
        "total_duration_unchanged": before_timeline.duration == after_timeline.duration,
        "narration_unchanged": narration_sha256_before == narration_sha256_after,
        "subtitles_unchanged": subtitle_fingerprint_before == subtitle_fingerprint_after,
        "background_music_unchanged": (
            background_music_fingerprint_before == background_music_fingerprint_after
        ),
    }


def _plain_data(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Mapping):
        return dict(value)
    return value


def _finite_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _failure(exc: Exception) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)[-1200:]}


def _num(value: float) -> str:
    return f"{float(value):.6f}".rstrip("0").rstrip(".")
