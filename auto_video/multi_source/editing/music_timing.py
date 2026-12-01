from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
import math
import subprocess

import numpy as np

from auto_video.multi_source.editing.assignment_schema import (
    MultiSourceTimeline,
    MultiSourceTimelineClip,
)
from auto_video.multi_source.editing.common import fingerprint, load_json
from auto_video.shot_intelligence.render_tools import (
    resolve_executable,
    sha256_file,
    write_json_atomic,
)


MUSIC_TIMING_SCHEMA_VERSION = "1.0.0"
MUSIC_TIMING_ANALYZER_VERSION = "deterministic-music-timing-v1"
MUSIC_CUT_ALIGNMENT_SCHEMA_VERSION = "1.0.0"
MUSIC_CUT_ALIGNMENT_POLICY_VERSION = "semantic-first-music-cut-alignment-v2-locked-spoken-boundaries"


@dataclass(frozen=True)
class MusicTimingAnalyzerConfig:
    sample_rate: int = 22050
    frame_length: int = 2048
    hop_length: int = 512
    bass_max_hz: float = 180.0
    tempo_min_bpm: float = 60.0
    tempo_max_bpm: float = 180.0
    beat_confidence_threshold: float = 0.34
    onset_peak_prominence: float = 0.16
    onset_peak_min_interval_seconds: float = 0.09
    section_context_seconds: float = 1.5
    section_peak_prominence: float = 0.22
    section_min_interval_seconds: float = 2.0
    structure_activity_reference: float = 0.02
    node_merge_seconds: float = 0.075

    def __post_init__(self) -> None:
        if self.sample_rate <= 0 or self.frame_length <= 0 or self.hop_length <= 0:
            raise ValueError("music timing sample/frame/hop settings must be positive")
        if not 0.0 < self.tempo_min_bpm < self.tempo_max_bpm:
            raise ValueError("music timing tempo range is invalid")
        if self.structure_activity_reference <= 0.0:
            raise ValueError("music timing structure activity reference must be positive")
        if not 0.0 <= self.beat_confidence_threshold <= 1.0:
            raise ValueError("music timing beat confidence threshold must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MusicCutAlignmentConfig:
    max_snap_seconds: float = 0.180
    minimum_node_confidence: float = 0.42
    strong_node_confidence: float = 0.62

    def __post_init__(self) -> None:
        if not 0.0 < self.max_snap_seconds <= 1.0:
            raise ValueError("music cut maximum snap window must be in (0, 1]")
        for name in ("minimum_node_confidence", "strong_node_confidence"):
            value = float(getattr(self, name))
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def music_timing_input_fingerprint(
    track_sha256: str,
    config: MusicTimingAnalyzerConfig,
) -> str:
    return fingerprint(
        {
            "analyzer_version": MUSIC_TIMING_ANALYZER_VERSION,
            "track_sha256": str(track_sha256),
            "feature_and_peak_parameters": config.to_dict(),
        }
    )


def _round(value: float) -> float:
    return round(float(value), 6)


def _robust_unit_scale(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=np.float64))
    if values.size == 0:
        return values
    lower = float(np.percentile(values, 10.0))
    upper = float(np.percentile(values, 98.0))
    if upper - lower <= 1e-12:
        return np.zeros_like(values)
    return np.clip((values - lower) / (upper - lower), 0.0, 1.0)


def _moving_mean(values: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or values.shape[0] <= 1:
        return values.copy()
    prefix = np.concatenate(
        (np.zeros((1, values.shape[1]), dtype=np.float64), np.cumsum(values, axis=0)),
        axis=0,
    )
    indexes = np.arange(values.shape[0])
    starts = np.maximum(0, indexes - radius)
    ends = np.minimum(values.shape[0], indexes + radius + 1)
    return (prefix[ends] - prefix[starts]) / (ends - starts)[:, None]


def _find_peaks(
    values: np.ndarray,
    *,
    prominence: float,
    distance: int,
) -> np.ndarray:
    # SciPy already backs the repository's global assignment solver. Keep this
    # import on the enabled BGM-analysis path so disabled BGM gains no eager
    # dependency or startup behavior.
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(values, prominence=prominence, distance=distance)
    return peaks


def _decode_audio(
    path: Path,
    *,
    ffmpeg_path: Path,
    sample_rate: int,
) -> np.ndarray:
    command = [
        str(ffmpeg_path),
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    result = subprocess.run(
        command,
        check=False,
        capture_output=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"background-music PCM decode failed: {detail[-500:]}")
    samples = np.frombuffer(result.stdout, dtype="<f4").astype(np.float64)
    if samples.size < max(32, sample_rate // 10):
        raise ValueError("background-music PCM decode produced insufficient audio")
    return np.clip(samples, -1.0, 1.0)


def _frame_features(
    samples: np.ndarray,
    config: MusicTimingAnalyzerConfig,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    frame_length = int(config.frame_length)
    hop = int(config.hop_length)
    if samples.size < frame_length:
        samples = np.pad(samples, (0, frame_length - samples.size))
    frame_count = 1 + int(math.ceil((samples.size - frame_length) / hop))
    padded_size = (frame_count - 1) * hop + frame_length
    if samples.size < padded_size:
        samples = np.pad(samples, (0, padded_size - samples.size))

    window = np.hanning(frame_length).astype(np.float64)
    frequencies = np.fft.rfftfreq(frame_length, 1.0 / config.sample_rate)
    bass_mask = frequencies <= float(config.bass_max_hz)
    band_edges = np.geomspace(30.0, config.sample_rate / 2.0, 17)
    band_masks = [
        (frequencies >= band_edges[index]) & (frequencies < band_edges[index + 1])
        for index in range(len(band_edges) - 1)
    ]
    onset = np.zeros(frame_count, dtype=np.float64)
    rms = np.zeros(frame_count, dtype=np.float64)
    bass = np.zeros(frame_count, dtype=np.float64)
    band_log = np.zeros((frame_count, len(band_masks)), dtype=np.float64)
    previous_spectrum = np.zeros(frequencies.size, dtype=np.float64)
    previous_bass = 0.0

    block_size = 384
    for block_start in range(0, frame_count, block_size):
        block_end = min(frame_count, block_start + block_size)
        starts = np.arange(block_start, block_end) * hop
        indexes = starts[:, None] + np.arange(frame_length)[None, :]
        frames = samples[indexes]
        rms[block_start:block_end] = np.sqrt(np.mean(frames * frames, axis=1))
        spectra = np.log1p(np.abs(np.fft.rfft(frames * window, axis=1)))
        prior = np.vstack((previous_spectrum[None, :], spectra[:-1]))
        positive_flux = np.maximum(0.0, spectra - prior)
        onset[block_start:block_end] = np.sqrt(np.mean(positive_flux * positive_flux, axis=1))
        bass_energy = np.mean(spectra[:, bass_mask] ** 2, axis=1)
        bass_prior = np.concatenate(([previous_bass], bass_energy[:-1]))
        bass[block_start:block_end] = np.maximum(0.0, bass_energy - bass_prior)
        for band_index, mask in enumerate(band_masks):
            if np.any(mask):
                band_log[block_start:block_end, band_index] = np.mean(
                    spectra[:, mask], axis=1
                )
        previous_spectrum = spectra[-1]
        previous_bass = float(bass_energy[-1])

    energy_change = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    frames_per_context = max(
        1,
        int(round(config.section_context_seconds * config.sample_rate / hop)),
    )
    smooth_bands = _moving_mean(band_log, max(1, frames_per_context // 5))
    novelty = np.zeros(frame_count, dtype=np.float64)
    if frame_count > frames_per_context * 2:
        prefix = np.vstack(
            (np.zeros((1, smooth_bands.shape[1])), np.cumsum(smooth_bands, axis=0))
        )
        centers = np.arange(frames_per_context, frame_count - frames_per_context)
        left = (prefix[centers] - prefix[centers - frames_per_context]) / frames_per_context
        right = (
            prefix[centers + frames_per_context] - prefix[centers]
        ) / frames_per_context
        cosine = 1.0 - np.sum(left * right, axis=1) / (
            np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1) + 1e-12
        )
        energy_contrast = np.abs(
            np.log1p(np.linalg.norm(right, axis=1))
            - np.log1p(np.linalg.norm(left, axis=1))
        )
        novelty[centers] = np.maximum(0.0, cosine) + 0.25 * energy_contrast

    times = (np.arange(frame_count) * hop + frame_length / 2.0) / config.sample_rate
    rms_mean = float(np.mean(rms))
    rms_coefficient_of_variation = float(np.std(rms) / (rms_mean + 1e-12))
    rms_modulation_range = float(
        (np.percentile(rms, 95.0) - np.percentile(rms, 10.0))
        / (np.percentile(rms, 95.0) + 1e-12)
    )
    transient_activity_confidence = max(
        0.0,
        min(
            1.0,
            max(
                rms_coefficient_of_variation / 0.18,
                rms_modulation_range / 0.35,
            ),
        ),
    )
    structure_novelty_p98 = float(np.percentile(novelty, 98.0))
    structure_activity_confidence = max(
        0.0,
        min(1.0, structure_novelty_p98 / config.structure_activity_reference),
    )
    return times, {
        "onset": _robust_unit_scale(onset),
        "energy_change": _robust_unit_scale(energy_change),
        "bass_transient": _robust_unit_scale(bass),
        "structure_novelty": _robust_unit_scale(novelty),
        "structure_novelty_absolute": novelty,
        "rms": _robust_unit_scale(rms),
    }, {
        "rms_coefficient_of_variation": _round(rms_coefficient_of_variation),
        "rms_modulation_range": _round(rms_modulation_range),
        "transient_activity_confidence": _round(transient_activity_confidence),
        "structure_novelty_p98": _round(structure_novelty_p98),
        "structure_activity_confidence": _round(structure_activity_confidence),
    }


def _tempo_grid(
    onset: np.ndarray,
    bass: np.ndarray,
    *,
    sample_rate: int,
    hop_length: int,
    minimum_bpm: float,
    maximum_bpm: float,
) -> tuple[float | None, float, np.ndarray]:
    envelope = np.asarray(0.72 * onset + 0.28 * bass, dtype=np.float64)
    centered = envelope - float(np.mean(envelope))
    energy = float(np.dot(centered, centered))
    if energy <= 1e-9 or envelope.size < 12:
        return None, 0.0, np.array([], dtype=int)
    frames_per_second = sample_rate / hop_length
    minimum_lag = max(2, int(math.floor(60.0 * frames_per_second / maximum_bpm)))
    maximum_lag = min(
        envelope.size // 2,
        int(math.ceil(60.0 * frames_per_second / minimum_bpm)),
    )
    if maximum_lag <= minimum_lag:
        return None, 0.0, np.array([], dtype=int)
    lags = np.arange(minimum_lag, maximum_lag + 1)
    correlations = np.array(
        [
            np.dot(centered[lag:], centered[:-lag])
            / (np.linalg.norm(centered[lag:]) * np.linalg.norm(centered[:-lag]) + 1e-12)
            for lag in lags
        ]
    )
    correlation_by_lag = {
        int(lag): float(value) for lag, value in zip(lags, correlations, strict=True)
    }
    harmonic_scores = []
    for lag, value in zip(lags, correlations, strict=True):
        harmonic_support = 0.0
        for multiple, weight in ((2, 0.35), (3, 0.15)):
            center = int(lag) * multiple
            nearby = [
                correlation_by_lag.get(candidate, -1.0)
                for candidate in range(center - 1, center + 2)
            ]
            harmonic_support += weight * max(0.0, max(nearby))
        harmonic_scores.append(float(value) + harmonic_support)
    best_lag = int(lags[int(np.argmax(harmonic_scores))])
    best_correlation = max(0.0, correlation_by_lag[best_lag])
    refined_lag = float(best_lag)
    left = correlation_by_lag.get(best_lag - 1)
    center = correlation_by_lag.get(best_lag)
    right = correlation_by_lag.get(best_lag + 1)
    if left is not None and center is not None and right is not None:
        denominator = left - 2.0 * center + right
        if abs(denominator) > 1e-9:
            offset = 0.5 * (left - right) / denominator
            if abs(offset) <= 0.5:
                refined_lag += offset
    phase_scores = np.array(
        [float(np.mean(envelope[phase::best_lag])) for phase in range(best_lag)]
    )
    phase = int(np.argmax(phase_scores))
    grid = np.unique(
        np.rint(
            phase + np.arange(int(math.ceil(envelope.size / refined_lag))) * refined_lag
        ).astype(int)
    )
    grid = grid[grid < envelope.size]
    grid_mean = float(np.mean(envelope[grid])) if grid.size else 0.0
    background = float(np.mean(envelope))
    contrast = max(0.0, min(1.0, (grid_mean - background) / (1.0 - background + 1e-9)))
    confidence = max(0.0, min(1.0, 0.62 * best_correlation + 0.38 * contrast))
    tempo = 60.0 * frames_per_second / refined_lag
    return float(tempo), float(confidence), grid


class MusicTimingAnalyzer:
    """Deterministic musical-event analysis over a decoded mono PCM track."""

    def __init__(self, config: MusicTimingAnalyzerConfig | None = None) -> None:
        self.config = config or MusicTimingAnalyzerConfig()

    def analyze_file(
        self,
        path: Path | str,
        *,
        ffmpeg_path: Path | str,
        track_sha256: str | None = None,
    ) -> dict[str, Any]:
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        actual_sha256 = sha256_file(source)
        if track_sha256 is not None and actual_sha256 != track_sha256:
            raise ValueError("background-music track SHA-256 changed before analysis")
        ffmpeg = resolve_executable("ffmpeg", ffmpeg_path)
        if ffmpeg is None:
            raise ValueError("FFmpeg is required for background-music analysis")
        samples = _decode_audio(
            source,
            ffmpeg_path=ffmpeg,
            sample_rate=self.config.sample_rate,
        )
        return self.analyze_samples(samples, track_sha256=actual_sha256)

    def analyze_samples(
        self,
        samples: np.ndarray,
        *,
        track_sha256: str,
    ) -> dict[str, Any]:
        values = np.nan_to_num(np.asarray(samples, dtype=np.float64).reshape(-1))
        if values.size < max(32, self.config.sample_rate // 10):
            raise ValueError("music timing analysis requires at least 100 ms of audio")
        times, features, analysis_quality = _frame_features(values, self.config)
        tempo, beat_confidence, beat_grid = _tempo_grid(
            features["onset"],
            features["bass_transient"],
            sample_rate=self.config.sample_rate,
            hop_length=self.config.hop_length,
            minimum_bpm=self.config.tempo_min_bpm,
            maximum_bpm=self.config.tempo_max_bpm,
        )
        beat_confidence *= analysis_quality["transient_activity_confidence"]
        reliable_grid = beat_confidence >= self.config.beat_confidence_threshold
        if not reliable_grid:
            tempo = None
            beat_grid = np.array([], dtype=int)
        nodes = self._nodes(
            times,
            features,
            beat_grid,
            beat_confidence,
            transient_activity_confidence=analysis_quality[
                "transient_activity_confidence"
            ],
        )
        duration = values.size / self.config.sample_rate
        sections = self._sections(times, features, nodes, duration=duration)
        seam = self._seam_analysis(values)
        payload: dict[str, Any] = {
            "schema_version": MUSIC_TIMING_SCHEMA_VERSION,
            "analyzer_version": MUSIC_TIMING_ANALYZER_VERSION,
            "input_fingerprint": music_timing_input_fingerprint(
                track_sha256, self.config
            ),
            "track_sha256": track_sha256,
            "duration_seconds": _round(duration),
            "sample_rate": self.config.sample_rate,
            "tempo_bpm": (_round(tempo) if tempo is not None else None),
            "beat_confidence": _round(beat_confidence),
            "status": "ok" if reliable_grid else "low_confidence",
            "normalization": "per-track-robust-percentile-10-98-to-unit-interval",
            "analysis_quality": analysis_quality,
            "feature_and_peak_parameters": self.config.to_dict(),
            "seam_analysis": seam,
            "sections": sections,
            "nodes": nodes,
        }
        payload["fingerprint"] = fingerprint(payload)
        return payload

    def _nodes(
        self,
        times: np.ndarray,
        features: Mapping[str, np.ndarray],
        beat_grid: np.ndarray,
        beat_confidence: float,
        *,
        transient_activity_confidence: float,
    ) -> list[dict[str, Any]]:
        frame_rate = self.config.sample_rate / self.config.hop_length
        onset_distance = max(
            1,
            int(round(self.config.onset_peak_min_interval_seconds * frame_rate)),
        )
        section_distance = max(
            1,
            int(round(self.config.section_min_interval_seconds * frame_rate)),
        )
        onset_salience = math.sqrt(transient_activity_confidence) * (
            0.58 * features["onset"]
            + 0.24 * features["bass_transient"]
            + 0.18 * features["energy_change"]
        )
        onset_peaks = _find_peaks(
            onset_salience,
            prominence=self.config.onset_peak_prominence,
            distance=onset_distance,
        )
        per_frame_structure_confidence = np.clip(
            features["structure_novelty_absolute"]
            / self.config.structure_activity_reference,
            0.0,
            1.0,
        )
        effective_structure_novelty = features["structure_novelty"] * np.sqrt(
            per_frame_structure_confidence
        )
        section_peaks = _find_peaks(
            effective_structure_novelty,
            prominence=self.config.section_peak_prominence,
            distance=section_distance,
        )
        candidates: list[dict[str, Any]] = []
        downbeat_offset: int | None = None
        if beat_grid.size:
            accents = np.array(
                [
                    0.45 * features["onset"][index]
                    + 0.35 * features["bass_transient"][index]
                    + 0.20 * features["energy_change"][index]
                    for index in beat_grid
                ]
            )
            if accents.size >= 4:
                phase_scores = [float(np.mean(accents[offset::4])) for offset in range(4)]
                downbeat_offset = int(np.argmax(phase_scores))
            for beat_index, frame_index in enumerate(beat_grid.tolist()):
                candidates.append(
                    {
                        "frame": frame_index,
                        "beat_index": beat_index,
                        "is_beat": True,
                        "is_downbeat": (
                            downbeat_offset is not None
                            and beat_index % 4 == downbeat_offset
                        ),
                        "is_onset": False,
                        "is_section": False,
                    }
                )
        for frame_index in onset_peaks.tolist():
            if onset_salience[frame_index] >= 0.42:
                candidates.append(
                    {
                        "frame": frame_index,
                        "beat_index": None,
                        "is_beat": False,
                        "is_downbeat": False,
                        "is_onset": True,
                        "is_section": False,
                    }
                )
        for frame_index in section_peaks.tolist():
            if effective_structure_novelty[frame_index] >= 0.52:
                candidates.append(
                    {
                        "frame": frame_index,
                        "beat_index": None,
                        "is_beat": False,
                        "is_downbeat": False,
                        "is_onset": False,
                        "is_section": True,
                    }
                )
        candidates.sort(key=lambda item: (item["frame"], not item["is_beat"]))
        merge_frames = max(1, int(round(self.config.node_merge_seconds * frame_rate)))
        merged: list[dict[str, Any]] = []
        for candidate in candidates:
            if merged and candidate["frame"] - merged[-1]["frame"] <= merge_frames:
                target = merged[-1]
                if onset_salience[candidate["frame"]] > onset_salience[target["frame"]]:
                    target["frame"] = candidate["frame"]
                for flag in ("is_beat", "is_downbeat", "is_onset", "is_section"):
                    target[flag] = bool(target[flag] or candidate[flag])
                if target["beat_index"] is None:
                    target["beat_index"] = candidate["beat_index"]
            else:
                merged.append(dict(candidate))

        result: list[dict[str, Any]] = []
        section_id = 0
        for candidate in merged:
            frame_index = int(candidate["frame"])
            feature_row = {
                "onset": _round(features["onset"][frame_index]),
                "bass_transient": _round(features["bass_transient"][frame_index]),
                "energy_change": _round(features["energy_change"][frame_index]),
                "structure_novelty": _round(
                    features["structure_novelty"][frame_index]
                ),
                "structure_novelty_absolute": _round(
                    features["structure_novelty_absolute"][frame_index]
                ),
                "downbeat_probability": 0.0,
            }
            salience = (
                0.34 * feature_row["onset"]
                + 0.23 * feature_row["bass_transient"]
                + 0.18 * feature_row["energy_change"]
                + 0.25 * effective_structure_novelty[frame_index]
            )
            node_type = "onset_accent"
            level = "medium"
            if candidate["is_section"]:
                section_id += 1
                if (
                    feature_row["energy_change"] >= 0.42
                    or feature_row["onset"] >= 0.60
                ):
                    node_type = "drop"
                else:
                    node_type = "section_boundary"
                level = "strong"
                salience = max(
                    salience,
                    effective_structure_novelty[frame_index],
                )
            elif (
                candidate["is_onset"]
                and effective_structure_novelty[frame_index] >= 0.52
                and (
                    feature_row["energy_change"] >= 0.42
                    or feature_row["onset"] >= 0.60
                )
            ):
                node_type = "drop"
                level = "strong"
            elif candidate["is_downbeat"]:
                feature_row["downbeat_probability"] = _round(
                    min(1.0, 0.58 + 0.42 * salience)
                )
                if salience >= 0.68:
                    node_type = "downbeat_accent"
                    level = "strong"
                else:
                    node_type = "downbeat"
                    level = "medium"
            elif candidate["is_beat"]:
                if (
                    feature_row["onset"] >= 0.62
                    or feature_row["bass_transient"] >= 0.62
                ):
                    node_type = "drum_accent"
                    level = "medium"
                else:
                    node_type = "beat"
                    level = "weak"
            confidence = salience
            if candidate["is_beat"]:
                confidence = 0.58 * beat_confidence + 0.42 * salience
            beat_index = candidate["beat_index"]
            bar_index = None
            if candidate["is_downbeat"] and beat_index is not None:
                bar_index = max(0, (int(beat_index) - int(downbeat_offset or 0)) // 4)
            result.append(
                {
                    "time_seconds": _round(times[frame_index]),
                    "type": node_type,
                    "level": level,
                    "strength": _round(salience),
                    "confidence": _round(max(0.0, min(1.0, confidence))),
                    "beat_index": beat_index,
                    "bar_index": bar_index,
                    "section_id": section_id,
                    "features": feature_row,
                }
            )
        return result

    def _sections(
        self,
        times: np.ndarray,
        features: Mapping[str, np.ndarray],
        nodes: list[dict[str, Any]],
        *,
        duration: float,
    ) -> list[dict[str, Any]]:
        transition_nodes = [
            row
            for row in nodes
            if row["level"] == "strong"
            and row["type"] in {"drop", "section_boundary"}
            and 0.35 < float(row["time_seconds"]) < duration - 0.35
        ]
        coalesced: list[dict[str, Any]] = []
        for row in transition_nodes:
            if (
                coalesced
                and float(row["time_seconds"])
                - float(coalesced[-1]["time_seconds"])
                < 0.75
            ):
                prior = coalesced[-1]
                row_score = float(row["features"]["structure_novelty_absolute"])
                prior_score = float(
                    prior["features"]["structure_novelty_absolute"]
                )
                if row_score > prior_score:
                    coalesced[-1] = row
                continue
            coalesced.append(row)

        boundaries = [0.0, *[float(row["time_seconds"]) for row in coalesced], duration]
        sections: list[dict[str, Any]] = []
        section_scores: list[float] = []
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            mask = (times >= start) & (times < end)
            if not np.any(mask):
                mask = np.abs(times - (start + end) / 2.0) == np.min(
                    np.abs(times - (start + end) / 2.0)
                )
            mean_rms = float(np.mean(features["rms"][mask]))
            mean_onset = float(np.mean(features["onset"][mask]))
            mean_bass = float(np.mean(features["bass_transient"][mask]))
            score = 0.55 * mean_rms + 0.30 * mean_onset + 0.15 * mean_bass
            section_scores.append(score)
            incoming = coalesced[index - 1] if index > 0 else None
            sections.append(
                {
                    "section_id": index,
                    "start_seconds": _round(start),
                    "end_seconds": _round(end),
                    "role": "main",
                    "incoming_transition_type": (
                        incoming["type"] if incoming is not None else None
                    ),
                    "features": {
                        "mean_rms": _round(mean_rms),
                        "mean_onset": _round(mean_onset),
                        "mean_bass_transient": _round(mean_bass),
                        "energy_salience": _round(score),
                    },
                }
            )
        if len(sections) > 1:
            sections[0]["role"] = "intro"
            climax_index = max(range(1, len(sections)), key=section_scores.__getitem__)
            sections[climax_index]["role"] = "climax"
            for index, section in enumerate(sections[1:], 1):
                if (
                    index != climax_index
                    and section["incoming_transition_type"] == "drop"
                ):
                    section["role"] = "drop"
        for node in nodes:
            node_time = float(node["time_seconds"])
            section_index = max(
                index
                for index, start in enumerate(boundaries[:-1])
                if start <= node_time + 1e-9
            )
            node["section_id"] = section_index
            node["section_role"] = sections[section_index]["role"]
        return sections

    def _seam_analysis(self, samples: np.ndarray) -> dict[str, Any]:
        window = max(16, int(round(self.config.sample_rate * 0.05)))
        start = samples[:window]
        end = samples[-window:]
        scale = float(np.percentile(np.abs(samples), 95.0)) + 1e-9
        endpoint_jump = min(1.0, abs(float(end[-1] - start[0])) / scale)
        rms_start = math.sqrt(float(np.mean(start * start)))
        rms_end = math.sqrt(float(np.mean(end * end)))
        rms_jump = min(1.0, abs(rms_end - rms_start) / scale)
        score = min(1.0, 0.65 * endpoint_jump + 0.35 * rms_jump)
        return {
            "discontinuity_score": _round(score),
            "continuous": bool(score < 0.25),
            "method": "endpoint-and-50ms-rms-discontinuity-v1",
        }


def load_or_analyze_music_timing_map(
    output_root: Path | str,
    music_plan: Mapping[str, Any],
    *,
    ffmpeg_path: Path | str,
    resume: bool,
    config: MusicTimingAnalyzerConfig | None = None,
) -> dict[str, Any]:
    active_config = config or MusicTimingAnalyzerConfig()
    asset = music_plan.get("audio_asset")
    if not isinstance(asset, Mapping):
        raise ValueError("background-music plan lacks an audio asset")
    source = Path(str(asset.get("local_path") or "")).expanduser().resolve()
    track_sha256 = str(asset.get("sha256") or "")
    expected = music_timing_input_fingerprint(track_sha256, active_config)
    path = Path(output_root).expanduser().resolve() / "music_timing_map.json"
    if resume and path.is_file():
        try:
            cached = load_json(path)
            if (
                isinstance(cached, Mapping)
                and cached.get("schema_version") == MUSIC_TIMING_SCHEMA_VERSION
                and cached.get("analyzer_version")
                == MUSIC_TIMING_ANALYZER_VERSION
                and cached.get("input_fingerprint") == expected
                and cached.get("track_sha256") == track_sha256
                and cached.get("feature_and_peak_parameters")
                == active_config.to_dict()
                and cached.get("status")
                in {"ok", "low_confidence", "analysis_failed"}
                and isinstance(cached.get("nodes"), list)
                and cached.get("fingerprint")
                == fingerprint(
                    {key: value for key, value in cached.items() if key != "fingerprint"}
                )
            ):
                return dict(cached)
        except (OSError, TypeError, ValueError):
            pass
    try:
        result = MusicTimingAnalyzer(active_config).analyze_file(
            source,
            ffmpeg_path=ffmpeg_path,
            track_sha256=track_sha256,
        )
    except Exception as exc:
        result = {
            "schema_version": MUSIC_TIMING_SCHEMA_VERSION,
            "analyzer_version": MUSIC_TIMING_ANALYZER_VERSION,
            "input_fingerprint": expected,
            "track_sha256": track_sha256,
            "duration_seconds": 0.0,
            "sample_rate": active_config.sample_rate,
            "tempo_bpm": None,
            "beat_confidence": 0.0,
            "status": "analysis_failed",
            "normalization": "not_applied",
            "analysis_quality": None,
            "feature_and_peak_parameters": active_config.to_dict(),
            "seam_analysis": None,
            "sections": [],
            "nodes": [],
            "failure": {
                "type": type(exc).__name__,
                "message": str(exc).strip()[:1000],
            },
        }
        result["fingerprint"] = fingerprint(result)
    write_json_atomic(path, result)
    return result


def music_loop_spec(
    music_plan: Mapping[str, Any],
    *,
    timeline_duration: float,
) -> dict[str, Any]:
    mix = music_plan.get("mix")
    if not isinstance(mix, Mapping):
        raise ValueError("background-music plan lacks mix settings")
    return {
        "mode": "repeat-from-zero-then-trim",
        "source_offset_seconds": 0.0,
        "crossfade_seconds": 0.0,
        "timeline_duration_seconds": _round(timeline_duration),
        "fade_in_seconds": _round(float(mix["fade_in_seconds"])),
        "fade_out_seconds": _round(float(mix["fade_out_seconds"])),
    }


def expand_music_timing_nodes(
    timing_map: Mapping[str, Any],
    *,
    loop: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if timing_map.get("status") == "analysis_failed":
        return [], []
    track_duration = float(timing_map.get("duration_seconds") or 0.0)
    timeline_duration = float(loop.get("timeline_duration_seconds") or 0.0)
    offset = float(loop.get("source_offset_seconds") or 0.0)
    if track_duration <= 0.0 or timeline_duration <= 0.0:
        raise ValueError("music timing expansion requires positive durations")
    raw_nodes = timing_map.get("nodes")
    if not isinstance(raw_nodes, list):
        raise ValueError("music timing map nodes must be an array")
    fade_in = float(loop.get("fade_in_seconds") or 0.0)
    fade_out = float(loop.get("fade_out_seconds") or 0.0)
    cycle_count = max(1, int(math.ceil((timeline_duration + offset) / track_duration)))
    expanded: list[dict[str, Any]] = []
    for cycle_index in range(cycle_count):
        cycle_origin = cycle_index * track_duration - offset
        for raw in raw_nodes:
            if not isinstance(raw, Mapping):
                raise ValueError("music timing node must be an object")
            time_seconds = cycle_origin + float(raw["time_seconds"])
            if not 0.0 <= time_seconds <= timeline_duration:
                continue
            fade_gain = 1.0
            if fade_in > 0.0:
                fade_gain = min(fade_gain, max(0.0, time_seconds / fade_in))
            if fade_out > 0.0:
                fade_gain = min(
                    fade_gain,
                    max(0.0, (timeline_duration - time_seconds) / fade_out),
                )
            node = dict(raw)
            node.update(
                {
                    "time_seconds": _round(time_seconds),
                    "source_time_seconds": _round(float(raw["time_seconds"])),
                    "cycle_index": cycle_index,
                    "fade_gain": _round(fade_gain),
                    "effective_confidence": _round(
                        float(raw.get("confidence") or 0.0) * math.sqrt(fade_gain)
                    ),
                }
            )
            expanded.append(node)
    expanded.sort(key=lambda item: (item["time_seconds"], item["cycle_index"]))
    deduplicated: list[dict[str, Any]] = []
    for node in expanded:
        if (
            deduplicated
            and abs(node["time_seconds"] - deduplicated[-1]["time_seconds"]) <= 1e-6
        ):
            if node["effective_confidence"] > deduplicated[-1]["effective_confidence"]:
                deduplicated[-1] = node
            continue
        deduplicated.append(node)

    seam_data = timing_map.get("seam_analysis")
    seams: list[dict[str, Any]] = []
    for cycle_index in range(1, cycle_count):
        seam_time = cycle_index * track_duration - offset
        if not 0.0 < seam_time < timeline_duration:
            continue
        continuous = (
            bool(seam_data.get("continuous"))
            if isinstance(seam_data, Mapping)
            else None
        )
        seams.append(
            {
                "time_seconds": _round(seam_time),
                "type": "loop_seam",
                "cycle_index": cycle_index,
                "continuous": continuous,
                "discontinuity_score": (
                    _round(float(seam_data["discontinuity_score"]))
                    if isinstance(seam_data, Mapping)
                    else None
                ),
                "eligible_for_cut_alignment": False,
                "reason": "loop seams are audit events, never synthetic beat nodes",
            }
        )
    return deduplicated, seams


def music_cut_alignment_input_fingerprint(
    *,
    timing_map: Mapping[str, Any],
    music_plan: Mapping[str, Any],
    base_timeline: MultiSourceTimeline,
    qualified_bounds: Mapping[str, tuple[float, float]],
    minimum_clip_duration: float,
    narration_unit_by_beat: Mapping[str, str],
    major_transition_beat_ids: Sequence[str],
    immutable_hashes: Mapping[str, str] | None,
    config: MusicCutAlignmentConfig,
) -> str:
    return fingerprint(
        {
            "policy_version": MUSIC_CUT_ALIGNMENT_POLICY_VERSION,
            "timing_map_fingerprint": timing_map.get("fingerprint"),
            "track_sha256": timing_map.get("track_sha256"),
            "analyzer_version": timing_map.get("analyzer_version"),
            "feature_and_peak_parameters": timing_map.get(
                "feature_and_peak_parameters"
            ),
            "loop": music_loop_spec(
                music_plan, timeline_duration=base_timeline.duration
            ),
            "base_timeline_fingerprint": base_timeline.fingerprint,
            "qualified_bounds": {
                key: [_round(value[0]), _round(value[1])]
                for key, value in sorted(qualified_bounds.items())
            },
            "minimum_clip_duration": _round(minimum_clip_duration),
            "narration_unit_by_beat": dict(sorted(narration_unit_by_beat.items())),
            "major_transition_beat_ids": sorted(set(major_transition_beat_ids)),
            "immutable_hashes": dict(sorted((immutable_hashes or {}).items())),
            "alignment_parameters": config.to_dict(),
        }
    )


def _timeline_identity_rows(timeline: MultiSourceTimeline) -> list[tuple[str, ...]]:
    return [
        (
            clip.clip_id,
            clip.assignment_id,
            clip.beat_id,
            clip.source_id,
            clip.source_path,
            clip.qualified_shot_id,
            clip.shot_id,
        )
        for clip in timeline.clips
    ]


def _has_source_collisions(clips: Sequence[Mapping[str, Any]]) -> bool:
    for index, left in enumerate(clips):
        for right in clips[index + 1 :]:
            if left["source_id"] != right["source_id"]:
                continue
            overlap = min(float(left["source_out"]), float(right["source_out"])) - max(
                float(left["source_in"]), float(right["source_in"])
            )
            if overlap > 1e-6:
                return True
    return False


def music_alignment_invariants(
    base_timeline: MultiSourceTimeline,
    aligned_timeline: MultiSourceTimeline,
    *,
    qualified_bounds: Mapping[str, tuple[float, float]],
    minimum_clip_duration: float,
    narration_unit_by_beat: Mapping[str, str],
) -> dict[str, bool]:
    rows = [clip.to_dict() for clip in aligned_timeline.clips]
    source_ranges_valid = all(
        clip.qualified_shot_id in qualified_bounds
        and clip.source_in >= qualified_bounds[clip.qualified_shot_id][0] - 1e-6
        and clip.source_out <= qualified_bounds[clip.qualified_shot_id][1] + 1e-6
        for clip in aligned_timeline.clips
    )
    continuity = all(
        abs(right.timeline_in - left.timeline_out) <= 1e-6
        for left, right in zip(aligned_timeline.clips, aligned_timeline.clips[1:])
    )
    base_units = [narration_unit_by_beat.get(clip.beat_id, clip.beat_id) for clip in base_timeline.clips]
    aligned_units = [
        narration_unit_by_beat.get(clip.beat_id, clip.beat_id)
        for clip in aligned_timeline.clips
    ]
    result = {
        "timeline_continuity": continuity,
        "total_duration": abs(aligned_timeline.duration - base_timeline.duration) <= 1e-6,
        "minimum_shot_duration": all(
            clip.duration >= minimum_clip_duration - 1e-6
            for clip in aligned_timeline.clips
        ),
        "source_range_bounds": source_ranges_valid,
        "source_identity": [clip.source_id for clip in aligned_timeline.clips]
        == [clip.source_id for clip in base_timeline.clips],
        "qualified_shot_identity": _timeline_identity_rows(aligned_timeline)
        == _timeline_identity_rows(base_timeline),
        "shot_count": len(aligned_timeline.clips) == len(base_timeline.clips),
        "shot_order": [clip.clip_id for clip in aligned_timeline.clips]
        == [clip.clip_id for clip in base_timeline.clips],
        "shot_collision": not _has_source_collisions(rows),
        "narration_unit_identity": aligned_units == base_units,
        "spoken_visual_boundaries": all(
            abs(aligned_timeline.clips[index].timeline_out - left.timeline_out) <= 1e-6
            for index, (left, right) in enumerate(zip(base_timeline.clips, base_timeline.clips[1:]))
            if left.beat_id != right.beat_id
        ),
        "assignment_fingerprint": aligned_timeline.assignment_fingerprint
        == base_timeline.assignment_fingerprint,
    }
    result["all_passed"] = all(result.values())
    return result


def _candidate_summary(node: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: node.get(key)
        for key in (
            "time_seconds",
            "source_time_seconds",
            "cycle_index",
            "type",
            "level",
            "strength",
            "confidence",
            "effective_confidence",
            "beat_index",
            "bar_index",
            "section_id",
            "section_role",
        )
    }


def _collision_free_after_boundary_move(
    clips: Sequence[Mapping[str, Any]],
    left_index: int,
    left_source_out: float,
    right_source_in: float,
) -> bool:
    proposed = [dict(value) for value in clips]
    proposed[left_index]["source_out"] = left_source_out
    proposed[left_index + 1]["source_in"] = right_source_in
    return not _has_source_collisions(proposed)


def align_timeline_to_music(
    base_timeline: MultiSourceTimeline,
    timing_map: Mapping[str, Any],
    music_plan: Mapping[str, Any],
    *,
    qualified_bounds: Mapping[str, tuple[float, float]],
    minimum_clip_duration: float,
    narration_unit_by_beat: Mapping[str, str],
    major_transition_beat_ids: Sequence[str] = (),
    immutable_hashes: Mapping[str, str] | None = None,
    config: MusicCutAlignmentConfig | None = None,
) -> tuple[MultiSourceTimeline, dict[str, Any]]:
    active_config = config or MusicCutAlignmentConfig()
    loop = music_loop_spec(music_plan, timeline_duration=base_timeline.duration)
    expanded_nodes, loop_seams = expand_music_timing_nodes(timing_map, loop=loop)
    mutable = [clip.to_dict() for clip in base_timeline.clips]
    records: list[dict[str, Any]] = []
    major_ids = set(major_transition_beat_ids)
    analysis_status = str(timing_map.get("status") or "analysis_failed")
    window = active_config.max_snap_seconds

    for index in range(len(mutable) - 1):
        left = mutable[index]
        right = mutable[index + 1]
        original_cut = float(base_timeline.clips[index].timeline_out)
        current_cut = float(left["timeline_out"])
        left_unit = narration_unit_by_beat.get(str(left["beat_id"]), str(left["beat_id"]))
        right_unit = narration_unit_by_beat.get(str(right["beat_id"]), str(right["beat_id"]))
        semantic_boundary = str(left["beat_id"]) != str(right["beat_id"])
        major_boundary = str(right["beat_id"]) in major_ids
        boundary_kind = (
            "major_transition"
            if major_boundary
            else "narration_semantic_boundary"
            if semantic_boundary
            else "ordinary_hard_cut"
        )
        nearby = [
            node
            for node in expanded_nodes
            if abs(float(node["time_seconds"]) - original_cut) <= window + 1e-9
        ]
        nearby.sort(
            key=lambda node: (
                abs(float(node["time_seconds"]) - original_cut),
                -float(node.get("effective_confidence") or 0.0),
            )
        )
        eligible: list[dict[str, Any]] = []
        for node in nearby:
            level = str(node.get("level") or "")
            confidence = float(node.get("effective_confidence") or 0.0)
            if level == "weak":
                continue
            if (semantic_boundary or major_boundary) and level != "strong":
                continue
            threshold = (
                active_config.strong_node_confidence
                if level == "strong"
                else active_config.minimum_node_confidence
            )
            if confidence >= threshold:
                eligible.append(node)

        before_durations = {
            "left": _round(float(left["timeline_out"]) - float(left["timeline_in"])),
            "right": _round(float(right["timeline_out"]) - float(right["timeline_in"])),
        }
        selected = eligible[0] if eligible else None
        applied = False
        reason = ""
        aligned_cut = original_cut
        delta = 0.0
        if semantic_boundary:
            reason = "spoken_visual_boundary_locked"
        elif analysis_status == "analysis_failed":
            reason = "analysis_failed"
        elif not nearby:
            reason = "no_music_node_within_window"
        elif selected is None:
            reason = (
                "semantic_boundary_requires_reliable_strong_node"
                if semantic_boundary or major_boundary
                else "no_reliable_medium_or_strong_node"
            )
        else:
            aligned_cut = float(selected["time_seconds"])
            delta = aligned_cut - original_cut
            if abs(delta) <= 1e-6:
                reason = "already_aligned"
            else:
                left_duration = aligned_cut - float(left["timeline_in"])
                right_duration = float(right["timeline_out"]) - aligned_cut
                left_source_out = float(left["source_out"]) + delta
                right_source_in = float(right["source_in"]) + delta
                left_bounds = qualified_bounds.get(str(left["qualified_shot_id"]))
                right_bounds = qualified_bounds.get(str(right["qualified_shot_id"]))
                if (
                    left_duration < minimum_clip_duration - 1e-6
                    or right_duration < minimum_clip_duration - 1e-6
                ):
                    reason = "insufficient_adjacent_duration_margin"
                elif left_bounds is None or right_bounds is None:
                    reason = "qualified_source_bounds_missing"
                elif (
                    left_source_out < left_bounds[0] - 1e-6
                    or left_source_out > left_bounds[1] + 1e-6
                    or right_source_in < right_bounds[0] - 1e-6
                    or right_source_in > right_bounds[1] + 1e-6
                ):
                    reason = "qualified_source_range_would_be_exceeded"
                elif not _collision_free_after_boundary_move(
                    mutable,
                    index,
                    left_source_out,
                    right_source_in,
                ):
                    reason = "same_source_shot_collision"
                else:
                    left["timeline_out"] = _round(aligned_cut)
                    left["source_out"] = _round(left_source_out)
                    right["timeline_in"] = _round(aligned_cut)
                    right["source_in"] = _round(right_source_in)
                    applied = True
                    reason = "snapped_to_reliable_music_node"
        after_durations = {
            "left": _round(float(left["timeline_out"]) - float(left["timeline_in"])),
            "right": _round(float(right["timeline_out"]) - float(right["timeline_in"])),
        }
        records.append(
            {
                "boundary_index": index + 1,
                "boundary_kind": boundary_kind,
                "original_cut_seconds": _round(original_cut),
                "candidate_music_nodes": [_candidate_summary(node) for node in nearby],
                "selected_music_node": (
                    _candidate_summary(selected) if selected is not None else None
                ),
                "aligned_cut_seconds": _round(aligned_cut if applied else original_cut),
                "offset_seconds": _round(delta if applied else 0.0),
                "applied": applied,
                "not_applied_reason": None if applied else reason,
                "adjacent_duration_before": before_durations,
                "adjacent_duration_after": after_durations,
                "left": {
                    "narration_unit_id": left_unit,
                    "visual_beat_id": left["beat_id"],
                    "clip_id": left["clip_id"],
                    "source_id": left["source_id"],
                    "qualified_shot_id": left["qualified_shot_id"],
                    "shot_id": left["shot_id"],
                },
                "right": {
                    "narration_unit_id": right_unit,
                    "visual_beat_id": right["beat_id"],
                    "clip_id": right["clip_id"],
                    "source_id": right["source_id"],
                    "qualified_shot_id": right["qualified_shot_id"],
                    "shot_id": right["shot_id"],
                },
            }
        )

    clips = tuple(MultiSourceTimelineClip.from_dict(value) for value in mutable)
    aligned = MultiSourceTimeline(
        project_id=base_timeline.project_id,
        corpus_fingerprint=base_timeline.corpus_fingerprint,
        narrative_beats_fingerprint=base_timeline.narrative_beats_fingerprint,
        routing_plan_fingerprint=base_timeline.routing_plan_fingerprint,
        candidate_pool_fingerprint=base_timeline.candidate_pool_fingerprint,
        assignment_fingerprint=base_timeline.assignment_fingerprint,
        clips=clips,
        duration=base_timeline.duration,
        source_ids_used=base_timeline.source_ids_used,
    )
    invariants = music_alignment_invariants(
        base_timeline,
        aligned,
        qualified_bounds=qualified_bounds,
        minimum_clip_duration=minimum_clip_duration,
        narration_unit_by_beat=narration_unit_by_beat,
    )
    status = "ok" if invariants["all_passed"] else "alignment_failed"
    if not invariants["all_passed"]:
        aligned = base_timeline
        for record in records:
            if record["applied"]:
                record["applied"] = False
                record["not_applied_reason"] = "global_invariant_failure"
                record["aligned_cut_seconds"] = record["original_cut_seconds"]
                record["offset_seconds"] = 0.0
        invariants = music_alignment_invariants(
            base_timeline,
            aligned,
            qualified_bounds=qualified_bounds,
            minimum_clip_duration=minimum_clip_duration,
            narration_unit_by_beat=narration_unit_by_beat,
        )
    applied_offsets = [abs(float(row["offset_seconds"])) for row in records if row["applied"]]
    input_fingerprint = music_cut_alignment_input_fingerprint(
        timing_map=timing_map,
        music_plan=music_plan,
        base_timeline=base_timeline,
        qualified_bounds=qualified_bounds,
        minimum_clip_duration=minimum_clip_duration,
        narration_unit_by_beat=narration_unit_by_beat,
        major_transition_beat_ids=major_transition_beat_ids,
        immutable_hashes=immutable_hashes,
        config=active_config,
    )
    if status == "ok" and analysis_status == "analysis_failed":
        status = "analysis_failed"
    elif status == "ok" and analysis_status == "low_confidence":
        status = "low_confidence"
    artifact: dict[str, Any] = {
        "schema_version": MUSIC_CUT_ALIGNMENT_SCHEMA_VERSION,
        "policy_version": MUSIC_CUT_ALIGNMENT_POLICY_VERSION,
        "input_fingerprint": input_fingerprint,
        "music_plan_fingerprint": music_plan.get("fingerprint"),
        "music_timing_map_fingerprint": timing_map.get("fingerprint"),
        "base_timeline_fingerprint": base_timeline.fingerprint,
        "aligned_timeline_fingerprint": aligned.fingerprint,
        "analysis_status": analysis_status,
        "status": status,
        "loop": loop,
        "alignment_parameters": active_config.to_dict(),
        "minimum_clip_duration": _round(minimum_clip_duration),
        "expanded_music_nodes": expanded_nodes,
        "loop_seams": loop_seams,
        "alignments": records,
        "metrics": {
            "cut_count": len(records),
            "applied_count": len(applied_offsets),
            "maximum_absolute_move_seconds": _round(max(applied_offsets, default=0.0)),
            "mean_absolute_move_seconds": _round(
                sum(applied_offsets) / len(applied_offsets) if applied_offsets else 0.0
            ),
        },
        "immutable_hashes": dict(immutable_hashes or {}),
        "invariant_checks": invariants,
        "aligned_timeline": aligned.to_dict(),
    }
    artifact["fingerprint"] = fingerprint(artifact)
    return aligned, artifact


def _valid_fingerprinted_artifact(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    declared = value.get("fingerprint")
    return isinstance(declared, str) and declared == fingerprint(
        {key: item for key, item in value.items() if key != "fingerprint"}
    )


def load_or_align_music_cuts(
    output_root: Path | str,
    base_timeline: MultiSourceTimeline,
    timing_map: Mapping[str, Any],
    music_plan: Mapping[str, Any],
    *,
    qualified_bounds: Mapping[str, tuple[float, float]],
    minimum_clip_duration: float,
    narration_unit_by_beat: Mapping[str, str],
    major_transition_beat_ids: Sequence[str] = (),
    immutable_hashes: Mapping[str, str] | None = None,
    resume: bool = True,
    config: MusicCutAlignmentConfig | None = None,
) -> tuple[MultiSourceTimeline, dict[str, Any]]:
    """Load a valid derived timeline or deterministically rebuild only this cache."""

    active_config = config or MusicCutAlignmentConfig()
    expected_input = music_cut_alignment_input_fingerprint(
        timing_map=timing_map,
        music_plan=music_plan,
        base_timeline=base_timeline,
        qualified_bounds=qualified_bounds,
        minimum_clip_duration=minimum_clip_duration,
        narration_unit_by_beat=narration_unit_by_beat,
        major_transition_beat_ids=major_transition_beat_ids,
        immutable_hashes=immutable_hashes,
        config=active_config,
    )
    path = Path(output_root).expanduser().resolve() / "music_cut_alignment.json"
    if resume and path.is_file():
        try:
            cached = load_json(path)
            if (
                _valid_fingerprinted_artifact(cached)
                and cached.get("schema_version") == MUSIC_CUT_ALIGNMENT_SCHEMA_VERSION
                and cached.get("policy_version") == MUSIC_CUT_ALIGNMENT_POLICY_VERSION
                and cached.get("input_fingerprint") == expected_input
                and isinstance(cached.get("aligned_timeline"), Mapping)
            ):
                aligned = MultiSourceTimeline.from_dict(cached["aligned_timeline"])
                invariants = music_alignment_invariants(
                    base_timeline,
                    aligned,
                    qualified_bounds=qualified_bounds,
                    minimum_clip_duration=minimum_clip_duration,
                    narration_unit_by_beat=narration_unit_by_beat,
                )
                if (
                    invariants["all_passed"]
                    and cached.get("aligned_timeline_fingerprint") == aligned.fingerprint
                    and cached.get("invariant_checks") == invariants
                ):
                    return aligned, dict(cached)
        except (OSError, TypeError, ValueError, KeyError):
            pass

    try:
        aligned, artifact = align_timeline_to_music(
            base_timeline,
            timing_map,
            music_plan,
            qualified_bounds=qualified_bounds,
            minimum_clip_duration=minimum_clip_duration,
            narration_unit_by_beat=narration_unit_by_beat,
            major_transition_beat_ids=major_transition_beat_ids,
            immutable_hashes=immutable_hashes,
            config=active_config,
        )
    except Exception as exc:
        aligned = base_timeline
        invariants = music_alignment_invariants(
            base_timeline,
            aligned,
            qualified_bounds=qualified_bounds,
            minimum_clip_duration=minimum_clip_duration,
            narration_unit_by_beat=narration_unit_by_beat,
        )
        artifact = {
            "schema_version": MUSIC_CUT_ALIGNMENT_SCHEMA_VERSION,
            "policy_version": MUSIC_CUT_ALIGNMENT_POLICY_VERSION,
            "input_fingerprint": expected_input,
            "music_plan_fingerprint": music_plan.get("fingerprint"),
            "music_timing_map_fingerprint": timing_map.get("fingerprint"),
            "base_timeline_fingerprint": base_timeline.fingerprint,
            "aligned_timeline_fingerprint": base_timeline.fingerprint,
            "analysis_status": timing_map.get("status"),
            "status": "alignment_failed",
            "loop": music_loop_spec(
                music_plan,
                timeline_duration=base_timeline.duration,
            ),
            "alignment_parameters": active_config.to_dict(),
            "minimum_clip_duration": _round(minimum_clip_duration),
            "expanded_music_nodes": [],
            "loop_seams": [],
            "alignments": [
                {
                    "boundary_index": index,
                    "original_cut_seconds": _round(left.timeline_out),
                    "aligned_cut_seconds": _round(left.timeline_out),
                    "offset_seconds": 0.0,
                    "applied": False,
                    "not_applied_reason": "alignment_failed",
                }
                for index, left in enumerate(base_timeline.clips[:-1], 1)
            ],
            "metrics": {
                "cut_count": max(0, len(base_timeline.clips) - 1),
                "applied_count": 0,
                "maximum_absolute_move_seconds": 0.0,
                "mean_absolute_move_seconds": 0.0,
            },
            "immutable_hashes": dict(immutable_hashes or {}),
            "invariant_checks": invariants,
            "failure": {
                "type": type(exc).__name__,
                "message": str(exc).strip()[:1000],
            },
            "aligned_timeline": base_timeline.to_dict(),
        }
        artifact["fingerprint"] = fingerprint(artifact)
    write_json_atomic(path, artifact)
    return aligned, artifact


def load_valid_music_cut_alignment(
    path: Path | str,
    *,
    expected_base_timeline: MultiSourceTimeline | None = None,
) -> tuple[MultiSourceTimeline, dict[str, Any]]:
    """Load a derived render timeline without treating it as assignment authority."""

    value = load_json(Path(path).expanduser().resolve())
    if not _valid_fingerprinted_artifact(value):
        raise ValueError("music cut alignment fingerprint mismatch")
    if value.get("schema_version") != MUSIC_CUT_ALIGNMENT_SCHEMA_VERSION:
        raise ValueError("music cut alignment schema version mismatch")
    if value.get("policy_version") != MUSIC_CUT_ALIGNMENT_POLICY_VERSION:
        raise ValueError("music cut alignment policy version mismatch")
    aligned_data = value.get("aligned_timeline")
    if not isinstance(aligned_data, Mapping):
        raise ValueError("music cut alignment lacks aligned timeline")
    aligned = MultiSourceTimeline.from_dict(aligned_data)
    if value.get("aligned_timeline_fingerprint") != aligned.fingerprint:
        raise ValueError("music cut alignment Timeline fingerprint mismatch")
    if (
        expected_base_timeline is not None
        and value.get("base_timeline_fingerprint") != expected_base_timeline.fingerprint
    ):
        raise ValueError("music cut alignment base Timeline fingerprint mismatch")
    return aligned, dict(value)
