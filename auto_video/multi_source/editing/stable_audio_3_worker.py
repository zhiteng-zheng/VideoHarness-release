from __future__ import annotations

"""Isolated Stable Audio 3 Small-SFX inference worker.

This module intentionally has no imports from the storyline runtime.  It is
executed by the interpreter named by ``FOLEY_PYTHON`` so the model's torch and
Stable Audio 3 dependency set stays outside the production environment.
"""

import argparse
import json
import math
from pathlib import Path
import time


MODEL_ALIASES = {
    "small-sfx": "small-sfx",
    "stabilityai/stable-audio-3-small-sfx": "small-sfx",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="small-sfx", choices=tuple(MODEL_ALIASES))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prompt")
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output")
    parser.add_argument("--check", action="store_true")
    return parser


def _load_dependencies():
    import soundfile as sf  # type: ignore[import-not-found]
    import torch  # type: ignore[import-not-found]
    import torchaudio  # type: ignore[import-not-found]
    from stable_audio_3 import StableAudioModel  # type: ignore[import-not-found]

    return sf, torch, torchaudio, StableAudioModel


def main() -> int:
    args = _parser().parse_args()
    sf, torch, torchaudio, StableAudioModel = _load_dependencies()
    if args.check:
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("FOLEY_DEVICE requests CUDA but CUDA is unavailable")
        print(
            "FOLEY_WORKER_RESULT="
            + json.dumps(
                {
                    "status": "available",
                    "torch_version": torch.__version__,
                    "torchaudio_version": torchaudio.__version__,
                    "cuda_available": bool(torch.cuda.is_available()),
                    "cuda_runtime": torch.version.cuda,
                    "device": (
                        torch.cuda.get_device_name(torch.device(args.device))
                        if args.device.startswith("cuda") and torch.cuda.is_available()
                        else str(args.device)
                    ),
                },
                sort_keys=True,
            )
        )
        return 0
    if not args.prompt or args.duration is None or not args.output:
        raise ValueError("prompt, duration, and output are required")
    if not math.isfinite(args.duration) or not 0.1 <= args.duration <= 30.0:
        raise ValueError("duration must be in [0.1, 30.0] seconds")

    model_name = MODEL_ALIASES[args.model]
    device = str(args.device)
    load_started = time.perf_counter()
    model = StableAudioModel.from_pretrained(
        model_name,
        device=device,
        model_half=device.startswith("cuda"),
    )
    load_seconds = time.perf_counter() - load_started
    sample_rate = int(model.model.sample_rate)
    if sample_rate != 44100:
        raise RuntimeError(
            f"Stable Audio 3 Small-SFX returned unsupported sample rate {sample_rate}"
        )

    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    generation_started = time.perf_counter()
    output = model.generate(
        prompt=args.prompt,
        negative_prompt="speech, dialogue, voice, vocals, singing, song, melody, music",
        duration=float(args.duration),
        steps=8,
        cfg_scale=1.0,
        sampler_type="pingpong",
        seed=int(args.seed),
        sigma_max=1.0,
        apg_scale=1.0,
        duration_padding_sec=6.0,
    )
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)
    generation_seconds = time.perf_counter() - generation_started
    if output.ndim != 3 or output.shape[0] != 1:
        raise RuntimeError(f"unexpected Stable Audio output shape: {tuple(output.shape)}")
    waveform = output[0].to(torch.float32)
    waveform = waveform[:, : max(1, round(args.duration * sample_rate))]
    peak = torch.max(torch.abs(waveform)).clamp(min=1e-9)
    waveform = waveform.div(peak).mul(0.95).clamp(-0.95, 0.95).cpu().numpy().T
    destination = Path(args.output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(destination, waveform, sample_rate, subtype="PCM_16")
    metrics = {
        "status": "generated",
        "model": model_name,
        "device": (
            torch.cuda.get_device_name(torch.device(device))
            if device.startswith("cuda")
            else device
        ),
        "cuda_used": bool(device.startswith("cuda") and torch.cuda.is_available()),
        "cuda_runtime": torch.version.cuda,
        "torch_version": torch.__version__,
        "torchaudio_version": torchaudio.__version__,
        "sample_rate": sample_rate,
        "duration_seconds": round(float(args.duration), 6),
        "load_seconds": round(load_seconds, 3),
        "generation_seconds": round(generation_seconds, 3),
        "cuda_peak_allocated_mib": (
            round(torch.cuda.max_memory_allocated(device) / 1024**2, 1)
            if device.startswith("cuda")
            else None
        ),
        "cuda_peak_reserved_mib": (
            round(torch.cuda.max_memory_reserved(device) / 1024**2, 1)
            if device.startswith("cuda")
            else None
        ),
    }
    print("FOLEY_WORKER_RESULT=" + json.dumps(metrics, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
