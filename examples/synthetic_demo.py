"""Generate inputs and exercise the autonomous pipeline offline."""

import argparse
from pathlib import Path
import shutil
import subprocess

from auto_video.multi_source.autonomous.pipeline import (
    AutonomousMultiSourceAgent,
    create_autonomous_request,
)
from examples.synthetic_backends import _fixture_providers


PROMPT = "Create one coherent evidence-led comparison."


def _generate_four_scene_video(
    ffmpeg: Path,
    output: Path,
    *,
    variant: int,
    scene_duration: float = 10.0,
    cycles: int = 1,
) -> None:
    command = [str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y"]
    patterns = ("testsrc2", "testsrc", "smptebars", "rgbtestsrc") * cycles
    for pattern in patterns:
        command.extend(
            [
                "-f", "lavfi", "-i",
                f"{pattern}=size=160x90:rate=24:duration={scene_duration:g}",
            ]
        )
    filters = []
    labels = []
    for index, _ in enumerate(patterns):
        transform = "negate," if (variant + index // 4) % 2 else ""
        # smptebars/rgbtestsrc are otherwise static for an entire 10-second
        # fixture scene. Animate hue continuously so this editorial E2E tests
        # the production motion gate with moving footage instead of title cards.
        filters.append(
            f"[{index}:v]{transform}hue=H=2*PI*t,format=yuv420p[v{index}]"
        )
        labels.append(f"[v{index}]")
    filters.append("".join(labels) + f"concat=n={len(patterns)}:v=1:a=0[vout]")
    command.extend(
        [
            "-filter_complex", ";".join(filters),
            "-map", "[vout]", "-c:v", "libx264", "-preset", "ultrafast",
            "-pix_fmt", "yuv420p", str(output),
        ]
    )
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--inputs-only", action="store_true")
    args = parser.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if ffmpeg is None or ffprobe is None:
        parser.error("FFmpeg and FFprobe must be available on PATH.")
    root = args.output_dir.resolve()
    root.mkdir(parents=True)
    inputs = [root / "pattern-a.mp4", root / "pattern-b.mp4"]
    for index, path in enumerate(inputs):
        _generate_four_scene_video(Path(ffmpeg), path, variant=index)
    if args.inputs_only:
        return

    request = create_autonomous_request(
        inputs,
        instruction=PROMPT,
        target_duration=60.0,
        language="zh-CN",
        style="fixture technical documentary",
        mode="fixture",
    )
    output = root / "video"
    agent = AutonomousMultiSourceAgent(
        request,
        output,
        providers=_fixture_providers(),
        ffmpeg_path=Path(ffmpeg),
        ffprobe_path=Path(ffprobe),
        render_config={"width": 160, "height": 90, "fps": 24.0},
    )
    result = agent.run()
    gates = ("technical_gate_passed", "semantic_gate_passed", "agent_gate_passed")
    if not all(result.get(gate) for gate in gates):
        raise RuntimeError("The synthetic case did not pass all validation gates.")
    final = output / "media_production" / "final.mp4"
    subprocess.run(
        [ffmpeg, "-v", "error", "-xerror", "-i", str(final),
         "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"],
        check=True,
    )
    print(final)


if __name__ == "__main__":
    main()
