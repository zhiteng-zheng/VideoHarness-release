# Synthetic end-to-end example

The available demo uses FFmpeg-generated moving test patterns, a fixed
prompt and deterministic mock model services. It exercises source analysis,
planning, narration timing, candidate handling, shot assignment, subtitling,
rendering and output validation without an account or a network call.
Its audio is a synthetic timing signal.

From the checkout root, with the dependencies and FFmpeg installed:

```sh
python -m examples.synthetic_demo --output-dir runs/synthetic
```

Use a new output directory. The expected result is an H.264/AAC MP4 at
`runs/synthetic/video/media_production/final.mp4`. Run artifacts are
generated locally. The example inputs, labels and decisions are synthetic
fixtures created by the example code.

To generate only the source clips for a live-provider test, run:

```sh
python -m examples.synthetic_demo --inputs-only --output-dir runs/pattern-inputs
```

Then follow the [provider setup](../docs/providers.md) and substitute the
generated clips into the [production command](../README.md#produce-a-video).
