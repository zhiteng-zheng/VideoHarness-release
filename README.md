# VideoHarness

**Evidence-Constrained Video Editing with Agentic Search**

VideoHarness turns a brief and source footage into a narrated, subtitled
video. It writes the narration before selecting footage and assigns shots
against visual evidence and measured speech timings.

[Quick start](#quick-start) · [Synthetic example](examples/) ·
[Evaluation](evaluation/) · [Selected videos](https://github.com/zhiteng-zheng/VideoHarness-release/releases/tag/showcase-30) ·
[Citation](#citation)

```mermaid
flowchart LR
    brief["User brief"] --> route{"Research needed?"}
    route -->|Yes| research["Agentic fact research"]
    route -->|No| script["Narration and visual units"]
    research --> script
    script --> retrieve["Footage retrieval and visual verification"]
    script --> speech["Voice synthesis and speech timing"]
    retrieve --> assign["Global shot assignment"]
    speech --> assign
    assign --> render["Render and validate"]
    assign -->|Material gap| repair["Retrieve more footage or revise narration"]
    repair --> script
```

## Quick start

Use Python 3.11 with FFmpeg and FFprobe on PATH. Install the pinned
dependencies into an isolated environment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.synthetic_demo --output-dir runs/synthetic
```

The synthetic demo creates its own source footage and produces
`runs/synthetic/video/media_production/final.mp4`. For live planning,
vision and speech services, see [provider setup](docs/providers.md).

## Produce a video

For the first production run, prepare a local CLIProxy service exposing
`gpt-6-astra` and `gpt-5.6-sol`, one or more local source videos, a MiniMax
TTS key, and the local Whisper worker and model. Point `CLIPROXY_CONFIG`
to your own YAML and set `MINIMAX_API_KEY`. See
[production prerequisites](docs/providers.md) for model capabilities and setup.

```sh
python -m auto_video.multi_source.agent_cli run \
  --output-dir runs/coffee \
  --source /path/to/coffee-farm.mp4 --source /path/to/roastery.mp4 \
  --instruction "Explain how coffee goes from farm to cup." \
  --target-duration 200 --language en-US \
  --asr-mode faster-whisper --tts-backend minimax --realtime-research off
```

Pass `--realtime-research auto` to enable the fact-research decision.
YouTube acquisition, chapter transition cards and background music are
available as explicit CLI options. Inspect or resume with the same
output directory:

```sh
python -m auto_video.multi_source.agent_cli inspect --output-dir runs/coffee
python -m auto_video.multi_source.agent_cli resume --output-dir runs/coffee
```

## Evaluation

The [evaluation package](evaluation/) contains the 114-topic evaluation set,
task contracts, model-judge protocols and an offline table summarizer for
your evaluation outputs. It also includes the frozen Search ON/OFF and
component-ablation cohorts.

## Citation

Associated manuscript: *VideoHarness: Evidence-Constrained Video Editing
with Agentic Search*. Use [CITATION.cff](CITATION.cff) to cite the software.

## License

VideoHarness software uses [Apache-2.0](LICENSE). The factual research
adapter is based on the released Gen-Searcher web tools. See
[upstream attribution and licenses](auto_video/web_search/vendor/gen_searcher/)
and [NOTICE](NOTICE) for scope.
