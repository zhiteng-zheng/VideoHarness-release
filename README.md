# Video Harness: Evidence-Constrained Video Editing with Agentic Search

**Zhiteng Zheng · Xiangyu Yue**

[Paper](https://arxiv.org/abs/2611.39366) · [Videos](#selected-videos) · [Quick start](#quick-start) · [Evaluation](evaluation/)

Video Harness researches a topic when additional evidence helps, then writes
the narration before selecting footage. It assigns shots jointly using visual
evidence, measured speech timing, and footage-use constraints.

## Selected videos

| Video | Duration |
| --- | ---: |
| [How Microchips Are Made](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/01_How_Microchips_Are_Made.mp4) | 3:50 |
| [Why AI Is Straining Data-Center Power Supplies](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/02_Why_AI_Is_Straining_Data_Center_Power_Supplies.mp4) | 3:42 |
| [Replacing a Bicycle Chain, Step by Step](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/04_Replacing_a_Bicycle_Chain_Step_by_Step.mp4) | 3:16 |

[See all 30 original videos](https://github.com/zhiteng-zheng/VideoHarness-release/releases/tag/showcase-30)

## How it works

```mermaid
flowchart LR
    brief["User brief"] --> route{"Research needed?"}
    route -->|Yes| research["Agentic fact research"]
    route -->|No| script["Narration and visual units"]
    research --> script
    script --> footage["Footage retrieval and verification"]
    script --> timing["Voice synthesis and speech timing"]
    footage --> assign["Global shot assignment"]
    timing --> assign
    assign -->|Feasible edit| render["Render and validate"]
    assign -->|Material gap| repair{"Targeted repair"}
    repair -->|Retrieve footage| footage
    repair -->|Revise narration| script
```

## Quick start

Install Python 3.11, FFmpeg, and FFprobe. Run the offline example from a clone
of this repository.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.synthetic_demo --output-dir runs/synthetic
```

The [synthetic example](examples/) renders
`runs/synthetic/video/media_production/final.mp4` from generated inputs.

## Produce a video

Follow the [provider setup](docs/providers.md) to configure your local CLIProxy
with `gpt-6-astra` and `gpt-5.6-sol`, set `CLIPROXY_CONFIG` and
`MINIMAX_API_KEY`, and install the local Whisper worker and model. Provide one
or more source clips with `--source`.

```sh
python -m auto_video.multi_source.agent_cli run \
  --output-dir runs/coffee \
  --source /path/to/coffee-farm.mp4 --source /path/to/roastery.mp4 \
  --instruction "Explain how coffee goes from farm to cup." \
  --target-duration 200 --language en-US \
  --asr-mode faster-whisper --tts-backend minimax --realtime-research off
```

Set `SERPER_API_KEY` and use `--realtime-research auto` for adaptive
research. Use the same output directory to inspect or resume a run.

```sh
python -m auto_video.multi_source.agent_cli inspect --output-dir runs/coffee
python -m auto_video.multi_source.agent_cli resume --output-dir runs/coffee
```

## Evaluation

The [evaluation package](evaluation/) provides the 114-topic evaluation set,
task contracts, judging prompts, and frozen Search ON/OFF and component-ablation
cohorts. The summarizer builds tables from your evaluation CSVs.

## Citation

```bibtex
@misc{zheng2026videoharness,
  title         = {{Video Harness}: Evidence-Constrained Video Editing with Agentic Search},
  author        = {Zhiteng Zheng and Xiangyu Yue},
  year          = {2026},
  eprint        = {2611.39366},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.39366}
}
```

## License

[Apache-2.0](LICENSE). The factual research adapter incorporates the released
Gen-Searcher web tools. See [upstream attribution and licenses](auto_video/web_search/vendor/gen_searcher/)
and [NOTICE](NOTICE).
