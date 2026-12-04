<h1 align="center">
  Video Harness:<br>
  Evidence-Constrained Video Editing with Agentic Search
</h1>

<p align="center">
  <strong><a href="https://arxiv.org/abs/2611.39366">Paper</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="#selected-videos">Videos</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="#quick-start">Quick start</a></strong>
  &nbsp;·&nbsp;
  <strong><a href="evaluation/">Evaluation</a></strong>
</p>

<p align="center">
  <a href="docs/teaser.pdf">
    <img src="docs/teaser.png" width="760" alt="Video Harness teaser showing the Panama Canal example">
  </a>
</p>

Video Harness researches a topic when additional evidence helps, then writes
the narration before selecting footage. It assigns shots jointly using visual
evidence, measured speech timing, and footage-use constraints.

## Selected videos

| Video | Duration |
| --- | ---: |
| [How Microchips Are Made](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/01_How_Microchips_Are_Made.mp4) | 3:50 |
| [Why AI Is Straining Data-Center Power Supplies](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/02_Why_AI_Is_Straining_Data_Center_Power_Supplies.mp4) | 3:42 |
| [Replacing a Bicycle Chain, Step by Step](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/04_Replacing_a_Bicycle_Chain_Step_by_Step.mp4) | 3:16 |

<details>
<summary>27 more selected videos</summary>

| Video | Duration |
| --- | ---: |
| [Three Days in New York City](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/03_Three_Days_in_New_York_City.mp4) | 2:53 |
| [What Does VAR Actually Do at the World Cup?](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/05_What_Does_VAR_Actually_Do_at_the_World_Cup.mp4) | 3:36 |
| [Comparing Video Game Genres](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/06_Comparing_Video_Game_Genres.mp4) | 3:24 |
| [How Mountains Sustain Downstream Water Supplies](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/07_How_Mountains_Sustain_Downstream_Water_Supplies.mp4) | 2:59 |
| [How the Netherlands Protects Low-Lying Land from Flooding](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/08_How_the_Netherlands_Protects_Low_Lying_Land_from_Flooding.mp4) | 3:24 |
| [How Instant Noodles Became a Global Food](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/09_How_Instant_Noodles_Became_a_Global_Food.mp4) | 3:34 |
| [A Guide to Dressing for Winter Travel](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/10_A_Guide_to_Dressing_for_Winter_Travel.mp4) | 3:15 |
| [Why Are Humans Returning to the Moon?](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/11_Why_Are_Humans_Returning_to_the_Moon.mp4) | 3:23 |
| [Coffee: From Farm to Cup](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/12_Coffee_From_Farm_to_Cup.mp4) | 3:38 |
| [How Printing Transformed the Spread of Knowledge](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/13_How_Printing_Transformed_the_Spread_of_Knowledge.mp4) | 3:31 |
| [How Libraries Preserve and Organize Knowledge](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/14_How_Libraries_Preserve_and_Organize_Knowledge.mp4) | 3:39 |
| [Why Classic Film Posters Are Instantly Recognizable](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/15_Why_Classic_Film_Posters_Are_Instantly_Recognizable.mp4) | 3:22 |
| [The Titanic: Historical Facts and Movie Portrayals](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/16_The_Titanic_Historical_Facts_and_Movie_Portrayals.mp4) | 3:35 |
| [Comparing Climate Across Asia](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/17_Comparing_Climate_Across_Asia.mp4) | 3:39 |
| [Why Global Supply Chains Develop Bottlenecks](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/18_Why_Global_Supply_Chains_Develop_Bottlenecks.mp4) | 3:43 |
| [E-Waste: Collection, Sorting, Dismantling, and Metal Recovery](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/19_E_Waste_Collection_Sorting_Dismantling_and_Metal_Recovery.mp4) | 3:32 |
| [How the Internet Became Everyday Infrastructure](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/20_How_the_Internet_Became_Everyday_Infrastructure.mp4) | 3:54 |
| [How Super Mario Teaches Players Through Play](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/21_How_Super_Mario_Teaches_Players_Through_Play.mp4) | 3:16 |
| [Conventional and Renewable Energy: Trade-Offs and Choices](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/22_Conventional_and_Renewable_Energy_Trade_Offs_and_Choices.mp4) | 3:48 |
| [Why Advanced Chips Depend on ASML](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/23_Why_Advanced_Chips_Depend_on_ASML.mp4) | 3:40 |
| [Five Competitive Video Games](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/24_Five_Competitive_Video_Games.mp4) | 2:47 |
| [Five Chinese Foods to Try](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/25_Five_Chinese_Foods_to_Try.mp4) | 3:09 |
| [Why Lithium Prices Boom and Bust](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/26_Why_Lithium_Prices_Boom_and_Bust.mp4) | 3:42 |
| [Why Drought Causes Shipping Delays at the Panama Canal](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/27_Why_Drought_Causes_Shipping_Delays_at_the_Panama_Canal.mp4) | 3:29 |
| [Badminton Tactics](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/28_Badminton_Tactics.mp4) | 3:14 |
| [How Rocket Launches Work](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/29_How_Rocket_Launches_Work.mp4) | 3:17 |
| [Why Vaccines Eradicated Smallpox but Not Every Infectious Disease](https://github.com/zhiteng-zheng/VideoHarness-release/releases/download/showcase-30/30_Why_Vaccines_Eradicated_Smallpox_but_Not_Every_Infectious_Disease.mp4) | 4:06 |

</details>

**[See all 30 original videos](https://github.com/zhiteng-zheng/VideoHarness-release/releases/tag/showcase-30)**

## Quick start

Install **Python 3.11**, **FFmpeg**, and **FFprobe**. Run the offline example from a clone
of this repository.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m examples.synthetic_demo --output-dir runs/synthetic
```

> The [synthetic example](examples/) renders
> `runs/synthetic/video/media_production/final.mp4` from generated inputs.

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

## License

The original VideoHarness code is licensed under [MIT](LICENSE). The factual
research adapter incorporates the released Gen-Searcher web tools. See [upstream attribution and licenses](auto_video/web_search/vendor/gen_searcher/)
and [NOTICE](NOTICE).
