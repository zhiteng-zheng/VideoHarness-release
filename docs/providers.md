# Model and service configuration

Use Python 3.11 and put FFmpeg and FFprobe on PATH. FFmpeg needs H.264
encoding, AAC and the libass subtitle filter. Install a font that covers
the requested subtitle language.

## Local CLIProxy

Run your own authenticated CLIProxy service on the same machine as
VideoHarness. The YAML read by the CLI needs these fields, together with
your provider's upstream configuration:

```yaml
host: "127.0.0.1"
port: 8317
api-keys:
  - "replace-with-your-local-inbound-key"
```

Set `CLIPROXY_CONFIG` to the path of that YAML, or pass
`--cliproxy-config /path/to/config.yaml`. The CLI connects to
`127.0.0.1:<port>/v1` and expects exactly one nonempty inbound API key
in the YAML. Configure and authorize the upstream model access in
CLIProxy separately.

| Model ID exposed by CLIProxy | Use in the current release |
|---|---|
| `gpt-6-astra` | Primary model ID requested by the writer, edit planner, render planner, and material feedback provider. The factual research controller also requests this ID when enabled. |
| `gpt-5.6-sol` | Default model ID for structured inference and visual understanding, and the fallback model for planning. |

Your served models must accept OpenAI-compatible Responses requests
and structured JSON output. The vision model must also accept images.
The `--cliproxy-model`, `--cliproxy-vlm-model`, `--cliproxy-routing-model`,
and `--cliproxy-retrieval-model` flags configure their respective model
routes. The writer and edit planner always request `gpt-6-astra`
first and use `gpt-5.6-sol` as the fallback.

You can also use the [TOML provider template](../configs/providers.example.toml)
with `--inference-provider auto --config-toml /path/to/config.toml`,
`LLM_API_KEY` and `VLM_API_KEY`. The configured service must respond
to the same planner model IDs. Keep your credentials outside the checkout.

## Footage, narration, and optional research

- **Source footage.** Pass one or more local clips via repeated
  `--source` arguments. For authorized YouTube acquisition, install
  Chromium with `python -m playwright install chromium` and pass
  `--youtube-search --youtube-download`.
- **Narration.** Set `MINIMAX_API_KEY` and use `--tts-backend minimax`.
  Set `--tts-model` and `--tts-voice` to choose the model and voice.
  Edge Neural TTS is available through `--tts-backend edge-neural`.
- **Transcription and timing.** Use `--asr-mode faster-whisper` with the
  worker and model below. English narration timing uses the local model
  even when source transcription uses another backend.
- **Factual research.** To enable the adaptive research decision, use
  `--realtime-research auto`. This branch needs the local CLIProxy YAML
  and its `gpt-6-astra` route. For the default Gen-Searcher backend, set
  `SERPER_API_KEY`. You can also set `JINA_API_KEY` for browsing.

## Local Whisper worker

Run from the checkout root:

```sh
python -m pip install --target auto_video/vendor/faster_whisper_1_2_1 faster-whisper==1.2.1
python -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-distil-whisper-large-v3', revision='c3058b475261292e64a0412df1d2681c06260fab', local_dir='auto_video/models/faster-distil-whisper-large-v3')"
export ASR_DEVICE=cpu
export ASR_COMPUTE_TYPE=int8
```

For CUDA, install compatible NVIDIA libraries and configure `ASR_DEVICE`
and `ASR_COMPUTE_TYPE` for the local hardware. The optional Foley worker
has its own dependency list in
[`requirements-foley.lock.txt`](../auto_video/multi_source/editing/requirements-foley.lock.txt).
