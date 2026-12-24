# Ask about a recording

Use `pmm-video` to find a moment in a video and check it against the original footage. Start with a short screen recording. Replace `recording.mp4` with its path.

## 1. Preview locally

From the repository root, use Python 3.11 or later on macOS or Linux.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install ./pmm-video
pmm-video build recording.mp4 --dry-run --json
```

Look for `"api_calls": 0`. The preview needs no key and writes no index. Check `services` for destinations and `pending` for the number of caption windows left to process. Summaries and speech recognition can add work.

No recording handy? [Try an 11 MB robot video](../demo/README.md#try-it).

## 2. Ask a question

Set `DEEPSEEK_API_KEY` in your environment or [choose a different service](#choose-a-model). **The next command can send data and incur charges.** Only use a recording you have permission to share.

```sh
pmm-video ask recording.mp4 "When did the error first appear? Check the frames." \
  --max-requests 60 --json
```

The first question builds any missing index. Ask another question about the same file to reuse it. Each question starts a fresh session, so name the event again. Add `--verbose` to follow the generated Python on stderr.

The 60-request cap includes indexing, answering and retries. A longer recording may need more. Set a spending limit with your provider if needed.

## 3. Check the answer

Read `answer` and `warnings`. In `references`, open the named `video` at the listed `sample_times` in seconds. These are the frames the model inspected. A text-only answer can have no visual references.

Use `build_usage` for indexing and `usage` for the question. To check a moment locally in Python, see [frame inspection](api.md#inspect-a-moment).

## What leaves the machine

The reader runs generated Python in a restricted interpreter. Your computer sends requests to the services shown in the preview.

| Operation | Data the selected service can receive |
| --- | --- |
| Dry run, local search and frame decoding | None |
| Indexing | Sampled frames, captions, subtitles and audio for transcription |
| Questions | Question, filenames, retrieved text and any frames selected for review |

Use `--no-asr` on both commands to skip transcription. Matching SRT or VTT subtitles still apply. Keep recordings, caches and verbose logs private.

## Choose a model

The default uses DeepSeek Flash and DeepSeek speech recognition. You can override each role separately in Python. For a working script, see the [custom model example](../examples/README.md#use-a-vision-server).

<details>
<summary>Route frames, text and audio to different services</summary>

| Role | Receives | Does |
| --- | --- | --- |
| `writer` | Frames, speech text and caption groups | Builds the index |
| `root` | Question, filenames, retrieved text and tool output | Writes Python and answers |
| `submodel` | Selected frames and instructions or a text task | Checks details |
| `asr` | Audio when subtitles are unavailable | Transcribes speech |

### Use your own vision server

Replace `local-vision` with your served model name. The server must support multiple images in a Chat Completions message. Both previews below stay local.

```python
from pmm_video import Model, PMM

vision = Model.compatible("http://127.0.0.1:8000/v1", "local-vision", vision=True)
local = PMM(provider=vision)
mixed = PMM(provider=vision, root=Model.deepseek())

for client in (local, mixed):
    print(client.preview("recording.mp4", asr=False)["services"])
```

Use `local.load("recording.mp4", asr=False)` to keep all model calls on that server. With `mixed`, DeepSeek receives text, including transcripts and descriptions of frames. Matching subtitles still apply.

- Pass the server’s own `api_key` if required. Custom endpoints receive only explicitly supplied credentials. Use HTTPS outside loopback.
- `Model.local` also requests zero temperature and `enable_thinking=False`. Use `Model.compatible` for standard parameters.
- To transcribe on the server, specify `transcription_model` if it supports audio. For local CUDA transcription, run `python -m pip install "./pmm-video[asr]"` and pass `asr=Model.whisper("/models/faster-whisper-large-v3")` to `PMM`. Supply the weights locally.

### Other endpoints

| Goal | Configuration |
| --- | --- |
| Official OpenAI Responses API | `OPENAI_API_KEY` and `PMM(provider="openai")` or `--provider openai` |
| Native SGLang reader | Install `./pmm-video[sglang]` and use `root=Model.sglang("http://127.0.0.1:30000", "/models/PMM-9B")` with a running server and local tokenizer |
| Paper evaluation | Install the separate [research package](serving.md#install) |

The transport ignores environment proxies. To use a trusted local HTTP CONNECT proxy, set it explicitly on a hosted model, for example `Model.openai(proxy="http://127.0.0.1:8080")`. Include a port and omit credentials and paths. Check `loopback_proxy` in the preview.

</details>

We tested macOS and Linux with DeepSeek and OpenAI-compatible endpoints. Native Windows and the official OpenAI API still need end-to-end validation.

For use with a coding assistant, follow the [PMM Video skill](../skills/pmm-video-memory/SKILL.md). Limit access to the files you intend to share.
