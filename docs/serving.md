# Run the PMM research models

Use `pmm` for multiple-choice evaluation with PMM-9B or PMM-4B. For HippoVlog, start the reader and visual submodel, then follow the [evaluation walkthrough](../examples/hippovlog/README.md). You need the writer only when building new memory.

## Install

Run these commands from the repository root in a dedicated environment. The paper used Linux with `decord`. On macOS, use Python 3.11 for `eva-decord`.

```sh
python -m pip install .
```

For speech recognition on CUDA, run `python -m pip install ".[asr]"`. To install directly from Git, use `python -m pip install "pmm @ git+https://github.com/Shadow-Weave/PMM.git"`.

**Isolation matters.** The research worker runs generated Python with your permissions, including imports and file access. Use a separate account or container. Keep the submodel local and the worker off public networks.

Use separate environments for SGLang and vLLM. Allocate GPUs for each service and keep `PMM_MODEL_DIR` set in the evaluation shell.

## Reader

Download the weights with the Hugging Face CLI. Set `PMM_MODEL_DIR` in both the reader and evaluation shells. The client needs the local tokenizer.

```sh
hf download Shadow-Weave/PMM-9B --local-dir PMM-9B
export PMM_MODEL_DIR="$PWD/PMM-9B"
```

The research CLI sends token IDs to SGLang’s native `/generate` endpoint on port 30000. Its question budget is 65,536 tokens.

```sh
python -m pip install "sglang==0.5.22"
python -m sglang.launch_server \
  --model-path "$PMM_MODEL_DIR" \
  --served-model-name Qwen/Qwen3.5-9B \
  --tensor-parallel-size 1 \
  --context-length 65538 \
  --max-running-requests 16 \
  --mem-fraction-static 0.7 \
  --port 30000
```

For PMM-4B, use the local PMM-4B directory for `PMM_MODEL_DIR` and PMM's `--root-model` option, and set `--served-model-name Qwen/Qwen3.5-4B` to label the service.

## Visual submodel

Use an OpenAI-compatible vision server on port 8000. The paper used vLLM with a 32,768-token limit. See the [context length clarification](https://github.com/Shadow-Weave/PMM/issues/2#issuecomment-7762801414).

```sh
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b \
  --tensor-parallel-size 1 \
  --max-model-len 32768 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.8 \
  --port 8000
```

## Memory writer

For [new videos](#build-memory), serve the default writer on port 8001.

```sh
vllm serve Qwen/Qwen3.8-27B --port 8001
```

## Build memory

For your own videos, start the [writer](#memory-writer) and put one video per line in `videos.jsonl`. Use paths relative to the manifest and replace `1800` with the end time in seconds.

```json
{"video_id": "my_video", "clips": [{"path": "my_video.mp4", "t0": 0, "t1": 1800}], "profile": "general"}
```

```sh
pmm build-memory --videos videos.jsonl --out memory --writer-url http://127.0.0.1:8001 --no-asr
```

Use `egocentric` for first-person footage. Omit `--no-asr` with Distil-Whisper installed to add speech.

## Ask a question

Each video uses a context file and a clip table in the memory directory.

```
memory/
├── contexts/<video_id>.json         captions and transcripts
├── contexts/<video_id>.clips.json   [{"path": "<file under the videos dir>", "t0": 0.0, "t1": 600.0}, ...]
└── videos/                          video files (or pass --videos-dir)
```

```sh
pmm ask --memory-dir memory --video-id my_video \
  --question "What does the person cook first?" \
  --option A=Pasta --option B=Rice --option C=Soup --option D=Eggs \
  --root-url http://127.0.0.1:30000 --root-model "$PMM_MODEL_DIR" \
  --submodel-url http://127.0.0.1:8000 \
  --trace-dir trace/
```

`--query-time S` hides all memory and video after second `S`. `--trace-dir` saves the full trajectory.

## Evaluate your own questions

Create `questions.jsonl` with one question per line. The optional `query_time` sets a cutoff in seconds.

```json
{"qid":"q1","video_id":"my_video","question":"What does the person cook first?","options":{"A":"Pasta","B":"Rice","C":"Soup","D":"Eggs"},"answer":"B"}
```

```sh
pmm eval --questions questions.jsonl --memory-dir memory --out runs/my_eval \
  --root-url http://127.0.0.1:30000 --root-model "$PMM_MODEL_DIR" \
  --submodel-url http://127.0.0.1:8000
```

Read `runs/my_eval/summary.json` and check the denominator. The evaluator excludes questions with unreadable videos and counts `over_budget` as incorrect. It retries connection errors up to three times. Repeat the command to resume with unchanged settings, models and questions.
