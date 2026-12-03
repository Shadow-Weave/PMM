<h1 align="center">Programmatic Multimodal Memory:<br>Learning to Read Long Videos with Code</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41408"><img src="https://img.shields.io/badge/arXiv-2611.41408-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://shadow-weave.github.io/PMM/"><img src="https://img.shields.io/badge/Project-Page-2e8b57" alt="Project page"></a>
  <a href="https://huggingface.co/Shadow-Weave/PMM-9B"><img src="https://img.shields.io/badge/Model-PMM--9B-ffcc4d?logo=huggingface&logoColor=black" alt="PMM-9B"></a>
  <a href="https://huggingface.co/Shadow-Weave/PMM-4B"><img src="https://img.shields.io/badge/Model-PMM--4B-ffcc4d?logo=huggingface&logoColor=black" alt="PMM-4B"></a>
  <a href="https://huggingface.co/datasets/Shadow-Weave/PMM-Memory"><img src="https://img.shields.io/badge/Data-PMM--Memory-ffcc4d?logo=huggingface&logoColor=black" alt="PMM-Memory"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License"></a>
</p>

**PMM** answers questions about long videos by reading their memory with code. Existing memory systems decide what to keep when they write the memory, so evidence that a later question needs can be merged away. PMM keeps a caption for every time window and decides what matters when it reads: a trained Root model writes Python to search the memory and looks at raw frames only when the captions are not enough.

<p align="center">
  <img src="assets/teaser.png" width="560" alt="Deciding what matters at write time vs. read time">
</p>

## How it works

<p align="center">
  <img src="assets/method.png" width="100%" alt="PMM overview">
</p>

- **Temporal memory (a).** A memory writer captions the video every 10 s, then summarises the captions into 30 s, 3 min, 10 min and 1 h layers. Speech transcripts are added when the video has audio.
- **Reading with code (b).** The Root (PMM-9B or PMM-4B) works in a Python REPL. It searches the memory in `context`, calls `see` to let a vision-language submodel look at frames from a time range, and calls `ask` (`llm_query` in the code) to hand a sub-question to the submodel. It ends by setting an answer.

This repository contains the inference code, the memory builder, and the HippoVlog evaluation example. The training code will be released later.

## Results

Accuracy (%) on two personal-memory benchmarks (EgoLifeQA, HippoVlog) and three long-video benchmarks, from the main table of the paper. **Bold** and <ins>underlined</ins> mark the best and second-best result in each column.

| Method | EgoLifeQA | HippoVlog | MLVU | LongVideoBench | VideoMME Long | Avg. |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| ***Proprietary&nbsp;VLMs*** | | | | | | |
| GPT-5\* | 48.6 | 75.7 | <ins>77.7</ins> | 72.6 | <ins>74.3</ins> | 69.78 |
| Gemini&nbsp;2.5&nbsp;Pro\* | 46.4 | 72.0 | **81.5** | **76.8** | 55.7 | 66.48 |
| ***Open-source&nbsp;VLMs*** | | | | | | |
| Qwen3-VL-8B | 35.0 | 68.0 | 47.3 | 53.8 | 59.0 | 52.62 |
| Qwen3.5-9B | 22.8 | 65.8 | 46.5 | 50.2 | 48.2 | 46.70 |
| Qwen2.5-VL-7B | 30.6 | 61.9 | 35.7 | 44.4 | 51.4 | 44.80 |
| InternVL3.5-8B | 32.0 | 72.1 | 47.6 | 57.7 | 53.1 | 52.50 |
| ***Training-free&nbsp;agents*** | | | | | | |
| WorldMM | 44.0 | 46.3 | 28.7 | 28.7 | 46.3 | 38.80 |
| HippoMM | 32.4 | 75.7 | 42.3 | 53.0 | 44.7 | 49.62 |
| DVD | 55.4 | 75.8 | 60.4 | 63.6 | 62.9 | 63.62 |
| VideoLucy | 53.4 | 75.8 | 47.4 | 59.6 | 63.2 | 59.88 |
| VideoTree | 39.6 | 73.6 | 51.9 | 53.5 | 61.8 | 56.08 |
| ***Trained&nbsp;agents*** | | | | | | |
| Ego-R1 | 53.0\* | 58.8\* | 43.0 | 34.5 | 64.9\* | 50.84 |
| M3-Agent | 53.5\* | 65.5\* | 43.4 | 49.9 | 61.8\* | 54.82 |
| LongVideo-R1 | 34.2 | 67.7 | 56.0 | 58.0 | 57.3 | 54.64 |
| Video-MTR | 31.4 | 59.8 | 47.8 | 57.1 | 51.3 | 49.48 |
| VideoExplorer | 30.6 | 63.1 | 49.5 | 56.1 | 42.7 | 48.40 |
| ***PMM&nbsp;(ours)*** | | | | | | |
| PMM-9B&nbsp;(zero-shot) | 49.6 | 74.9 | 54.5 | 65.8 | 58.3 | 60.62 |
| PMM-9B&nbsp;(SFT) | 64.6 | 78.1 | 63.4 | 71.9 | 66.2 | 68.84 |
| **PMM-9B&nbsp;(SFT+RL)** | <ins>68.4</ins> | <ins>80.8</ins> | 68.6 | 75.1 | 70.6 | <ins>72.70</ins> |
| PMM-DeepSeek | **73.2** | **81.5** | 72.6 | <ins>75.8</ins> | **76.0** | **75.82** |

- HippoVlog uses the 960 questions of the 24 videos that are still available (the official release has 25 videos and 1,000 questions). MLVU reports M-Avg on the test set. On VideoMME Long, PMM builds its memory without speech transcripts.
- \* Results reported in WorldMM, Molmo2, or the original papers. All other results were evaluated by us.
- PMM-9B (zero-shot) is Qwen3.5-9B used as the Root without training. PMM-DeepSeek uses DeepSeek as the Root and is not part of this release.

## Install

Python 3.11 or later. On macOS, use Python 3.11: the video decoder (`eva-decord`) has no macOS wheels for newer versions.

```sh
pip install "pmm @ git+https://github.com/Shadow-Weave/PMM.git"
# speech transcripts for build-memory:
pip install "pmm[asr] @ git+https://github.com/Shadow-Weave/PMM.git"
```

PMM reads video frames with `decord` (Linux) or `eva-decord` (macOS). The paper results were produced on Linux.

## Serve the models

PMM talks to two local servers:

- **Root**: PMM-9B or PMM-4B, served by SGLang. PMM sends token IDs to the native `/generate` endpoint, so the Root must be served by SGLang.
- **Submodel**: Qwen3-VL-8B-Instruct, served by any OpenAI-compatible server. The paper used vLLM.

Download the Root weights to a local directory first. SGLang serves the model from this directory. PMM also reads the tokenizer and chat template from it, and does not download them: `--root-model` must be this local directory, not a Hugging Face repository ID.

```sh
hf download Shadow-Weave/PMM-9B --local-dir PMM-9B
export PMM_MODEL_DIR=$PWD/PMM-9B
```

[docs/serving.md](docs/serving.md) has the exact commands and flags used in the paper: the Root on port 30000, the submodel on port 8000, and the memory writer (only for `build-memory`) on port 8001. Each question has a budget of 65,536 tokens over all turns, and the Root runs with `--context-length 65538` to fit it. A question that would exceed the budget stops with the terminal `over_budget` and is scored as wrong.

## Ask a question

A memory directory has one context file and one clip table per video:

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

## Build memory for your own videos

```sh
pmm build-memory --videos videos.jsonl --out memory --writer-url http://127.0.0.1:8001
```

Each line of `videos.jsonl` describes one video:

```json
{"video_id": "my_video", "clips": [{"path": "my_video.mp4", "t0": 0, "t1": 1800}], "profile": "general"}
```

Clip paths are relative to the `videos.jsonl` file. `profile` is `general` or `egocentric` and selects the caption prompts. The builder writes 10 s captions from frames (and transcripts), then summarises them into 30 s, 3 min, 10 min and 1 h layers. The default writer is Qwen3.8-27B, and transcripts come from distil-whisper (`pip install "pmm[asr]"`; pass `--no-asr` to skip them).

The memories in the paper were built with the WorldMM pipeline and GPT-5-mini as the writer. Memory built with the default writer is different, so accuracy on it will differ from the paper. To reproduce the paper numbers, use the released memory.

## Reproduce HippoVlog

See [examples/hippovlog/README.md](examples/hippovlog/README.md). The example downloads the official annotations and the released memory, links your copy of the official videos, and runs `pmm eval` with the paper settings.

## Evaluate your own questions

```sh
pmm eval --questions questions.jsonl --memory-dir memory --out runs/my_eval \
  --root-url http://127.0.0.1:30000 --root-model "$PMM_MODEL_DIR" \
  --submodel-url http://127.0.0.1:8000
```

Each line of `questions.jsonl` is `{"qid", "video_id", "question", "options": {"A": ...}, "answer", "query_time"?}`. Questions whose videos are not readable are left out of the score. Running the same command again resumes the run; PMM refuses to resume if the model, settings or questions have changed. A question that fails because of a connection error is retried up to three times. The result is in `runs/my_eval/summary.json`.

## Security

The Root's code runs in a separate Python process with your user permissions. This process is not a sandbox: the code can read and write files and import modules. PMM removes environment variables whose names contain `KEY`, `TOKEN`, `SECRET`, `PASSWORD` or `AUTH` before it starts the process, and the submodel endpoint must be on the local machine. Run PMM in a container or under a separate user if this matters for your setup.

## License

Apache-2.0. See [LICENSE](LICENSE). Some files come from other projects under their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{shang2026pmm,
  title   = {Programmatic Multimodal Memory: Learning to Read Long Videos with Code},
  author  = {Shang, Xuanming and Han, Yuhang and Shu, Yan and Liu, Dingning and Ding, Li and Qiang, Tao and Shao, Zhiqi and Yang, Zequn and Wang, Yanfeng},
  journal = {arXiv preprint arXiv:2611.41408},
  year    = {2026}
}
```
