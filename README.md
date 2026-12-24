<p align="center">
  <img src="assets/pmm.webp" width="100%" alt="PMM — Read long videos with code. A filmstrip highlights the frame where a red kayak appears.">
</p>

<p align="center">
  <strong>Programmatic Multimodal Memory: Learning to Read Long Videos with Code</strong>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41408"><img src="https://img.shields.io/badge/arXiv-2611.41408-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://shadow-weave.github.io/PMM/"><img src="https://img.shields.io/badge/Project-Page-2e8b57" alt="Project page"></a>
  <a href="https://huggingface.co/Shadow-Weave/PMM-9B"><img src="https://img.shields.io/badge/Model-PMM--9B-ffcc4d?logo=huggingface&logoColor=black" alt="PMM-9B"></a>
  <a href="https://huggingface.co/Shadow-Weave/PMM-4B"><img src="https://img.shields.io/badge/Model-PMM--4B-ffcc4d?logo=huggingface&logoColor=black" alt="PMM-4B"></a>
  <a href="https://huggingface.co/datasets/Shadow-Weave/PMM-Memory"><img src="https://img.shields.io/badge/Data-PMM--Memory-ffcc4d?logo=huggingface&logoColor=black" alt="PMM-Memory"></a>
  <br>
  <a href="https://pypi.org/project/pmm-video/"><img src="https://img.shields.io/pypi/v/pmm-video?label=PyPI&amp;logo=pypi&amp;logoColor=white" alt="pmm-video on PyPI"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License"></a>
  <a href="https://paperswithcode.co/api/v1/papers/2611.41408/leaderboard-badge-link?eval=54931"><img src="https://paperswithcode.co/api/v1/papers/2611.41408/leaderboard-badge.svg?eval=54931&amp;live=1" alt="PMM-DeepSeek ranking on EgoLife at Papers with Code"></a>
</p>

**PMM answers questions about long videos by writing Python.** It builds a searchable timeline once. For each new question, the model decides which parts to read and when to check the original frames.

## How it works

**“Who bought the blueberries?”** A summary of a shopping trip might mention the fruit and leave out the buyer. PMM keeps the short captions behind each summary so the model can go back to the right moment.

In the paper’s EgoLifeQA example, PMM-9B searches every layer of memory for “blueberry.” Nearby captions and speech transcripts narrow a week of video to about a minute. The model calls `see` to check three intervals. Only the middle one shows **Lucia** taking a box. A second look confirms the answer.

<details>
<summary>See the search step by step</summary>

![PMM-9B searches captions and transcripts in turns 1–3, checks three video intervals in turn 4, verifies the middle interval in turn 5 and answers Lucia in turn 6.](assets/case_study.png)

Follow all six turns in the [interactive walkthrough](https://shadow-weave.github.io/PMM/#trajectory).

</details>

## Results

Across five multiple-choice benchmarks, training the 9B reader raised average accuracy from **60.62%** to **72.70%**. Using DeepSeek as the reader gave **75.82%** under the same evaluation protocol.

| Accuracy (%) | PMM-9B | PMM-DeepSeek |
| :--- | ---: | ---: |
| EgoLifeQA | 68.4 | 73.2 |
| HippoVlog | 80.8 | 81.5 |
| MLVU | 68.6 | 72.6 |
| LongVideoBench | 75.1 | 75.8 |
| VideoMME Long | 70.6 | 76.0 |
| **Average** | **72.70** | **75.82** |

On the [Papers with Code EgoLife leaderboard](https://paperswithcode.co/benchmark/egolife), **PMM-DeepSeek ranks #2** and **PMM-9B ranks #3**, behind only Qwen3.8-Max with memory (December 2026).

<details>
<summary>Full comparison with other models and video agents</summary>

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
- PMM-9B (zero-shot) is Qwen3.5-9B used as the Root without training. PMM-DeepSeek uses a DeepSeek Root in the paper. The default `pmm-video` setup uses a different writer, prompts and evaluation protocol.

</details>

## Get started

Both packages require Python 3.11 or later and can share an environment.

### Reproduce the HippoVlog evaluation

`pmm` runs multiple-choice evaluation with PMM-9B or PMM-4B. Install it from the repository root.

```sh
python -m pip install .
```

[Start the model servers](docs/serving.md), then follow the [HippoVlog walkthrough](examples/hippovlog/README.md) to evaluate 960 questions on 24 videos using the released memory.

### Ask about your own video

`pmm-video` accepts open-ended questions. Replace `recording.mp4` with a local file to preview the indexing work without an API key.

```sh
python -m pip install pmm-video
pmm-video build recording.mp4 --dry-run
```

The [quickstart](docs/quickstart.md) walks through asking a question and checking the timestamps. You can also use the [Python API](docs/api.md) to search captions and inspect frames directly.

## Examples

[Download the 15-second dive demo](https://github.com/Shadow-Weave/PMM/releases/download/v0.2.0/pmm-video-demo.mp4) (MP4, 4.2 MB) or try [all eight video examples](demo/README.md).

| Scenario | What PMM found |
| --- | --- |
| [Deep-sea dive](demo/README.md#deep-sea) | Two rock sightings across 64 recordings were 4 h 10 min 50 s apart. |
| [Telescope assembly](demo/README.md#roman) | A camera cut hides the moment the structure leaves its carrier. |
| [Port logistics](demo/README.md#long-beach) | No shot links the container lifted off a truck to the ship. |

The [Python examples](examples/README.md) show how to ask a question, connect your own model and add recordings to an existing index.

## Citation

If you use PMM in your research, please cite the paper.

```bibtex
@article{shang2026pmm,
  title   = {Programmatic Multimodal Memory:
             Learning to Read Long Videos with Code},
  author  = {Shang, Xuanming and Han, Yuhang and Shu, Yan and
             Liu, Dingning and Ding, Li and Qiang, Tao and
             Shao, Zhiqi and Yang, Zequn and Wang, Yanfeng},
  journal = {arXiv preprint arXiv:2611.41408},
  year    = {2026}
}
```

PMM is licensed under Apache 2.0. See the [third-party notices](THIRD_PARTY_NOTICES.md) for attribution.
