# HippoVlog

This example evaluates the released PMM-9B on [HippoVlog](https://github.com/linyueqian/HippoVlog).

HippoVlog has 1,000 questions on 25 videos. One video can no longer be downloaded, so the paper reports the 960 questions on the other 24 videos. The released memory covers these 24 videos.

## 1. Get the videos

Download the videos with the official script from the HippoVlog repository. It saves each video as `videos/<video_id>.<ext>`. Keep this directory; the prepared directory links to it.

## 2. Prepare the questions and memory

```sh
python examples/hippovlog/prepare.py --videos-dir /path/to/HippoVlog/videos --out hippovlog_run
```

The script:

1. downloads the official `questions.jsonl` from the HippoVlog repository,
2. downloads `hippovlog/` from the [PMM-Memory](https://huggingface.co/datasets/Shadow-Weave/PMM-Memory) dataset,
3. writes `hippovlog_run/questions.jsonl` and `hippovlog_run/memory/`, with links to your videos.

It prints the counts. You should see 1,000 source questions, 960 questions and 24 videos. If you already have local copies, pass `--annotations questions.jsonl` and `--memory-source PMM-Memory/hippovlog`.

`PMM-Memory/hippovlog/qids.json` maps each question ID to its row in the official `questions.jsonl` (0-based, counting non-empty lines). The 40 questions of the missing video have `"available": false` and are named `hippovlog-unavailable-NNNN`.

## 3. Run

Start the Root (PMM-9B) and the submodel as in [docs/serving.md](../../docs/serving.md). Then:

```sh
sh examples/hippovlog/run.sh hippovlog_run \
  --root-url http://127.0.0.1:30000 --root-model "$PMM_MODEL_DIR" \
  --submodel-url http://127.0.0.1:8000
```

`run.sh` calls `pmm eval` with 16 questions in parallel, as in the paper. It writes per-question rows to `hippovlog_run/runs/results.jsonl` and the score to `hippovlog_run/runs/summary.json`. If the run stops, run the same command again to continue. Frames are cached in `hippovlog_run/frame_cache/`.

For the released PMM-9B, expect an accuracy of about 0.79 in `summary.json`. Our original evaluation of this checkpoint scored 765/960 (79.7%), and a run with this repository scored 759/960 (79.1%). Small differences come from GPU kernels, batching and server versions.

## Memory

The released memory is the one used in the paper. It was built with the WorldMM pipeline and GPT-5-mini. `pmm build-memory` uses a different writer by default, so memory you rebuild from these videos will differ, and so will the accuracy.
