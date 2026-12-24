# PMM Video

Ask questions about long recordings. A model writes Python to search timestamped captions and inspect selected frames. Later questions reuse the index.

## Preview locally

Use Python 3.11 or later. Replace `recording.mp4` with your file.

```sh
python -m pip install pmm-video
pmm-video build recording.mp4 --dry-run --json
```

The preview needs no key. It makes no model requests and writes no index. Check `services` and `build_inputs` before proceeding.

## Ask a question

Set `DEEPSEEK_API_KEY` for the default service. Indexing and questions can send frames, audio, filenames and text to DeepSeek and incur charges. Use only recordings you can share.

```python
from pmm_video import PMM

agent = PMM(max_requests=60)
video = agent.load("recording.mp4")
reply = video.ask("When did the error first appear? Check the frames.")
print(reply.answer, reply.references, reply.warnings)
```

Call `video.ask` again with a new, self-contained question. Check `sample_times` in each reference against the original file. The request cap applies to each operation, including retries. It does not cap spending.

Use the [Python API](https://github.com/Shadow-Weave/PMM/blob/main/docs/api.md) to inspect frames or follow the [quickstart](https://github.com/Shadow-Weave/PMM/blob/main/docs/quickstart.md) to configure your own server.

For multiple-choice evaluation with the paper’s checkpoints, use the separate [research package](https://github.com/Shadow-Weave/PMM/blob/main/docs/serving.md).
