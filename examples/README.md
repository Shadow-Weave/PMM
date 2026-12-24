# PMM Video examples

Run these commands from the repository root with Python 3.11+ after `python -m pip install ./pmm-video`. Replace the filenames with your recordings.

Each script prints a local plan. Add `--run` only after checking the destinations. Live requests can send media and text to paid services.

## Ask about one file

```sh
python examples/quickstart.py recording.mp4 "When did the error first appear?"
```

[quickstart.py](quickstart.py) uses `DEEPSEEK_API_KEY` for live calls. It prints the answer, visual lookups, warnings and separate usage for indexing and answering.

## Use a vision server

```sh
python examples/custom_models.py recording.mp4 "Which indicator changed?" --model local-vision
```

[custom_models.py](custom_models.py) expects a multi-image Chat Completions server at `http://127.0.0.1:8000/v1`. Supply its served name, `--url` and `VIDEO_API_KEY` as needed. It skips transcription and reads matching subtitles.

Add `--cloud-root` to send the question and retrieved text to DeepSeek with `DEEPSEEK_API_KEY`. Frames stay on the vision server.

## Save and reopen an index

```sh
python examples/video_memory.py morning.mp4 evening.mp4 --find "gate" --out ../gate-memory
```

[video_memory.py](video_memory.py) uses DeepSeek to index two files with separate clocks. Choose a new output directory. The script reopens the export and searches text and decodes frames locally.

For consecutive clips, use a [continuous timeline](../docs/api.md#open-recordings). To run the paper’s evaluation, follow the [HippoVlog walkthrough](hippovlog/README.md).
