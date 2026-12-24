# PMM Video Python API

From the repository root, run `python -m pip install ./pmm-video` with Python 3.11+.

`PMM` configures services, `Video` holds an index, and `Result` contains one answer.

```python
from pmm_video import PMM

agent = PMM(max_requests=60)
plan = agent.preview("recording.mp4")
print(plan["services"], plan["build_inputs"], plan["question_inputs"])
```

This preview stays local. Set `DEEPSEEK_API_KEY` to run the next block. It can send media and text to a paid service. [Configure models](quickstart.md#choose-a-model) before loading sensitive data.

```python
video = agent.load("recording.mp4")
reply = video.ask("When did the error first appear? Check the frames.")
print(reply.answer, reply.references, reply.warnings)
```

## Calls at a glance

| Call | Returns or changes | Model requests |
| --- | --- | --- |
| `agent.preview(source, **options)` | Plan with destinations and pending work | None |
| `agent.load(source, **options)` | `Video` with a new or cached index | For missing work |
| `video.add(source, start=…)` | Updates and returns the same `Video` | For missing work |
| `video.ask(question, verbose=False)` | `Result` for one fresh session | Yes |
| `await video.aask(question)` | Same result, asynchronously | Yes |
| `video.search(query)` | Case-insensitive substring matches across layers | None |
| `video.read(start, end, source=…)` | Records overlapping an interval | None |
| `video.frames(start, end, …)` | Frames with PNG bytes and timestamps | None |
| `video.see(start, end, question, source=…)` | Text from the visual model | Yes |
| `video.save(path)` | Writes an export without media or credentials | None |
| `agent.load_memory(path, …)` | Reopens an export or research memory | None |
| `agent.combine(**timelines)` | Read-only `Video` with named clocks | None |
| `video.delete_cache()` | Removes eligible cache entries for this snapshot | None |

## Open recordings

`preview` and `load` accept the same inputs. Use the same options on both calls.

| Source | Clock |
| --- | --- |
| `"recording.mp4"` | Seconds from the start |
| Folder or file list | Each file starts at zero |
| Ordered list with `timeline="continuous"` | Files play back to back |
| List of `{"path": ..., "start": ...}` records | Actual start times preserve gaps |

Indexing defaults to `fps=1`, `window_size=10` seconds, `asr="auto"` and `rebuild=False`.

<details>
<summary>Join clips, use calendar times or compare independent timelines</summary>

### Choose a clock

```python
from pmm_video import PMM

agent = PMM(max_requests=100)
parts = ["part1.mp4", "part2.mp4"]
print(agent.preview(parts, timeline="continuous", asr=False))
```

- **Separate recordings.** `agent.load(parts)` starts each file at zero. A directory uses natural filename order, skips symlinks and reads one level of recognized videos.
- **Consecutive clips.** `agent.load(parts, timeline="continuous", asr=False)` places the second clip immediately after the first. Summaries can cross the cut. Fine captions stay within a single file.
- **Dated recordings.** Supply start times as below. PMM sorts the files, preserves gaps and rejects overlaps. Zero is midnight on the first local date. Earlier additions can have negative positions.

```python
dated = agent.load([
    {"path": "morning.mp4", "start": "2026-01-02T09:00:00-05:00"},
    {"path": "evening.mp4", "start": "2026-01-02T18:00:00-05:00"},
], timezone="America/New_York")
```

Use explicit offsets for ambiguous times. With no named zone, PMM uses the first offset.

### Find the right frame

`video.context` returns a detached copy. Each entry in `sources` has an `id`, `name`, `t0` and `t1`. Add `t0` to a file’s playback time to get its timeline position. A clip starting at 20 seconds needs `video.read(22, 25, source=sid)` for its local seconds 2–5.

Use the full source ID for independent files. On a shared clock, omit `source` to cross a cut. A summary can span multiple files. Inspect `locations` for each span and use one caption layer when counting events.

### Combine clocks without joining them

```python
event = agent.load(parts, timeline="continuous", asr=False)
rehearsal = agent.load("rehearsal.mp4", asr=False)
view = agent.combine(event=event, rehearsal=rehearsal)
cut = event.context["sources"][1]["t0"]
frames = view.frames(cut - 1, cut + 1, source="event")
```

`combine` creates a local read-only view. Use a group name for a shared clock or a full source ID for one file. Apply cutoffs before combining. Add footage to the original, then recreate the view. A question uses the combining client’s services for every group.

</details>

## Inspect a moment

The following uses the loaded `video` and makes no requests. It prints the local frame times around the first match.

```python
for hit in video.search("error")[:1]:
    for loc in hit["locations"]:
        start, end = loc["timeline_start"], loc["timeline_end"]
        frames = video.frames(start, end, source=loc["source"], fps=2, limit=8)
        for frame in frames:
            print(frame.video, frame.local_time, len(frame.png))
```

Intervals include `start` and exclude `end`. Pass timeline seconds even when filtering by file. Find source IDs in `video.context["sources"]`. Independent recordings require an ID when several files are open.

`frame.time` is the timeline position. `frame.local_time` is the playback position within the file. The decoder can return fewer frames than requested.

## Interpret an answer

| `Result` field | Meaning |
| --- | --- |
| `answer`, `turns` | Answer text and number of reader turns |
| `references` | Successful visual lookups, possibly empty |
| `warnings` | Problems the reader encountered, even if it answered |
| `usage` | Question requests, tokens, media counts and elapsed time |

Each reference includes `video`, `source_id`, local `start`, `end` and `sample_times`, plus `timeline_start` and `timeline_end`. Verify the claim against the sampled frames. Use `reply.to_dict()` to serialize a result.

`video.usage` covers the last build, append or reopen. `video.last_usage` reflects the last completed operation. For concurrent questions, use each reply’s own `usage`.

## Save and reopen

<details>
<summary>Save an index, reconnect the original files and add footage</summary>

```python
video = agent.load("morning.mp4")
video.save("morning-index")
saved = agent.load_memory("morning-index")
print(saved.search("delivery"))

sid = saved.context["sources"][0]["id"]
bound = agent.load_memory("morning-index", sources={sid: "morning.mp4"})
bound.add("evening.mp4")
bound.save("day-index")
```

Choose new or empty directories. Exports contain private text, filenames, IDs and times. Keep the original media separately. Text search works offline. Rebind trusted files by ID for frame access, including group prefixes for combined views.

`add` inherits the build settings. Pass `start=…` for dated footage. Rebind existing files before adding duplicate content. If the builder has changed, reload the originals.

</details>

<details>
<summary>Import a read-only research memory</summary>

```python
from pmm_video import PMM

video = PMM().load_memory(
    "memory", video_id="my_video", videos_dir="videos", query_time=120
)
print(video.search("delivery"))
```

The SDK reads `contexts/my_video.json` and `contexts/my_video.clips.json` directly. Check old source mappings and rebind trusted originals if a link points outside the authorized directory.

Research imports and cutoff views are read-only. A cutoff keeps records wholly supported by the specified time and can omit older ambiguous subtitle cues and their summaries. Saving preserves the cutoff. The original files still contain the full recording. Research `pmm` cannot import SDK exports.

</details>

## Limits and recovery

<details>
<summary>Request budgets, retries and usage counters</summary>

The example caps each SDK operation at 60 attempts.

```python
from pmm_video import Limits, PMM

agent = PMM(max_requests=60, max_retries=1, max_concurrency=4, timeout=120,
            limits=Limits(turns=20, question_s=600))
```

- `max_requests` defaults to unlimited. Each SDK operation has its own allowance. CLI `ask` shares one across indexing and answering. Retries count. The reader reserves its final request for an answer.
- `timeout` is per request in seconds. `max_concurrency` applies within one operation. Independent questions have separate limits.
- `progress` receives build updates. `notice` receives outbound data and fee notices. Callbacks can run concurrently.
- `usage["roles"]` breaks down attempts, failures, retries, tokens and media by service. `api_calls` includes local servers. In-process Whisper counts as `local_calls`. A missing token count appears as null. Check `known_input_tokens` and `known_output_tokens` for partial counts.
- Use `elapsed_seconds` for wall time. Role durations can overlap. Use provider controls for a hard spending limit.

</details>

<details>
<summary>Frame sampling, resolution and subtitles</summary>

| Setting | Default | Range |
| --- | --- | --- |
| `load(fps=…)` | 1 | Above 0 through 60 |
| `load(window_size=…)` | 10 s | 1–29 whole seconds |
| `PMM(see_fps=…)` | 1 | Above 0 through 60 |
| `PMM(frame_limit=…)` | 64 | 1–64 |
| `PMM(see_max_size=…)` | 512 px | 1–2048 px |

For small labels try `PMM(see_max_size=1024)`. The review cap applies to the longer edge without upscaling. The writer stays at 512 px and can reuse its cache. Larger images can raise costs. Reduce resolution or frame count if the payload is too large.

`frames` returns PNGs at presentation times inside the requested interval. In a short final window the writer may sample a still-visible earlier frame. For sparse video, lengthen windows that contain neither a frame nor completed speech.

The first audio stream is transcribed in 10-second segments. Matching UTF-8 SRT takes priority over VTT, then transcription. `asr=False` still reads subtitles. Text enters the window containing the end of a cue. Fix cues that extend beyond the recording.

</details>

<details>
<summary>Reader permissions and execution limits</summary>

Every question gets a fresh Monty interpreter. State persists between turns of that question. Guest Python can read `context` and call `see` and `llm_query` through the host. It cannot open files, access the network directly or import arbitrary modules. Research `pmm` runs with different permissions.

The reader executes the first supported `repl` or `python` block each turn and submits through `answer["content"]` and `answer["ready"]`. Use explicit loops or batch tools for model calls. Some generator expressions cannot suspend for calls. See [Monty limitations](https://pydantic.dev/docs/monty/limitations/).

| Default budget | Limit |
| --- | --- |
| Question | 20 turns, 600 s, 262,144 total tokens |
| Context and generation | 65,536 context tokens, 4,096 per generation |
| Observations and batches | 20,000 characters, 32 items per batch |
| Interpreter | 45 s startup, 15 s per execution, 512 MiB guest memory |

To leave room for the next answer, PMM can shorten observations, flag truncation and stop new lookups. An oversized answer can be retried on a remaining turn. A worker timeout or memory limit ends the question.

</details>

<details>
<summary>Resume an interrupted build or clear cached data</summary>

The default cache at `~/.cache/pmm-video` contains private text and metadata. Set `cache_dir` to isolate projects. Use `rebuild=True` if the underlying model changed under the same name.

After an interruption, retry with the same inputs, settings and cache. Inspect `plan["damaged_units"]` from `preview` before rebuilding. Replacing damaged entries may incur charges. Check `video.usage["cache_units"]` for caption, summary and speech cache hits.

`video.delete_cache()` targets the owned snapshot and unshared units. Other snapshots, originals, exports and backups remain. Ctrl+C cancels pending CLI work and exits with 130. In-flight requests may still be billed.

</details>

## Handle failures

Catch `PMMError` and inspect `code`, `role`, `status` and `usage`. Check inputs and paths for `ValueError` or `OSError`. A timeout may still incur charges.

<details>
<summary>Troubleshoot by error code</summary>

| Symptom | Action |
| --- | --- |
| `credentials`, `configuration`, `unsupported` | Check the role, service key and capabilities. |
| `cache` | Check locks and integrity. Preserve existing data before switching directories. |
| `missing_video`, `unreadable_video` | Verify the original and [rebind by ID](#save-and-reopen). |
| `request_limit`, `context_limit`, `token_limit`, `output_limit`, `payload_limit` | Inspect usage and reduce input size before raising limits. |
| `timeout`, `transport`, `http` | Check the endpoint and `PMMError.retryable`. A retry can cost more. |
| `tool_error` or warnings | Inspect coverage before concluding an event never happened. |
| `turn_limit`, `no_submission`, `execution` | Check generated code and model compatibility with `verbose=True`. |

</details>

See the [runnable Python examples](../examples/README.md) to try these calls with your own files.
