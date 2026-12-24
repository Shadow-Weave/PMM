# Video demos

See [two sightings hours apart](#deep-sea) or [a lift hidden by a cut](#roman). To run a question yourself, start with the [11 MB robot clip](#try-it).

| Case | Footage | What to look for |
| --- | --- | --- |
| D01 | [Deep sea](#deep-sea) · 5 h 20 min | Measure the gap between two sightings across 64 files. |
| D02 | [Robot cell](https://www.nist.gov/video/coordinated-assembly-heterogeneous-robotic-work-cell) · 3 min 42 s | Follow a tray. Compare the inset with the wide shot before counting transfers. |
| D03 | [Roman telescope](#roman) · 6 min 10 s | Separate the edit time from the actual lift. |
| D04 | [Tears of Steel](https://mango.blender.org/) · 12 min 14 s | At 385–399 s, do three close-ups show one grab or three? |
| D05 | [Kīlauea](https://www.usgs.gov/media/videos/march-4-2025-videos-episode-12-kilauea-summit-eruption) · 4 cameras | Compare on-screen clocks. Playback timestamps can repeat. |
| D06 | [A-Lab](https://www.nature.com/articles/s41586-023-06734-w) · 4 min 56 s | Follow the robot arm in Supplementary Video 3. Which way does the object move? |
| D07 | [Lock construction](https://www.dvidshub.net/video/1032850/montgomery-locks-and-dam-construction-time-lapse-usace-pittsburgh-district) · 2 min 51 s | Use the far wall to distinguish a layout change from an obstructed view. |
| D08 | [Long Beach](#long-beach) · 5 min 40 s | Can you follow one container from ship to truck? |

## Try it

From the repository root with Python 3.11+ and curl, download the NIST clip and check the indexing plan. No API key or model request is needed.

```sh
python -m pip install ./pmm-video
python demo/prepare.py D02 "$HOME/pmm-media" --download
```

For an offline preview, omit `--download` and place the exact [listed files](sources.tsv) in a dedicated case directory. The script checks filenames and sizes. It joins D01 in order and keeps the D05 cameras separate.

For a live question, review [permissions](#credits-and-permissions) and set `DEEPSEEK_API_KEY`. The command below sends frames and text to DeepSeek and can incur charges.

```sh
pmm-video ask "$HOME/pmm-media/D02/001.mp4" \
  "What moves between the workstations, and when? Check the frames." \
  --no-asr --max-requests 60 --json
```

Compare `references` with the original video. The [recorded runs](#recorded-runs) below show how much work each question took.

## Deep sea

![Two rock sightings in NOAA dive footage, 4 hours 10 minutes and 50 seconds apart.](../assets/demo-noaa.png)

The claw holds a speckled rock in [file 13 at 100.033 s](https://www.ncei.noaa.gov/data/oceans/oer/video/EX2205/Video/EX2205_DIVE02_20220721/Compressed/EX2205_VID_20220721T131000Z_ROVHD_Low.mp4#t=100.033) and a brown block in [file 63 at 150.050 s](https://www.ncei.noaa.gov/data/oceans/oer/video/EX2205/Video/EX2205_DIVE02_20220721/Compressed/EX2205_VID_20220721T172000Z_ROVHD_Low.mp4#t=150.050). On the continuous dive timeline, the two frames are **4 h 10 min 50 s apart**.

The SDK joined 64 consecutive files with `timeline="continuous"`. Passing a folder to the CLI gives each file a separate clock.

## Roman

![Two NASA frames show the Roman structure on its carrier and then suspended after a camera cut.](../assets/demo-roman.png)

At [178.145 s](https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014300/a014344/Primary_Structure_Pushed_into_Clean_room_and_Lifted_onto_Pantheon_Structure.webm#t=178.145) the carrier is visible. At [178.278 s](https://assets.science.nasa.gov/content/dam/science/cds/svs/a010000/a014300/a014344/Primary_Structure_Pushed_into_Clean_room_and_Lifted_onto_Pantheon_Structure.webm#t=178.278) the structure is suspended. The **0.133 s** gap brackets a camera cut. The footage cannot tell us when the structure left its carrier.

## Long Beach

A ship appears at [52.65 s](https://d34w7g4gy10iej.cloudfront.net/video/2111/DOD_108693783/DOD_108693783-1920x1080-6000k.mp4#t=52.65). At [248.65 s](https://d34w7g4gy10iej.cloudfront.net/video/2111/DOD_108693783/DOD_108693783-1920x1080-6000k.mp4#t=248.65), a crane lifts a container **off a truck**. No continuous shot or matching identifier connects that container to the ship.

You can [decode the frames locally](../docs/api.md#inspect-a-moment) to check what the camera actually captured.

## Recorded runs

Self-hosted Qwen3.8-27B built the index from 10-second windows at 1 fps with the longer edge capped at 512 px. All eight demos used video frames with transcription off. For the three questions below, DeepSeek Flash wrote Python and handled both text and visual lookups with thinking disabled. Each lookup sampled up to 32 frames at 8 fps with a 1024 px cap. The 640 × 360 dive footage stayed at its original size.

| Recording | Requests | Visual lookups | Frames sent | Time | Estimated cloud fee |
| --- | ---: | ---: | ---: | ---: | ---: |
| [NOAA](#deep-sea) | 24 | 10 | 320 | 57.4 s | ¥0.2546 |
| [NASA Roman](#roman) | 26 | 18 | 408 | 100.4 s | ¥0.3770 |
| [Long Beach](#long-beach) | 16 | 11 | 352 | 92.0 s | ¥0.3212 |

Each row covers one `ask` call with the index already open. Estimates use the returned token counts and [DeepSeek prices](https://api-docs.deepseek.com/quick_start/pricing/) on December 18, 2026. They exclude indexing and self-hosted compute. Frames include repeated views. Timing, cost and answers vary with the question, provider and sampling settings.

<details>
<summary>Indexing workload for all eight recordings</summary>

| Case | What to check | Files | Video time | 10 s windows | Summaries |
| --- | --- | ---: | ---: | ---: | ---: |
| D01 · [Deep sea](#deep-sea) | Measure the gap between two rock sightings | 64 | 5 h 20 min | 1,952 | 785 |
| D02 · Robot work cell | Follow a tray between robots | 1 | 3 min 42 s | 23 | 11 |
| D03 · [Roman](#roman) | Spot where the camera skips the lift | 1 | 6 min 10 s | 37 | 17 |
| D04 · Tears of Steel | Compare a detail in two scenes | 1 | 12 min 14 s | 74 | 33 |
| D05 · Kīlauea | Compare clocks without concatenating cameras | 4 | 3 min 34 s total | 25 | 10 |
| D06 · A-Lab | Check the direction of a handoff | 1 | 4 min 56 s | 30 | 13 |
| D07 · Construction | Tell a layout change from an obscured view | 1 | 2 min 51 s | 18 | 7 |
| D08 · [Port](#long-beach) | Decide whether a container can be tracked across cuts | 1 | 5 min 40 s | 34 | 15 |

Each file starts its own ten-second windows. A fraction of a second at the end can require another caption. Summary counts are for a single build of each complete case. An append may revise earlier summaries. The four D05 files have separate clocks. Adding their lengths measures workload only.

</details>

<details>
<summary>Recreate the Roman run with a local writer and hosted reader</summary>

Run `python demo/prepare.py D03 "$HOME/pmm-media" --download` to fetch the clip. The preview stays local. The live block requires a compatible vision server and `DEEPSEEK_API_KEY`. Your server indexes the video. DeepSeek receives text and selected frames. To keep frames on your server, set `submodel=vision` on the reader. This changes the measured setup.

```python
from pathlib import Path
from pmm_video import Model, PMM

media = Path.home() / "pmm-media" / "D03"
files = [media / "001.webm"]
vision = Model.compatible("http://127.0.0.1:8000/v1", "Qwen3.8-27B", vision=True)
writer = PMM(provider=vision, max_concurrency=2, max_retries=0, max_requests=54)
print(writer.preview(files, timeline="independent", asr=False))
```

Proceed only with permission to send the selected inputs. Use a fresh export directory. On subsequent runs, reuse the directory and source mapping.

```python
indexed = writer.load(files, timeline="independent", asr=False)
export = media.parent / "roman-memory"
indexed.save(export)
sources = {s["id"]: media / s["name"] for s in indexed.context["sources"]}

reader = PMM(
    provider=Model.deepseek(), see_max_size=1024, see_fps=8, frame_limit=32,
    max_requests=32, max_concurrency=1, max_retries=0, timeout=120,
)
video = reader.load_memory(export, sources=sources)
question = (
    "Check the original frames. When does the shot change from the carrier "
    "to the suspended structure? Give the filename and times. Can you tell "
    "when the structure actually left the carrier?"
)
reply = video.ask(question, verbose=True)
print(reply.answer, reply.references, reply.usage)
```

The question above is shortened. The examples below use the source IDs from the recorded sessions.

</details>

<details>
<summary>Join the 64 dive recordings on one timeline</summary>

The [NOAA dive](#deep-sea) needs about 4.4 GB. Download D01 with `demo/prepare.py`. The following preview uses an example local vision server and a hosted reader. Replace `SERVED_NAME`.

```python
from pathlib import Path
from pmm_video import Model, PMM

files = sorted((Path.home() / "pmm-media" / "D01").glob("*.mp4"))
assert [p.name for p in files] == [f"{i:03d}.mp4" for i in range(1, 65)]
vision = Model.compatible("http://127.0.0.1:8000/v1", "SERVED_NAME", vision=True)
agent = PMM(provider=vision, root=Model.deepseek(), max_retries=0)
print(agent.preview(files, timeline="continuous", asr=False))
```

To build the same timeline, use `video = agent.load(files[:44], timeline="continuous", asr=False)`, record `video.usage` and call `video.add(files[44:])`. Check `video.usage["cache_units"]` for reused work. Use `source["t0"] + local_time` to recover each position on the continuous timeline.

The recorded build used 2,741 writer requests across both stages. The sampled frames fall at 3,700.030 s and 18,750.031 s on the joined timeline. Their difference rounds to 15,050 seconds.

</details>

<details>
<summary>Inspect the Python the reader ran for each question</summary>

These are excerpts from the model’s Python sessions. The reader supplies `context` and `see_batched`. The snippets are for inspection within that context.

**NOAA · Search two levels of captions, then check two intervals** (turns 2 and 12)

```python
for layer in ["caption_30s","caption_10s"]:
    for rec in context[layer]:
        if rec["t1"] < 3000: continue
        txt = rec["text"].lower()
        if ("turquoise" in txt or "speckl" in txt) and "red" in txt:
            print("A", layer, round(rec["t0"],1), round(rec["t1"],1), rec["source"], rec["text"][:200])
```

```python
r = see_batched([
 (3698,3702,"Claw holding red rock with turquoise speckles?","v7ce3207e97b54d64"),
 (18748,18752,"Claw holding orange-brown block above seabed?","v2571e0bc7c064089"),
])
for x in r: print(str(x)[:400], "\n====")
```

**NASA Roman · Inspect the cut** (turn 7)

```python
res5 = see_batched([
    (178.145, 178.279, "List any distinct frames in this window: does the camera angle/composition change abruptly (cut) or is it continuous?", "vc7059b939c46457a"),
    (177.0, 177.6, "Wide view check: is the white wheeled carrier/platform complete and visible under the metal structure, with workers' hands on its posts?", "vc7059b939c46457a"),
])
for i, r in enumerate(res5):
    print("###", i)
    print(r)
```

**Long Beach · Check which way the load moved** (turn 5)

```python
res3 = see_batched([
 (232,252,"Are the two spreaders picking up containers from the truck chassis (land) — roof-topped cranes or a ship? Confirm the lift moment and whether truck chassis remain standing.",None),
 (36,46,"Is the pan from water/harbour to container yard? Show vessel and water then stacks.",None),
])
for x in res3: print(x,"\n---")
```

</details>

## Credits and permissions

The two comparison images above place sampled NOAA and NASA frames side by side with timestamps and annotations. The underlying videos stay with their original publishers. PMM’s software license applies to the code. Review each source’s terms before redistributing footage or sending it to a hosted model. The use of these materials does not imply endorsement by NOAA, NASA or any other source organization.

- D01 · [NOAA Ocean Exploration](https://oceanexplorer.noaa.gov/data/access/), NOAA Ship *Okeanos Explorer*, EX2205 Dive 02, July 21, 2022. The [comparison image](../assets/demo-noaa.png) uses frames from the [ROV HD Low recordings](https://www.ncei.noaa.gov/waf/okeanos-rov-cruises/ex2205/).
- D02 · National Institute of Standards and Technology. Check the [NIST terms and exceptions](https://www.nist.gov/copyrights-disclaimers).
- D03 · NASA Goddard, [*Roman’s Primary Structure*](https://svs.gsfc.nasa.gov/14344/). Camera credits include Sophia Roberts and Scott Wiessinger. The [comparison image](../assets/demo-roman.png) uses two frames from the clean-room transfer. See the [NASA media guidelines](https://www.nasa.gov/nasa-brand-center/images-and-media/).
- D04 · *Tears of Steel*, (CC) Blender Foundation | [mango.blender.org](https://mango.blender.org/sharing/), [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The [standalone soundtrack](https://download.blender.org/demo/movies/ToS/copyright.txt) has separate terms. This workflow uses video frames only.
- D05 · USGS Hawaiian Volcano Observatory, public-domain footage of [episode 12](https://www.usgs.gov/media/videos/march-4-2025-videos-episode-12-kilauea-summit-eruption) and episode 57 from [V1](https://www.usgs.gov/media/videos/november-23-2026-video-kilauea-summit-eruption-episode-57-v1cam), [V2](https://www.usgs.gov/media/videos/november-23-2026-video-kilauea-summit-eruption-episode-57-v2cam) and [V3](https://www.usgs.gov/media/videos/november-23-2026-video-kilauea-summit-eruption-episode-57-v3cam).
- D06 · Nathan J. Szymanski et al., *An autonomous laboratory for the accelerated synthesis of novel materials*, Supplementary Video 3, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No edits to the source file. Local preview frames are sampled and scaled.
- D07 · Stacey G. Wyzykowski, U.S. Army Corps of Engineers, Pittsburgh District, via DVIDS.
- D08 · Mani Albrecht, U.S. Customs and Border Protection Office of Public Affairs, via DVIDS. Both DVIDS items are subject to [use restrictions](https://www.dvidshub.net/about/copyright). The appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement.
