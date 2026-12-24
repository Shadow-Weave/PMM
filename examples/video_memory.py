"""Add recordings, save the collection and look up evidence after reopening it."""

import argparse
import json
from pathlib import Path

from pmm_video import PMM

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("first", type=Path)
parser.add_argument("more", type=Path, nargs="+")
parser.add_argument("--find", required=True, help="Text to search for in memory")
parser.add_argument("--out", type=Path, required=True, help="New snapshot directory")
parser.add_argument("--run", action="store_true", help="Allow billable indexing")
args = parser.parse_args()
paths = [args.first, *args.more]
if not args.find.strip() or not all(p.is_file() for p in paths):
    parser.error("Supply video files and a non-empty search term.")

agent = PMM()
print(json.dumps(agent.preview(paths), indent=2), flush=True)
if args.run:
    if args.out.exists() or args.out.is_symlink():
        parser.error("Choose a new directory for --out.")
    videos = agent.load(args.first)
    print("First recording", videos.usage)
    videos.add(args.more)  # Independent clocks. Existing records stay in memory.
    print("Added recordings", videos.usage)
    videos.save(args.out)

    # These operations stay local. Bind files by source ID when moving the export.
    files = {row["id"]: path for row, path in zip(videos.context["sources"], paths, strict=True)}
    restored = PMM().load_memory(args.out, sources=files)
    print("Matches", restored.search(args.find))
    for source in restored.context["sources"]:
        sid = source["id"]
        end = min(2.0, source["duration"])
        print(source["name"], restored.read(0, end, source=sid))
        print("Local frame times", [f.local_time for f in restored.frames(0, end, source=sid)])
