"""Check the source edition and preview the work. No indexing or model requests."""

import argparse
import csv
import json
import os
import subprocess
import tempfile
from pathlib import Path

from pmm_video import PMM, Model


def fetch(row, target):
    """Fetch a missing public file via curl. Never replace a user's file."""
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        part = Path(work) / "download"
        subprocess.run(
            [
                "curl", "-q", "--fail", "--show-error", "--location",
                "--proto", "=https", "--proto-redir", "=https",
                "--max-filesize", row["bytes"], "--output", str(part), row["url"],
            ],
            check=True,
        )
        if part.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Unexpected size for {target.name}. Check the source edition.")
        os.link(part, target)


def recordings(case, directory, *, download=False):
    with Path(__file__).with_name("sources.tsv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["case"] == case]
    if not rows:
        raise ValueError("Unknown case.")
    folder = Path(directory) / case
    if download:
        folder.mkdir(parents=True, exist_ok=True)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError(f"Expected a local directory at {folder}.")
    if {p.name for p in folder.iterdir()} - {r["filename"] for r in rows}:
        raise ValueError("Use a dedicated directory containing only the listed media files.")
    paths = []
    for row in rows:
        path = folder / row["filename"]
        if path.parent != folder or path.is_symlink():
            raise ValueError("Use regular video files in the case directory.")
        if download and not path.exists():
            fetch(row, path)
        if not path.is_file() or path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Missing or different edition of {path.name}. See sources.tsv.")
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=[f"D{i:02d}" for i in range(1, 9)])
    parser.add_argument("directory", type=Path, help="Parent of the case directory")
    parser.add_argument("--download", action="store_true", help="Fetch missing files with curl")
    parser.add_argument("--vision-model", help="Model served at http://127.0.0.1:8000/v1")
    args = parser.parse_args()
    files = recordings(args.case, args.directory, download=args.download)
    if args.vision_model:
        vision = Model.compatible("http://127.0.0.1:8000/v1", args.vision_model, vision=True)
        agent = PMM(provider=vision, root=Model.deepseek())
    else:
        agent = PMM()
    timeline = "continuous" if args.case == "D01" else "independent"
    print(json.dumps(agent.preview(files, timeline=timeline, asr=False), indent=2))


if __name__ == "__main__":
    main()
