"""Prepare HippoVlog questions and released memory for pmm eval."""

import argparse
import json
import os
from pathlib import Path
from urllib.request import urlopen

from pmm import MemoryStore
from pmm._io import write_atomic, write_json


ANNOTATIONS_URL = "https://raw.githubusercontent.com/linyueqian/HippoVlog/9dad58b8ec87c1fbbf347b26bd415f3aea5e71c7/questions.jsonl"
MEMORY_REPO = "Shadow-Weave/PMM-Memory"


def rows(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def packed_question(qid, row):
    question = {
        "qid": qid, "video_id": row["video_id"],
        "question": row["question_text"],
        "options": row["options"],
        "answer": row["correct_answer"],
    }
    if "query_time" in row:
        question["query_time"] = row["query_time"]
    return question


def source_from_release(videos, annotations, memory):
    if memory is None:
        from huggingface_hub import snapshot_download

        memory = Path(snapshot_download(
            MEMORY_REPO, repo_type="dataset", token=False,
            allow_patterns=["hippovlog/contexts/*", "hippovlog/qids.json"],
        )) / "hippovlog"
    if annotations is None:
        with urlopen(ANNOTATIONS_URL, timeout=60) as response:
            annotations = response.read()
    else:
        annotations = annotations.read_bytes()
    official = rows(annotations)
    index = json.loads((memory / "qids.json").read_bytes())["qids"]
    questions = []
    for record in index:
        if not record["available"]:
            continue
        position = record["annotation_index"]
        if type(position) is not int or not 0 <= position < len(official):
            raise ValueError("Invalid official annotation index")
        row = official[position]
        if row["video_id"] != record["video_id"]:
            raise ValueError("Official annotation differs from the memory index")
        questions.append(packed_question(record["qid"], row))

    def assets(video_id):
        store = MemoryStore(memory, videos)
        context = store.context_path(video_id)
        try:
            clips = store.clips(video_id)
        except FileNotFoundError:
            return None
        paths = []
        for clip in clips:
            relative = clip.path.relative_to(store.videos_dir)
            path = clip.path
            if len(clips) == 1 and not path.is_file():
                matches = [
                    candidate for candidate in store.videos_dir.glob(f"{video_id}.*")
                    if candidate.suffix.lower() in {".mp4", ".mkv", ".webm", ".mov"} and candidate.is_file()
                ]
                if len(matches) == 1:
                    path = matches[0]
            paths.append((relative, path, clip.t0, clip.t1))
        return context, paths

    return questions, assets, len(official)


def prepare(out, questions, assets, total):
    store = MemoryStore(out / "memory")
    available = {}
    admitted = []
    qids = set()
    for row in questions:
        qid = row["qid"]
        if not isinstance(qid, str) or not qid or qid in qids:
            raise ValueError("Invalid or duplicate question identifier")
        qids.add(qid)
        vid = row["video_id"]
        if vid not in available:
            target = store.context_path(vid)
            source = assets(vid)
            available[vid] = False
            if source is not None:
                context, clips = source
                if clips and all(path.is_file() and os.access(path, os.R_OK) for _, path, _, _ in clips):
                    if not context.is_file():
                        raise FileNotFoundError("Missing memory for an available video")
                    table = []
                    for relative, path, t0, t1 in clips:
                        destination = store.clip_path(str(relative))
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        if destination.is_symlink() or destination.exists():
                            if destination.resolve() != path.resolve():
                                raise ValueError("Prepared video source differs")
                        else:
                            destination.symlink_to(path.resolve())
                        table.append({"path": str(relative), "t0": t0, "t1": t1})
                    write_json(target.with_suffix(".clips.json"), table)
                    body = context.read_bytes()
                    write_atomic(target, lambda stream: stream.write(body))
                    available[vid] = True
        if available[vid]:
            admitted.append(row)

    def publish(stream):
        for row in admitted:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False).encode() + b"\n")

    write_atomic(out / "questions.jsonl", publish)
    return {"source_questions": total, "questions": len(admitted), "videos": sum(available.values())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--videos-dir", type=Path, required=True, help="Local official HippoVlog videos")
    parser.add_argument("--annotations", type=Path, help="Local copy of the official questions file")
    parser.add_argument("--memory-source", type=Path, help="Local copy of the released memory directory")
    args = parser.parse_args(argv)
    if not args.videos_dir.is_dir():
        parser.error("--videos-dir must point to the downloaded official videos")
    source = source_from_release(args.videos_dir, args.annotations, args.memory_source)
    result = prepare(args.out.resolve(), *source)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
