import json
from pathlib import Path
import subprocess
import sys

from pmm import MemoryStore
from pmm.evaluate import available_questions, load_questions

PREPARE = Path(__file__).resolve().parents[1] / "examples" / "hippovlog" / "prepare.py"


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n", encoding="utf-8")


def run_prepare(tmp_path, *args):
    out = tmp_path / "prepared"
    process = subprocess.run(
        [sys.executable, "-I", PREPARE, "--out", out, *args],
        cwd=tmp_path, capture_output=True, check=True,
    )
    return out, json.loads(process.stdout)


def test_prepare_official_annotations_and_released_memory(tmp_path):
    memory = tmp_path / "released"
    videos = tmp_path / "videos"
    videos.mkdir()
    (videos / "synthetic.webm").touch()
    dump(memory / "qids.json", {"qids": [
        {"qid": "synthetic-1", "video_id": "synthetic", "annotation_index": 1, "available": True},
        {"qid": "synthetic-2", "video_id": "missing", "annotation_index": 0, "available": False},
    ]})
    dump(memory / "contexts/synthetic.json", {"video": {"duration_s": 5}})
    dump(memory / "contexts/synthetic.clips.json", [{"path": "synthetic/clip.mp4", "t0": 0, "t1": 5}])
    annotations = tmp_path / "official.jsonl"
    shape = {"question_text": "Which shape?", "options": {"A": "Circle", "B": "Square"},
             "correct_answer": "A", "explanation": "synthetic explanation"}
    annotations.write_text(
        "\n".join(json.dumps({**shape, "video_id": video}) for video in ("missing", "synthetic")),
        encoding="utf-8",
    )
    out, counts = run_prepare(tmp_path, "--annotations", annotations, "--memory-source", memory,
                              "--videos-dir", videos)
    assert counts == {"source_questions": 2, "questions": 1, "videos": 1}
    questions, _ = load_questions(out / "questions.jsonl")
    store = MemoryStore(out / "memory")
    assert [question.qid for question in available_questions(questions, store)] == ["synthetic-1"]
    assert store.clips("synthetic")[0].path.resolve() == videos / "synthetic.webm"
    assert "explanation" not in (out / "questions.jsonl").read_text()
