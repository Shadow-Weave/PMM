"""Installed product contracts, including a cold → warm pass with no second request."""

import importlib.metadata
import importlib.resources
import json
import re
import subprocess
import sys
from pathlib import Path

import httpx
import pmm_video
import pytest
from pmm_video import PMM, Model


def test_installed_product_is_self_contained():
    dist = importlib.metadata.distribution("pmm-video")
    assert dist.version == "0.2.0"
    assert [(e.name, e.value) for e in dist.entry_points if e.group == "console_scripts"] == [
        ("pmm-video", "pmm_video.cli:main")
    ]
    skill = importlib.resources.files(pmm_video).joinpath("SKILL.md").read_text(encoding="utf8")
    assert "from pmm_video import PMM" in skill
    assert not any(f.parts[0] == "pmm" for f in dist.files)
    assert not any("tests" in f.parts or f.name.startswith("test_") for f in dist.files)
    description = dist.metadata.get_payload()
    assert dist.metadata["Description-Content-Type"] == "text/markdown"
    assert "from pmm_video import PMM" in description
    links = re.findall(r'\]\(([^)]+)\)|(?:src|href)="([^"]+)"', description)
    assert links and all((md or html).startswith("https://") for md, html in links)


def test_installed_preview_and_missing_key(video, tmp_path, monkeypatch):
    dist = importlib.metadata.distribution("pmm-video")
    filename = "pmm-video.exe" if sys.platform == "win32" else "pmm-video"
    (exe,) = [p.locate() for p in dist.files if p.name == filename]
    source = video.rename(tmp_path / "example 录像.mp4")
    cache = tmp_path / "cache"
    monkeypatch.setenv("PYTHONUTF8", "1")
    for key in ("PYTHONPATH", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    def run(*args):
        return subprocess.run(
            [str(exe), *args], cwd=tmp_path, timeout=30, check=False, capture_output=True, encoding="utf-8"
        )

    assert run("--version").stdout.strip() == f"pmm-video {dist.version}"
    help_text = run("--help").stdout
    assert "{build,ask}" in help_text and "eval" not in help_text
    options = ["--json", "--cache-dir", str(cache)]
    plan = run("build", str(source), "--dry-run", *options)
    assert plan.returncode == 0 and json.loads(plan.stdout)["api_calls"] == 0
    failure = run("ask", str(source), "What changed?", *options)
    assert failure.returncode == 1 and json.loads(failure.stdout)["error"]["code"] == "credentials"
    assert not cache.exists()


def test_per_stage_reuse_and_unknown_usage(video, tmp_path, monkeypatch):
    calls = []

    def reply(self, request, **kwargs):
        calls.append(request.url.host)
        data = {"choices": [{"message": {"content": "Blue circle"}, "finish_reason": "stop"}]}
        return httpx.Response(200, json=data, request=request)

    monkeypatch.setattr(httpx.Client, "send", reply)
    local = Model.compatible("http://127.0.0.1/v1", "fixture", vision=True)
    agent = PMM(provider=local, cache_dir=tmp_path / "cache")
    cold = agent.load(video).usage
    warm = agent.load(video).usage
    assert cold["api_calls"] == len(calls) == 1 and cold["cache_hits"] == 0
    assert cold["input_tokens"] is cold["output_tokens"] is None
    assert cold["roles"]["writer"]["unknown_input_calls"] == 1
    assert warm["api_calls"] == 0 and warm["cache_hits"] == 1
    assert warm["cache_units"] == {"asr": 0, "caption": 1, "summary": 0}


def test_research_memory_is_read_only_and_does_not_need_research_sdk(memory, video, tmp_path):
    files = list((memory.memory_dir / "contexts").iterdir())
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in files}
    moved = video.rename(tmp_path / "rebound.mp4")
    lib = PMM(cache_dir=tmp_path / "new-cache")
    snapshot = lib.load_memory(memory.memory_dir, sources={"clip0": moved}, query_time=2)
    assert snapshot.usage["api_calls"] == 0 and not snapshot.search("square")
    assert snapshot.read(0, 4) and not snapshot.read(2, 4)
    assert [frame.local_time for frame in snapshot.frames(0, 4)] == [0, 1]
    with pytest.raises(ValueError, match="read-only"):
        snapshot.add(moved)
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in files}
    assert not Path(lib.cache_dir).exists()
