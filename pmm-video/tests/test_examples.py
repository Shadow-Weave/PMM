"""Exercise the three checkout entry points on synthetic data. No live services."""

import json
import runpy
import shutil
import sys
from pathlib import Path

import httpx
import pytest
from pmm_video import PMM

_REPO = Path(__file__).resolve().parents[2]
_EXAMPLES = _REPO / "examples"
_CHECKOUT = (_REPO / "pmm-video" / "pyproject.toml").is_file()
checkout = pytest.mark.skipif(not _CHECKOUT, reason="run against the repository examples")


@pytest.fixture
def example(monkeypatch, tmp_path):
    for key in ("DEEPSEEK_API_KEY", "OPENAI_API_KEY", "VIDEO_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    def blocked(*args, **kwargs):
        pytest.fail("Unexpected HTTP request")

    monkeypatch.setattr(httpx.Client, "send", blocked)
    monkeypatch.setattr(httpx.AsyncClient, "send", blocked)

    def run(name, *args):
        file = _EXAMPLES / (name + ".py")
        monkeypatch.setattr(sys, "argv", [str(file), *map(str, args)])
        runpy.run_path(str(file), run_name="__main__")

    return run


def arguments(name, video, tmp_path):
    if name == "quickstart":
        return [video, "What happened?"]
    if name == "custom_models":
        return [video, "What happened?", "--model", "fixture", "--cloud-root"]
    other = tmp_path / "b.mp4"
    shutil.copy(video, other)
    return [video, other, "--find", "square", "--out", tmp_path / "export"]


@checkout
@pytest.mark.parametrize("name", ["quickstart", "custom_models", "video_memory"])
def test_preview_needs_neither_key_nor_cache(name, video, example, tmp_path, capsys):
    args = arguments(name, video, tmp_path)
    example(name, *args)
    plan = json.loads(capsys.readouterr().out)
    assert plan["api_calls"] == 0 and plan["pending"] >= 1
    assert not (tmp_path / ".cache" / "pmm-video").exists()
    assert not (tmp_path / "export").exists()
    with pytest.raises((SystemExit, RuntimeError)):
        example(name, *args, "--run")


@checkout
def test_self_hosted_preview_and_explicit_mixed_reader(example, video, capsys):
    for flags, root in (([], "compatible"), (["--cloud-root"], "deepseek")):
        example("custom_models", video, "Read the label", "--model", "fixture", *flags)
        plan = json.loads(capsys.readouterr().out)
        services = plan["services"]
        assert services["root"]["provider"] == root
        for key in ("writer", "submodel", "asr"):
            assert services[key]["provider"] == "compatible"
        assert not plan["needs_asr"]


@checkout
@pytest.mark.parametrize("name", ["quickstart", "custom_models", "video_memory"])
def test_example_runs_with_scripted_services(name, video, example, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "scripted-key")
    requests = []

    def send(self, request, **kwargs):
        data = json.loads(request.content)
        requests.append((request.url.host, data["model"]))
        root = len(requests) == 2 and name != "video_memory"
        text = "A square."
        if root:
            text = "```repl\nanswer['content']=see(0,1,'Read it')\nanswer['ready']=True\n```"
        result = {"message": {"content": text}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [result]}, request=request)

    async def async_send(self, request, **kwargs):
        return send(self, request)

    monkeypatch.setattr(httpx.Client, "send", send)
    monkeypatch.setattr(httpx.AsyncClient, "send", async_send)
    example(name, *arguments(name, video, tmp_path), "--run")
    out = capsys.readouterr()
    assert "A square." in out.out and "scripted-key" not in repr(out)
    if name == "video_memory":
        assert (tmp_path / "export" / "collection.json").is_file()
        assert "Local frame times" in out.out and len(requests) == 1
    else:
        assert "see(0,1" in out.err
        vision = "127.0.0.1" if name == "custom_models" else "api.deepseek.com"
        assert [host for host, _ in requests] == [vision, "api.deepseek.com", vision]


@checkout
def test_cli_example_layout_and_package_resources():
    assert {p.name for p in _EXAMPLES.iterdir() if p.is_file()} == {
        "README.md", "quickstart.py", "custom_models.py", "video_memory.py",
    }
    for original, packaged in [
        ("docs/pypi.md", "README.md"),
        ("LICENSE", "LICENSE"),
        ("skills/pmm-video-memory/SKILL.md", "pmm_video/SKILL.md"),
    ]:
        assert (_REPO / original).read_bytes() == (_REPO / "pmm-video" / packaged).read_bytes()


def test_synthetic_panel_is_a_local_fixture_only(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent))
    from _recordings import record

    source = record(tmp_path, "north")
    plan = PMM(cache_dir=tmp_path / "cache").preview(source)
    assert plan["duration"] == 20 and plan["api_calls"] == 0 and not plan["needs_asr"]
    assert not (tmp_path / "cache").exists()


@checkout
def test_demo_preview_uses_only_the_manifest(tmp_path, video, example, monkeypatch, capsys):
    import subprocess

    demo = tmp_path / "prepare.py"
    shutil.copyfile(_REPO / "demo" / demo.name, demo)
    folder = tmp_path / "D02"
    folder.mkdir()
    media = folder / "001.mp4"
    manifest = tmp_path / "sources.tsv"
    manifest.write_text(
        "case\tfilename\tbytes\tvideo_seconds\turl\n"
        f"D02\t001.mp4\t{video.stat().st_size}\t4\thttps://example.invalid/001.mp4\n",
        encoding="utf-8",
    )

    def block(*args, **kwargs):
        pytest.fail("Preview must not start a downloader")

    monkeypatch.setattr(subprocess, "run", block)
    monkeypatch.setattr(sys, "argv", [str(demo), "D02", str(tmp_path)])

    def run():
        runpy.run_path(str(demo), run_name="__main__")

    for bad in (None, b"too short"):
        if bad is not None:
            media.write_bytes(bad)
        with pytest.raises(ValueError, match="Missing or different edition"):
            run()
    shutil.copyfile(video, media)
    run()
    plan = json.loads(capsys.readouterr().out)
    assert plan["api_calls"] == 0 and plan["pending"] == 1
    (folder / "001.srt").write_text("Extraneous text", encoding="utf-8")
    with pytest.raises(ValueError, match="dedicated directory"):
        run()
    (folder / "001.srt").unlink()
    media.unlink()
    try:
        media.symlink_to(video)
    except OSError:
        pytest.skip("Cannot create symlinks")
    with pytest.raises(ValueError, match="regular video files"):
        run()
