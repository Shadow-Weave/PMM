import asyncio
from importlib.metadata import distribution
from pathlib import Path

import pmm


def test_installed_api_starts_worker_and_reads_video(
    video, memory, question, fake_service, scripted_root, tmp_path, monkeypatch,
):
    module_file = Path(pmm.__file__).resolve()
    installed_file = distribution("pmm").locate_file("pmm/__init__.py").resolve()
    assert module_file == installed_file
    monkeypatch.chdir(tmp_path)
    poison = tmp_path / "poison"
    poison.mkdir()
    (poison / "pmm.py").write_text('raise RuntimeError("worker used PYTHONPATH")')
    monkeypatch.setenv("PYTHONPATH", str(poison))
    monkeypatch.setenv("TEST_WORKER_SECRET", "synthetic value")
    fence = chr(96) * 3
    reply = (
        f'{fence}repl\n'
        'import os\n'
        'assert "TEST_WORKER_SECRET" not in os.environ\n'
        'assert "fixture" in see(0.0, 2.0, "fixture")\n'
        'answer["content"] = "A"\n'
        'answer["ready"] = True\n'
        + fence
    )
    agent = pmm.Agent(
        scripted_root([reply, "B"]), memory=memory, submodel=fake_service.submodel,
        settings=pmm.Settings(max_turns=1), frame_cache=tmp_path / "frames",
    )
    result = asyncio.run(agent.answer(question))
    assert (result.terminal, result.letter) == ("submitted", "A")
    assert len(fake_service.requests) == 1
    assert any((tmp_path / "frames").rglob("*.png"))


def test_installed_ask_reads_video(video, memory, fake_service, tmp_path, monkeypatch):
    import json
    import os
    import subprocess
    import sys

    import pytest

    tokenizer_path = os.environ.get("PMM_TEST_TOKENIZER")
    if not tokenizer_path or not (Path(tokenizer_path) / "tokenizer.json").is_file():
        pytest.skip("Set PMM_TEST_TOKENIZER to a local Qwen3.5 tokenizer")

    from pmm.root import SGLangRoot

    root = SGLangRoot(fake_service.url, tokenizer_path)
    fence = chr(96) * 3
    code = (
        f"{fence}repl\n"
        'assert "fixture" in see(0, 2, "fixture")\n'
        'answer["content"] = "A"\n'
        'answer["ready"] = True\n'
        + fence
    )
    ids = root.tokenizer.encode(code, add_special_tokens=False)
    fake_service.root_replies.append((200, {"meta_info": {
        "finish_reason": {"type": "stop"}, "completion_tokens": len(ids),
        "output_token_logprobs": [[-0.5, token, ""] for token in ids],
    }}, 0))
    executable = Path(sys.executable).with_name("pmm")
    args = [
        executable, "ask", "--memory-dir", memory.memory_dir, "--video-id", "synthetic",
        "--question", "Which shape?", "--option", "A=Circle", "--option", "B=Square",
        "--root-url", fake_service.url, "--root-model", tokenizer_path,
        "--submodel-url", fake_service.url,
    ]
    monkeypatch.delenv("PYTHONPATH", raising=False)
    completed = subprocess.run(args, cwd=tmp_path, capture_output=True, check=True, timeout=30)
    result = json.loads(completed.stdout)
    assert (result["terminal"], result["letter"]) == ("submitted", "A")
    root_request, visual_request = fake_service.requests
    assert root_request[0] == "/generate" and visual_request[0] == "/v1/chat/completions"
    _, image, *_ = visual_request[1]["messages"][0]["content"]
    assert image["image_url"]["url"].startswith("data:image/png;base64,")
