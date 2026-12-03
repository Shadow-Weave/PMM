import json
import shutil
import subprocess
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock, Thread

import pytest

from pmm import MemoryStore, Question, Submodel


class CharacterTokenizer:
    end_id = 0
    end_token = "<|im_end|>"

    def encode(self, text, *, add_special_tokens=False):
        parts = text.split(self.end_token)
        tokens = [ord(char) + 1 for char in parts[0]]
        for part in parts[1:]:
            tokens.append(self.end_id)
            tokens.extend(ord(char) + 1 for char in part)
        return tokens

    def decode(self, ids, *, skip_special_tokens=False):
        return "".join(
            self.end_token if token == self.end_id else chr(token - 1) for token in ids
        )

    def convert_tokens_to_ids(self, token):
        assert token == self.end_token
        return self.end_id

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, return_dict, enable_thinking
    ):
        assert tokenize and not return_dict and not enable_thinking
        rendered = "".join(
            f"<|im_start|>{message['role']}\n{message['content']}{self.end_token}\n"
            for message in messages
        )
        if add_generation_prompt:
            rendered += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return self.encode(rendered)


class ScriptedRoot:
    tokenizer = CharacterTokenizer()

    def __init__(self, replies):
        self.replies = deque(replies)
        self.requests = []

    async def generate(self, input_ids, max_new_tokens, deadline):
        assert time.monotonic() < deadline
        self.requests.append((input_ids, max_new_tokens))
        reply = self.replies.popleft()
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            return self.tokenizer.encode(reply)
        return reply


@pytest.fixture
def scripted_root():
    return ScriptedRoot


@pytest.fixture
def question():
    return Question("synthetic-1", "synthetic", "Which shape?", {"A": "Circle", "B": "Square"})


@pytest.fixture
def memory(tmp_path):
    memory_dir = tmp_path / "memory"
    clips = memory_dir / "contexts"
    clips.mkdir(parents=True)
    context = {
        "video": {"id": "synthetic", "duration_s": 4.0},
        "asr": [{"t0": 0.5, "t1": 1.0, "text": "A bell rings."}],
        "caption_10s": [
            {"t0": 0.0, "t1": 2.0, "text": "A small circle."},
            {"t0": 2.0, "t1": 4.0, "text": "A small square."},
        ],
    }
    (clips / "synthetic.json").write_text(json.dumps(context), encoding="utf-8")
    (clips / "synthetic.clips.json").write_text(
        json.dumps([{"path": "synthetic/clip.mp4", "t0": 0.0, "t1": 4.0}]), encoding="utf-8"
    )
    return MemoryStore(memory_dir)


@pytest.fixture
def video(memory):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate the synthetic video")
    file = memory.videos_dir / "synthetic" / "clip.mp4"
    file.parent.mkdir(parents=True)
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "testsrc2=size=64x48:rate=4", "-t", "4", "-c:v", "mpeg4", str(file),
        ],
        check=True,
    )
    return file


@pytest.fixture
def fake_service():
    class Service:
        requests = []
        root_replies = deque()
        lock = Lock()

    service = Service()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with service.lock:
                service.requests.append((self.path, body))
                if self.path == "/generate":
                    status, response, delay = service.root_replies.popleft()
            if self.path == "/generate":
                if delay:
                    time.sleep(delay)
            elif self.path == "/abort_request":
                status, response = 200, {}
            elif self.path == "/v1/chat/completions":
                prompt = body["messages"][0]["content"]
                if isinstance(prompt, list):
                    prompt = prompt[0]["text"]
                if prompt == "slow":
                    time.sleep(0.05)
                if prompt == "bad" or prompt.endswith(" bad"):
                    status, response = 400, {
                        "error": {"message": "synthetic failure"},
                        "usage": {"prompt_tokens": 3, "completion_tokens": 0},
                    }
                else:
                    status, response = 200, {
                        "id": "synthetic",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body["model"],
                        "choices": [{"index": 0, "message": {
                            "role": "assistant", "content": prompt,
                        }, "finish_reason": "stop"}],
                        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                    }
            else:
                status, response = 404, {}
            payload = json.dumps(response).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            try:
                self.wfile.write(payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        service.url = f"http://127.0.0.1:{server.server_port}"
        service.submodel = Submodel(service.url)
        yield service
        server.shutdown()
        thread.join(timeout=5)
