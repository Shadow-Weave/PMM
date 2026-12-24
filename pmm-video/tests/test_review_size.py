"""The writer, public frames and both inspection paths use independent sizes."""

import base64
import io
import json
import random

import av
import httpx
import pytest
from PIL import Image

from pmm_video import PMM, PMMError, cloud, media


def _video(path, size):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=1)
        codec = stream.codec_context
        codec.width, codec.height = size
        codec.pix_fmt = "yuv420p"
        frame = av.VideoFrame.from_image(Image.new("RGB", size, "orange"))
        for packet in stream.encode(frame) + stream.encode():
            container.mux(packet)
    return path


def _size(png):
    with Image.open(io.BytesIO(png)) as image:
        return image.size


@pytest.mark.parametrize("size", [0, -1, True, 1.5, 2049, None])
def test_invalid_see_max_size(size):
    with pytest.raises(ValueError, match="see_max_size"):
        PMM(see_max_size=size)


@pytest.mark.parametrize("size", [1, 2048])
def test_see_max_size_endpoints(size):
    assert PMM(see_max_size=size).see_max_size == size


def test_review_sizes_and_cache(tmp_path, monkeypatch):
    path = _video(tmp_path / "wide.mp4", (1280, 720))
    viewed = []

    def inspect(self, frames, question):
        viewed.append(_size(frames[0][1]))
        return "orange"

    async def ainspect(self, frames, question):
        return inspect(self, frames, question)

    async def root(self, request, **kw):
        fence = chr(96) * 3
        code = 'answer["content"] = see(0, 1, "Color?")\nanswer["ready"] = True'
        message = {"content": f"{fence}repl\n{code}\n{fence}"}
        return httpx.Response(200, json={"choices": [{"message": message, "finish_reason": "stop"}]})

    monkeypatch.setattr(cloud.Operations, "caption", inspect)
    monkeypatch.setattr(cloud.Operations, "inspect", inspect)
    monkeypatch.setattr(cloud.Operations, "ainspect", ainspect)
    monkeypatch.setattr(httpx.AsyncClient, "send", root)
    opts = dict(cache_dir=tmp_path, api_key="fixture", notice=lambda _: None)
    agent = PMM(**opts)
    clip = agent.load(path, asr=False)
    assert viewed == [(512, 288)]
    assert agent.see_max_size == 512
    assert _size(clip.frames(0, 1)[0].png) == (512, 288)
    assert clip.see(0, 1) == "orange"
    assert clip.ask("Color?").answer == "orange"
    other = PMM(**opts, see_max_size=1024)
    again = other.load(path, asr=False)
    assert _size(again.frames(0, 1)[0].png) == (1024, 576)
    assert again.see(0, 1) == "orange"
    assert again.ask("Color?").answer == "orange"
    combined = other.combine(wide=clip, second=again)
    assert _size(combined.frames(0, 1, source="wide")[0].png) == (1024, 576)
    assert viewed == [(512, 288)] * 3 + [(1024, 576)] * 2


@pytest.mark.parametrize("size,expected", [((96, 64), (96, 64)), ((720, 1280), (576, 1024))])
def test_no_upscale_and_long_edge(tmp_path, size, expected):
    path = _video(tmp_path / "clip.mp4", size)
    [(t, png)] = media.sample(path, 0, 1, max_size=1024)
    assert t == 0 and _size(png) == expected


def test_transport_preserves_resolution_and_timestamps(monkeypatch):
    stream = io.BytesIO()
    Image.frombytes("RGB", (256, 256), random.Random(9).randbytes(256**2 * 3)).save(stream, "PNG")
    png = stream.getvalue()
    frames = [(0, png), (1.25, png)]
    with PMM(api_key="fixture")._operations() as ops:
        call = ops._task("submodel", "Inspect.", "What?", frames)
        parts = call.params["json"]["messages"][-1]["content"]
        assert parts[2]["image_url"]["url"] == "data:image/png;base64," + base64.b64encode(png).decode()
        monkeypatch.setitem(cloud._BODY_LIMIT, "deepseek", 150_000)
        call = ops._task("submodel", "Inspect.", "What?", frames)
        assert len(json.dumps(call.params["json"])) < 150_000
        parts = call.params["json"]["messages"][-1]["content"]
        assert [x["text"] for x in parts[1::2]] == ["Frame at 0.000s", "Frame at 1.250s"]
        for part in parts[2::2]:
            prefix, data = part["image_url"]["url"].split(",")
            assert prefix == "data:image/jpeg;base64"
            assert _size(base64.b64decode(data)) == (256, 256)
        monkeypatch.setitem(cloud._BODY_LIMIT, "deepseek", 4096)
        with pytest.raises(PMMError) as error:
            ops.inspect(frames, "What?")
        assert error.value.code == "payload_limit" and ops.usage["api_calls"] == 0
