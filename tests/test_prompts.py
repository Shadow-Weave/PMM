import asyncio
from dataclasses import replace
import hashlib
import json
import time

import pytest

from pmm import MemoryStore, Settings
from pmm.sandbox import open_session


@pytest.mark.parametrize(
    "query_time,digest,record_counts",
    [
        (None, "3506b3bffb307689505388761919b28c46072da6775c1b9ff29b6783b356629c", (1, 2)),
        (0.0, "516c1c8bd224882970859f18c8ac9e79f300df6ea220c954da4cb0aa3d212828", (0, 0)),
        (2.0, "b7fb50226639a6a77eb154e90fbb8bc7480cdf4d85dd7d65854075e6c351da77", (1, 1)),
    ],
)
def test_initial_messages_match_legacy_bytes(memory, question, fake_service, query_time, digest, record_counts):
    # Legacy fingerprints keep the full frozen prompts out of the test fixtures.
    async def initialize():
        async with open_session(
            replace(question, query_time=query_time), memory=memory,
            submodel=fake_service.submodel, settings=Settings(), frame_cache=None,
            deadline=time.monotonic() + 15,
        ) as session:
            return session.initial_messages

    messages = asyncio.run(initialize())
    assert [message["role"] for message in messages] == ["system", "user", "user"]
    encoded = json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode()
    assert hashlib.sha256(encoded).hexdigest() == digest
    context, clips = memory.load(question.video_id, query_time)
    assert list(context) == ["video", "asr", "caption_10s"]
    assert (len(context["asr"]), len(context["caption_10s"])) == record_counts
    assert clips[0].path == memory.videos_dir / "synthetic/clip.mp4"
    assert (clips[0].t0, clips[0].t1) == (0.0, 4.0)
    if query_time is not None:
        assert context["video"]["now_s"] == query_time


def test_explicit_video_root_and_relative_clips(memory, tmp_path):
    store = MemoryStore(memory.memory_dir, tmp_path / "video-source")
    _, clips = store.load("synthetic")
    assert clips[0].path == tmp_path / "video-source/synthetic/clip.mp4"
    for path in (str(tmp_path), "../not-a-clip.mp4", "."):
        with pytest.raises(ValueError):
            store.clip_path(path)
