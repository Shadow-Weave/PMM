"""The SDK must establish the destination and budget before sending data."""

import io
import json
import threading
import wave
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from pmm_video import PMM, Model, PMMError


def test_direct_and_factory_urls_have_the_same_path():
    assert Model("local", "x", "http://localhost:8080/v1/") == Model.local(
        "http://localhost:8080/v1", "x"
    )
    assert Model("compatible", "x", "https://example.org/v1///") == Model.compatible(
        "https://example.org/v1", "x"
    )
    assert (
        Model("deepseek", "deepseek-flash", "https://api.deepseek.com/v1/").base_url
        == "https://api.deepseek.com/v1"
    )
    with pytest.raises(ValueError):
        Model("deepseek", "x", "https://example.org/v1/")


def fake_http(monkeypatch, handler):
    client = httpx.Client

    def factory(**options):
        assert not options["trust_env"] and not options["follow_redirects"]
        return client(transport=httpx.MockTransport(handler), **options)

    async_client = httpx.AsyncClient

    def async_factory(**options):
        assert not options["trust_env"] and not options["follow_redirects"]
        return async_client(transport=httpx.MockTransport(handler), **options)

    monkeypatch.setattr(httpx, "Client", factory)
    monkeypatch.setattr(httpx, "AsyncClient", async_factory)


def chat(text="ok", usage=None):
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": "stop", "message": {"content": text}}],
            "usage": usage,
        },
    )


def test_isolated_credentials_and_deferred_auth(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "env-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "other-secret")
    calls = []

    def send(request):
        calls.append((request.url.host, request.headers.get("authorization")))
        assert b"secret" not in request.content
        return chat()

    fake_http(monkeypatch, send)
    agent = PMM(
        api_key="explicit-secret",
        submodel=Model.compatible("https://test.invalid/v1", "m", vision=True),
        notice=lambda _: None,
    )
    assert not calls
    with agent._operations() as ops:
        assert ops.chat("root", [{"role": "user", "content": "question"}]) == "ok"
        assert ops.inspect([(0.0, b"image")], "look") == "ok"
    assert calls == [
        ("api.deepseek.com", "Bearer explicit-secret"),
        ("test.invalid", None),
    ]
    assert "secret" not in repr(agent.roles)


@pytest.mark.parametrize(
    "url",
    [
        "http://test.invalid",
        "https://key@host",
        "file:///tmp",
        "https://host?k=x",
        "https://host#key",
        "http://localhost.invalid",
    ],
)
def test_invalid_origin(url):
    with pytest.raises(ValueError):
        Model.compatible(url, "m")


def test_shared_limit(monkeypatch):
    calls = []

    def send(request):
        calls.append(1)
        return chat(usage={"prompt_tokens": 6})

    fake_http(monkeypatch, send)
    barrier = threading.Barrier(5)
    with PMM(
        api_key="test", max_requests=3, notice=lambda _: None
    )._operations() as ops:

        def attempt(_):
            barrier.wait()
            try:
                return ops.text("subtask")
            except PMMError as exc:
                return exc.code

        with ThreadPoolExecutor(max_workers=5) as pool:
            actual = list(pool.map(attempt, range(5)))
        assert actual.count("ok") == len(calls) == 3
        assert actual.count("request_limit") == 2
        assert ops.usage["input_tokens"] == 18
        assert ops.usage["output_tokens"] is None


@pytest.mark.parametrize("status,n", [(401, 1), (403, 1), (429, 2), (503, 2), (307, 1)])
def test_failed_request_not_replayed_indiscriminately(monkeypatch, status, n):
    def send(request):
        return httpx.Response(
            status, text="do-not-echo", headers={"location": "https://bad.invalid"}
        )

    fake_http(monkeypatch, send)
    with PMM(api_key="test", notice=lambda _: None)._operations() as ops:
        with pytest.raises(PMMError) as failure:
            ops.text("private")
        assert "do-not-echo" not in str(failure.value)
        assert failure.value.to_dict()["retryable"] is (status in (429, 503))
        assert ops.usage["api_calls"] == n
        assert ops.usage["roles"]["submodel"]["failed"] == n
        assert ops.usage["roles"]["submodel"]["retries"] == n - 1


def test_oa_responses_and_audio(monkeypatch):
    requests = []

    def send(r):
        requests.append(r)
        assert r.headers["authorization"] == "Bearer custom"
        if r.url.path == "/v1/audio/transcriptions":
            assert b"gpt-transcribe" in r.content
            return httpx.Response(200, json={"text": "speech"})
        assert r.url.path == "/v1/responses"
        data = json.loads(r.content)
        assert data["store"] is False
        assert data["input"][-1]["content"][-1]["type"] == "input_image"
        return httpx.Response(
            200,
            json={
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "answer"}],
                    }
                ],
                "usage": {"input_tokens": 3, "output_tokens": 2},
            },
        )

    fake_http(monkeypatch, send)
    with PMM(
        provider="openai", api_key="custom", notice=lambda _: None
    )._operations() as ops:
        assert ops.inspect([(0.0, b"png")], "look") == "answer"
        pcm = io.BytesIO()
        with wave.open(pcm, "wb") as wf:
            wf.setparams((1, 2, 16000, 0, "NONE", ""))
            wf.writeframes(bytes(32000))
        assert ops.transcribe(pcm.getvalue()) == "speech"
        with pytest.raises(PMMError, match="PCM WAV"):
            ops.transcribe(b"RIFF")
        assert len(requests) == 2


def test_preflight_catches_unsupported_writer_or_audio():
    cfg = Model.compatible("http://127.0.0.1:8000/v1", "test")
    with PMM(writer=cfg, asr=cfg, notice=lambda _: None)._operations() as ops:
        for writer, audio in [(True, False), (False, True)]:
            with pytest.raises(PMMError, match="support"):
                ops.preflight(writer=writer, asr=audio)
        assert ops.usage["api_calls"] == 0


def test_preview_never_requires_a_valid_key(monkeypatch, video, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", " example ")

    def blocked(_):
        pytest.fail("A preview cannot send HTTP requests")

    fake_http(monkeypatch, blocked)
    agent = PMM(cache_dir=tmp_path)
    assert agent.preview(video)["api_calls"] == 0
    assert not (tmp_path / "pmm-v2").exists()
    with pytest.raises(PMMError) as exc:
        agent.load(video)
    assert exc.value.code == "credentials"


@pytest.mark.parametrize("mode", ["root", "text_batch", "deadline"])
def test_reader_cancellation_releases_inflight_requests(monkeypatch, memory, mode):
    import asyncio

    from pmm_video import Limits

    active = 0
    calls = []
    entered = asyncio.Event()

    async def send(request):
        nonlocal active
        calls.append(request)
        if len(calls) == 1 and mode == "text_batch":
            return chat("```repl\nprint(llm_query_batched(['a','b','c','d']))\n```")
        active += 1
        if active == (2 if mode == "text_batch" else 1):
            entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            active -= 1

    fake_http(monkeypatch, send)

    async def run():
        clip = PMM(
            api_key="mock",
            max_concurrency=2,
            limits=Limits(question_s=0.15 if mode == "deadline" else 5),
        ).load_memory(memory.memory_dir)
        task = asyncio.create_task(clip.aask("q"))
        await asyncio.wait_for(entered.wait(), timeout=2)
        if mode == "deadline":
            with pytest.raises(PMMError) as exc:
                await task
            assert exc.value.code == "timeout"
        else:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert active == 0
        assert (
            clip.last_usage["api_calls"]
            == len(calls)
            == (3 if mode == "text_batch" else 1)
        )
        assert clip.last_usage["failed"] == (2 if mode == "text_batch" else 1)

    asyncio.run(run())


def test_usage_counts_inflight_sends(monkeypatch):
    started = threading.Event()
    finish = threading.Event()

    def send(request):
        started.set()
        assert finish.wait(timeout=5)
        return chat(usage={"prompt_tokens": 6, "completion_tokens": 2})

    fake_http(monkeypatch, send)
    with (
        PMM(api_key="test")._operations() as ops,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pending = pool.submit(ops.text, "test")
        try:
            assert started.wait(timeout=1)
            assert ops.usage["api_calls"] == 1
            assert ops.usage["input_tokens"] is None
        finally:
            finish.set()
        assert pending.result() == "ok"
        assert ops.usage["api_calls"] == 1 and ops.usage["input_tokens"] == 6


def test_deadline_during_notice_does_not_count_an_unsent_request(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from pmm_video import cloud

    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(cloud, "time", SimpleNamespace(monotonic=lambda: clock.now))
    sent, notices = [], []

    def notice(message):
        notices.append(message)
        clock.now = 2

    def send(request):
        sent.append(request)
        return chat()

    fake_http(monkeypatch, send)

    async def run():
        agent = PMM(api_key="fixture-key", max_requests=1, notice=notice)
        with agent._operations() as ops:
            async with ops.reader_client():
                ops.deadline = 1
                with pytest.raises(PMMError) as error:
                    await ops.atext("question")
                assert error.value.code == "timeout"
                assert ops.usage["api_calls"] == 0 and not sent
                ops.deadline = 3
                assert await ops.atext("question") == "ok"
                assert ops.usage["api_calls"] == len(sent) == 1
        assert len(notices) == 1

    asyncio.run(run())


def test_notice_can_cancel_before_dispatch_without_using_the_budget(monkeypatch):
    import asyncio

    sent = []

    def notice(_):
        asyncio.current_task().cancel()

    def send(request):
        sent.append(request)
        return chat()

    fake_http(monkeypatch, send)

    async def run():
        agent = PMM(api_key="fixture-key", max_requests=1, notice=notice)
        with agent._operations() as ops:
            async with ops.reader_client():
                pending = asyncio.create_task(ops.atext("cancelled question"))
                with pytest.raises(asyncio.CancelledError):
                    await pending
                assert ops.usage["api_calls"] == 0 and not sent
                assert await ops.atext("next question") == "ok"
                assert ops.usage["api_calls"] == len(sent) == 1

    asyncio.run(run())


@pytest.mark.parametrize("cap", [1, 2])
def test_question_retry_uses_the_same_budget(monkeypatch, memory, cap):
    attempts = []

    def send(request):
        attempts.append(request)
        if len(attempts) == 1:
            return httpx.Response(429, text="sensitive retry details")
        return chat("```repl\nanswer['content']='ok'\nanswer['ready']=True\n```")

    fake_http(monkeypatch, send)
    clip = PMM(api_key="mock", max_requests=cap).load_memory(memory.memory_dir)
    if cap == 1:
        with pytest.raises(PMMError) as exc:
            clip.ask("q")
        assert exc.value.code == "request_limit"
    else:
        assert clip.ask("q").answer == "ok"
    assert len(attempts) == clip.last_usage["api_calls"] == cap
    assert clip.last_usage["retries"] == cap - 1 and clip.last_usage["failed"] == 1


@pytest.mark.parametrize(
    "model, close",
    [
        (Model.compatible("http://127.0.0.1:8000/v1", "m"), True),
        (Model.local("http://localhost:8000/v1", "m"), True),
        (Model.compatible("https://example.invalid/v1", "m"), False),
        (Model.local("https://localhost:8000/v1", "m"), False),
        (Model.deepseek(api_key="fake"), False),
    ],
)
def test_connection_policy_for_forwarded_http(monkeypatch, model, close):
    import asyncio

    seen = []

    def send(request):
        seen.append(request.headers.get("connection", "").lower() == "close")
        return chat()

    fake_http(monkeypatch, send)
    messages = [{"role": "user", "content": "hello"}]
    agent = PMM(root=model, max_retries=0, notice=lambda _: None)

    async def read(ops):
        async with ops.reader_client():
            for _ in range(2):
                assert await ops.achat("root", messages) == "ok"

    with agent._operations() as ops:
        assert ops.chat("root", messages) == "ok"
        asyncio.run(read(ops))
        assert ops.usage["api_calls"] == 3 and ops.usage["retries"] == 0
    assert seen == [close] * 3


def test_client_cookies_do_not_cross_service_boundaries(monkeypatch):
    import asyncio

    calls = []

    def send(request):
        calls.append((request.url.port, request.headers.get("cookie")))
        response = chat()
        response.headers["set-cookie"] = "session=opaque; Path=/"
        return response

    fake_http(monkeypatch, send)
    agent = PMM(
        root=Model.local("http://127.0.0.1:8101/v1", "root"),
        submodel=Model.local("http://127.0.0.1:8102/v1", "sub"),
        notice=lambda _: None,
    )
    messages = [{"role": "user", "content": "hello"}]

    async def run(ops):
        async with ops.reader_client():
            await ops.achat("root", messages)
            await ops.atext("hello")
            await ops._abort("example")

    with agent._operations() as ops:
        ops.chat("root", messages)
        ops.text("hello")
        asyncio.run(run(ops))

    assert calls == [(port, None) for port in (8101, 8102, 8101, 8102, 8101)]


@pytest.mark.parametrize(
    "incoming,outgoing,code",
    [
        (50, 256, "output_limit"),
        (4999, 32, "token_limit"),
        (60000, 20, "context_limit"),
    ],
)
def test_reported_usage_can_disqualify_complete_output(
    monkeypatch, memory, incoming, outgoing, code
):
    from pmm_video import Limits

    def send(request):
        content = '```repl\nanswer["content"]="done"\nanswer["ready"]=True\n```'
        return chat(content, {"prompt_tokens": incoming, "completion_tokens": outgoing})

    fake_http(monkeypatch, send)
    limits = Limits(total_tokens=5000, context_tokens=8192, generation_tokens=128)
    agent = PMM(api_key="example", limits=limits, notice=lambda _: None)
    clip = agent.load_memory(memory.memory_dir)
    with pytest.raises(PMMError) as exc:
        clip.ask("Ready?")
    assert exc.value.code == code
    usage = exc.value.usage
    assert usage["failed"] == usage["api_calls"] == 1
    assert (usage["input_tokens"], usage["output_tokens"]) == (incoming, outgoing)


def test_reject_unsupported_interpreter_limits_at_configuration_time():
    from pmm_video import Limits

    for invalid in (1024**2 + 1, 10**400):
        with pytest.raises(ValueError):
            Limits(observation_chars=invalid)


def test_local_asr_passes_pcm_to_whisper_without_a_second_decode(monkeypatch, tmp_path):
    import struct
    from types import SimpleNamespace

    np = pytest.importorskip("numpy")

    def transcribe(samples, *, vad_filter):
        assert vad_filter
        assert isinstance(samples, np.ndarray) and samples.dtype == np.float32
        assert list(samples) == [-1.0, 0.25, 0.0]
        return [SimpleNamespace(text=" test ")], None

    audio = io.BytesIO()
    with wave.open(audio, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(struct.pack("<hhh", -32768, 8192, 0))
    agent = PMM(asr=Model.whisper(tmp_path))
    monkeypatch.setattr(
        agent, "_whisper", lambda: SimpleNamespace(transcribe=transcribe)
    )
    with agent._operations() as ops:
        assert ops.transcribe(audio.getvalue()) == "test"
        assert ops.usage["api_calls"] == 0 and ops.usage["local_calls"] == 1
        role = ops.usage["roles"]["asr"]
        assert role["audio_seconds"] == pytest.approx(3 / 16000)
        assert role["elapsed_seconds"] >= 0 and role["input_tokens"] is None


@pytest.mark.parametrize(
    "proxy",
    [
        "http://test.invalid:123",
        "https://127.0.0.1:443",
        "http://127.0.0.1",
        "http://user:passwd@localhost:123",
        "http://127.0.0.1:123/path",
        "http://127.0.0.1:123?data",
    ],
)
def test_proxy_requires_an_explicit_credential_free_loopback_origin(proxy):
    with pytest.raises(ValueError):
        Model.openai(proxy=proxy)
    with pytest.raises(ValueError):
        Model("local", "m", "http://localhost:8000", proxy="http://localhost:123")


def test_connect_proxy_stays_with_its_selected_role(monkeypatch, tmp_path, video):
    import asyncio

    proxy = "http://127.0.0.1:8109"
    monkeypatch.setenv("HTTPS_PROXY", "http://example.invalid")
    local = Model.local("http://127.0.0.1:8172/v1", "vision", vision=True)
    cloud = Model.openai(api_key="one-account", proxy=proxy)
    agent = PMM(
        provider=cloud, submodel=local, cache_dir=tmp_path, notice=lambda _: None
    )
    roles = agent.preview(video)["services"]
    assert roles["writer"]["loopback_proxy"] is True
    assert roles["submodel"]["loopback_proxy"] is False
    checked = []

    def factory(cls):
        def init(**options):
            assert not options["trust_env"] and not options["follow_redirects"]
            configured = options.pop("proxy", None)

            def send(request):
                checked.append(request.url.host)
                if request.url.host == "api.openai.com":
                    assert request.headers["authorization"] == "Bearer one-account"
                    assert configured == proxy
                    body = json.loads(request.content)
                    expected = "none" if len(checked) == 1 else "low"
                    assert body["reasoning"]["effort"] == expected
                    return httpx.Response(
                        200,
                        json={
                            "status": "completed",
                            "output": [
                                {
                                    "type": "message",
                                    "content": [{"type": "output_text", "text": "ok"}],
                                }
                            ],
                        },
                    )
                assert request.url.host == "127.0.0.1"
                assert configured is None and "authorization" not in request.headers
                return chat()

            return cls(transport=httpx.MockTransport(send), **options)

        return init

    monkeypatch.setattr(httpx, "Client", factory(httpx.Client))
    monkeypatch.setattr(httpx, "AsyncClient", factory(httpx.AsyncClient))

    async def read(ops):
        async with ops.reader_client():
            await ops.achat("root", [{"role": "user", "content": "question"}])
            await ops.atext("detail")

    with agent._operations() as ops:
        ops.caption([(0, b"test")], "")
        ops.text("detail")
        asyncio.run(read(ops))
    assert checked == ["api.openai.com", "127.0.0.1"] * 2


def test_payload_limit_stops_before_charging_or_sending(monkeypatch):
    from pmm_video import cloud

    fake_http(monkeypatch, lambda _: pytest.fail("Oversized HTTP request was sent"))
    monkeypatch.setitem(cloud._BODY_LIMIT, "deepseek", 100)
    agent = PMM(api_key="example", max_requests=1)
    with agent._operations() as ops:
        with pytest.raises(PMMError) as caught:
            ops.inspect([(0, b"test")], "Inspect.")
        assert caught.value.code == "payload_limit"
        assert ops.usage["api_calls"] == 0
