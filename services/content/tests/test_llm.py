import asyncio
import json

import httpx
import pytest

from content_service.pipeline.llm import LLMClient, LLMEndpoint, LLMUnavailable, Turns

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}


def _endpoints(primary_key="secret-key"):
    return [
        LLMEndpoint("primary", "https://groq.test/openai/v1", "big", 5, primary_key, True),
        LLMEndpoint("fallback", "http://ollama.test/v1", "small", 5),
    ]


def _completion(content, finish="stop"):
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
    }


class FakeTime:
    def __init__(self):
        self.now = 1000.0
        self.slept: list[float] = []

    def clock(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def _client(handler, primary_key="secret-key", fake=None, endpoints=None):
    fake = fake or FakeTime()
    return LLMClient(
        endpoints or _endpoints(primary_key),
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        clock=fake.clock,
        sleep=fake.sleep,
    )


async def _ask(llm, **kw):
    return await llm.structured(
        system="sys", user="usr", schema_name="t", schema=SCHEMA, parse=lambda raw: raw, **kw
    )


async def test_primary_used_with_schema_and_auth():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_completion('{"ok": true}'))

    data, call = await _ask(_client(handler))
    assert data == {"ok": True}
    assert call.endpoint == "primary" and call.prompt_tokens == 10
    body = json.loads(seen[0].content)
    assert seen[0].url == "https://groq.test/openai/v1/chat/completions"
    assert seen[0].headers["authorization"] == "Bearer secret-key"
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert body["temperature"] == 0


async def test_short_rate_limit_is_retried_on_same_endpoint():
    calls = []
    fake = FakeTime()

    def handler(request):
        calls.append(request.url.host)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "2"})
        return httpx.Response(200, json=_completion('{"ok": true}'))

    _, call = await _ask(_client(handler, fake=fake))
    assert calls == ["groq.test", "groq.test"]
    assert call.endpoint == "primary"
    assert fake.slept == [2.0]


@pytest.mark.parametrize(
    "primary_response",
    [
        httpx.Response(429, headers={"retry-after": "3600"}),  # daily quota spent
        httpx.Response(500, text="boom"),
        httpx.Response(401, text="bad key"),
        httpx.Response(200, json=_completion("not json")),
        httpx.Response(200, json=_completion('{"ok": tr', finish="length")),
        httpx.Response(200, json={"unexpected": "shape"}),
    ],
)
async def test_falls_back_to_local_model(primary_response):
    def handler(request):
        if request.url.host == "groq.test":
            return primary_response
        return httpx.Response(200, json=_completion('```json\n{"ok": true}\n```'))

    data, call = await _ask(_client(handler))
    assert call.endpoint == "fallback"
    assert data == {"ok": True}  # code fences stripped


async def test_primary_without_key_is_skipped():
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        return httpx.Response(200, json=_completion('{"ok": true}'))

    _, call = await _ask(_client(handler, primary_key=""))
    assert hosts == ["ollama.test"] and call.endpoint == "fallback"


async def test_parse_errors_trigger_fallback_and_all_failing_raises():
    def handler(request):
        return httpx.Response(200, json=_completion('{"ok": "yes"}'))

    def strict(raw):
        if raw["ok"] is not True:
            raise ValueError("invalid")
        return raw

    llm = _client(handler)
    with pytest.raises(LLMUnavailable, match=r"primary.*fallback"):
        await llm.structured(system="s", user="u", schema_name="t", schema=SCHEMA, parse=strict)


async def test_only_restricts_endpoints():
    def handler(request):
        return httpx.Response(200, json=_completion('{"ok": true}'))

    _, call = await _ask(_client(handler), only={"fallback"})
    assert call.endpoint == "fallback"


def _limited(remaining_tokens: str, reset: str) -> dict[str, str]:
    return {
        "x-ratelimit-remaining-tokens": remaining_tokens,
        "x-ratelimit-reset-tokens": reset,
        "x-ratelimit-remaining-requests": "99",
        "x-ratelimit-reset-requests": "1m",
    }


async def test_waits_for_token_window_before_calling():
    fake = FakeTime()
    responses = iter(
        [
            httpx.Response(200, json=_completion('{"ok": true}'), headers=_limited("10", "7.5s")),
            httpx.Response(200, json=_completion('{"ok": true}'), headers=_limited("8000", "0s")),
        ]
    )
    llm = _client(lambda req: next(responses), fake=fake)
    await _ask(llm, max_wait=30)
    await _ask(llm, max_wait=30)  # 10 tokens left: wait for the 7.5 s reset, no 429 burned
    assert fake.slept == [7.5]


async def test_long_window_moves_to_next_endpoint_and_reports_retry_after():
    fake = FakeTime()
    primary_calls = []

    def handler(request):
        if request.url.host == "groq.test":
            primary_calls.append(1)
            return httpx.Response(
                200, json=_completion('{"ok": true}'), headers=_limited("0", "2m30s")
            )
        return httpx.Response(429, headers={"retry-after": "900"})

    llm = _client(handler, fake=fake)
    await _ask(llm)  # primary answers, then reports an empty token window for 150 s
    with pytest.raises(LLMUnavailable) as info:
        await _ask(llm, max_wait=60)
    assert len(primary_calls) == 1  # not called again: the window is too far away
    assert info.value.retry_after == 150.0  # the soonest of 150 s (primary) and 900 s
    assert fake.slept == []


async def test_truncated_output_is_flagged():
    def handler(request):
        return httpx.Response(200, json=_completion('{"ok": tr', finish="length"))

    with pytest.raises(LLMUnavailable) as info:
        await _ask(_client(handler))
    assert info.value.truncated is True


async def test_strict_json_truncation_400_is_flagged():
    message = (
        "max completion tokens reached before generating a valid document: the output was "
        "truncated to fit max_completion_tokens"
    )

    def handler(request):
        return httpx.Response(
            400, json={"error": {"message": message, "code": "json_validate_failed"}}
        )

    with pytest.raises(LLMUnavailable) as info:
        await _ask(_client(handler))
    assert info.value.truncated is True


async def test_other_400_is_not_truncation():
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "Failed to validate JSON."}})

    with pytest.raises(LLMUnavailable) as info:
        await _ask(_client(handler))
    assert info.value.truncated is False


async def test_extra_body_and_cached_tokens():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        body = _completion('{"ok": true}')
        body["usage"]["prompt_tokens_details"] = {"cached_tokens": 7}
        return httpx.Response(200, json=body)

    endpoints = [
        LLMEndpoint(
            "primary", "https://groq.test/v1", "gpt-oss", 5, "k", True, {"reasoning_effort": "low"}
        ),
    ]
    _, call = await _ask(_client(handler, endpoints=endpoints))
    assert seen[0]["reasoning_effort"] == "low"
    assert call.cached_tokens == 7


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        ("7.66s", 7.66),
        ("2m59.5s", 179.5),
        ("1h2m", 3720.0),
        ("120ms", 0.12),
        ("3", 3.0),
        ("", None),
        ("soon", None),
    ],
)
def test_duration_parsing(value, seconds):
    from content_service.pipeline.llm import _duration

    assert _duration(value) == (pytest.approx(seconds) if seconds is not None else None)


async def test_background_calls_leave_room_for_an_urgent_one():
    from content_service.pipeline.llm import background

    def handler(request: httpx.Request) -> httpx.Response:
        headers = {"x-ratelimit-remaining-tokens": "3500", "x-ratelimit-reset-tokens": "20s"}
        return httpx.Response(200, json=_completion('{"ok": true}'), headers=headers)

    fake = FakeTime()
    llm = _client(handler, fake=fake)
    await _ask(llm, max_wait=60)
    token = background.set(True)
    try:
        await _ask(llm, max_wait=60, max_tokens=4000)
    finally:
        background.reset(token)
    assert fake.slept == [20.0]  # 3,500 tokens are left, but an opened level may need them
    await _ask(llm, max_wait=60, max_tokens=4000)
    assert fake.slept == [20.0]  # the urgent call goes straight through


async def test_waits_only_until_enough_tokens_are_back():
    def handler(request: httpx.Request) -> httpx.Response:
        headers = _limited("500", "60s") | {"x-ratelimit-limit-tokens": "8000"}
        return httpx.Response(200, json=_completion('{"ok": true}'), headers=headers)

    fake = FakeTime()
    llm = _client(handler, fake=fake)
    await _ask(llm, max_wait=60)
    await _ask(llm, max_wait=60, max_tokens=8000)  # about 4,000 tokens; 125 come back a second
    assert fake.slept == [pytest.approx(28, abs=0.5)]


async def test_a_model_out_of_daily_quota_is_left_alone_until_it_is_back():
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.host)
        if request.url.host == "groq.test":
            return httpx.Response(429, headers={"retry-after": "900"}, text="tokens per day")
        return httpx.Response(200, json=_completion('{"ok": true}'))

    fake = FakeTime()
    llm = _client(handler, fake=fake)
    await _ask(llm)
    await _ask(llm)
    assert asked == ["groq.test", "ollama.test", "ollama.test"]
    fake.now += 901
    await _ask(llm)
    assert asked[3] == "groq.test"


@pytest.mark.parametrize("broken", ['{"a": NaN}', '{"a": "\\ud83d"}', '{"a": "\\ud83d'])
async def test_an_answer_that_is_not_strict_json_goes_to_the_next_model(broken):
    def handler(request: httpx.Request) -> httpx.Response:
        bad = request.url.host == "groq.test"
        return httpx.Response(200, json=_completion(broken if bad else '{"ok": true}'))

    data, call = await _ask(_client(handler))
    assert data == {"ok": True} and call.endpoint != "primary"


def _two_models(handler, fake):
    hosted = [
        LLMEndpoint(name, f"https://{name}.test/v1", name, 5, "key", requires_key=True)
        for name in ("primary", "secondary")
    ]
    local = LLMEndpoint("fallback", "http://ollama.test/v1", "local", 5)
    return _client(handler, fake=fake, endpoints=[*hosted, local])


async def test_a_model_with_room_goes_before_one_that_would_wait():
    def handler(request: httpx.Request) -> httpx.Response:
        busy = request.url.host == "primary.test"
        headers = _limited("10" if busy else "8000", "40s" if busy else "0s")
        return httpx.Response(200, json=_completion('{"ok": true}'), headers=headers)

    fake = FakeTime()
    llm = _two_models(handler, fake)
    used = [(await _ask(llm, max_wait=60))[1].endpoint for _ in range(3)]
    assert used == ["primary", "secondary", "secondary"] and fake.slept == []
    fake.now += 41
    assert (await _ask(llm, max_wait=60))[1].endpoint == "primary"


async def test_the_slow_local_model_never_goes_first():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_completion('{"ok": true}'), headers=_limited("10", "4s"))

    fake = FakeTime()
    llm = _two_models(handler, fake)
    used = [(await _ask(llm, max_wait=60))[1].endpoint for _ in range(3)]
    assert used == ["primary", "secondary", "primary"] and fake.slept == [4.0]


async def test_calls_started_together_do_not_count_on_the_same_tokens():
    """8,000 tokens a minute hold one call of about 5,000: the second goes to the other model."""
    headers = _limited("8000", "0s") | {"x-ratelimit-limit-tokens": "8000"}

    async def handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0)
        return httpx.Response(200, json=_completion('{"ok": true}'), headers=headers)

    llm = _two_models(handler, FakeTime())
    for endpoint in ("primary", "secondary"):
        await _ask(llm, only={endpoint})
    both = await asyncio.gather(*(_ask(llm, max_wait=60, max_tokens=10_000) for _ in range(2)))
    assert sorted(call.endpoint for _, call in both) == ["primary", "secondary"]


def _refused(text: str) -> httpx.Response:
    error = {"code": "json_validate_failed", "message": "no match", "failed_generation": text}
    return httpx.Response(400, json={"error": error})


async def test_an_answer_refused_for_its_form_is_judged_by_our_own_check():
    hosts = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return _refused('{"ok": true}')

    data, call = await _ask(_client(handler))
    assert data == {"ok": True} and call.endpoint == "primary" and len(hosts) == 1
    assert call.prompt_tokens > 0 or call.completion_tokens > 0


@pytest.mark.parametrize("text", ['{"ok": tr', "", "[1]", "Sorry, I cannot"])
async def test_a_refused_answer_that_is_broken_goes_to_the_next_model(text):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "groq.test":
            return _refused(text)
        return httpx.Response(200, json=_completion('{"ok": true}'))

    _, call = await _ask(_client(handler))
    assert call.endpoint == "fallback"


async def test_a_learner_waiting_goes_before_the_background():
    from content_service.pipeline.llm import background

    headers = _limited("0", "10s")  # no limit given: everyone wakes when the window resets
    order: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        order.append(json.loads(request.content)["messages"][1]["content"])
        return httpx.Response(200, json=_completion('{"ok": true}'), headers=headers)

    class Overlapping(FakeTime):
        async def sleep(self, seconds: float) -> None:
            until = self.now + seconds
            for _ in range(5):  # the other call starts waiting meanwhile
                await asyncio.sleep(0)
            self.now = max(self.now, until)

    llm = _client(handler, fake=Overlapping())
    await _ask(llm)

    async def quiet() -> None:
        background.set(True)
        await _ask_as(llm, "background")

    jobs = [asyncio.create_task(quiet()), asyncio.create_task(_ask_as(llm, "learner"))]
    await asyncio.gather(*jobs)
    assert order == ["usr", "learner", "background"] and llm.waiting == 0


async def _ask_as(llm, user):
    return await llm.structured(
        system="sys", user=user, schema_name="t", schema=SCHEMA, parse=lambda raw: raw, max_wait=90
    )


async def test_the_local_model_serves_the_reader_first():
    async def no_wait(_: float) -> None:
        await asyncio.sleep(0)

    turns, order = Turns(no_wait), []

    async def call(name: str, rank: int) -> None:
        async with turns.turn(rank):
            order.append(name)
            await asyncio.sleep(0.01)

    tasks = [asyncio.create_task(call("running", 0))]
    await asyncio.sleep(0)
    for name, rank in (("later page", 2), ("quiz", 1), ("erased", 0), ("page being read", 0)):
        tasks.append(asyncio.create_task(call(name, rank)))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    tasks[3].cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    assert order == ["running", "page being read", "quiz", "later page"]
    assert not turns.busy and not turns.queue
