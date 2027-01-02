import json

import httpx
import pytest

from content_service.pipeline.llm import LLMClient, LLMEndpoint, LLMUnavailable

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


def _client(handler, primary_key="secret-key"):
    return LLMClient(
        _endpoints(primary_key), httpx.AsyncClient(transport=httpx.MockTransport(handler))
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


async def test_short_rate_limit_is_retried_on_same_endpoint(monkeypatch):
    calls = []

    async def no_sleep(_):
        return None

    monkeypatch.setattr("content_service.pipeline.llm.asyncio.sleep", no_sleep)

    def handler(request):
        calls.append(request.url.host)
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after": "2"})
        return httpx.Response(200, json=_completion('{"ok": true}'))

    _, call = await _ask(_client(handler))
    assert calls == ["groq.test", "groq.test"]
    assert call.endpoint == "primary"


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
