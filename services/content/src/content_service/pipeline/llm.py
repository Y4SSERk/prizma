"""Structured JSON from any OpenAI-compatible chat endpoint, with an ordered fallback chain.

Primary: a free hosted tier (Groq by default). Fallback: local Ollama. Both speak the same
``/chat/completions`` protocol, so one small httpx client covers them; no vendor SDK.
"""

import asyncio
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import httpx
import orjson

log = logging.getLogger(__name__)

T = TypeVar("T")

MAX_INLINE_RETRY_AFTER = 5.0  # seconds; longer waits go straight to the next endpoint


class LLMUnavailable(Exception):
    """Every endpoint in the chain failed (quota, network, invalid output)."""


class EndpointError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class LLMEndpoint:
    name: str
    base_url: str
    model: str
    timeout_seconds: float
    api_key: str = ""
    requires_key: bool = False

    @property
    def usable(self) -> bool:
        return bool(self.base_url and self.model) and (self.api_key or not self.requires_key)


@dataclass(frozen=True, slots=True)
class LLMCall:
    endpoint: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float


class LLMClient:
    def __init__(self, endpoints: list[LLMEndpoint], client: httpx.AsyncClient) -> None:
        self.endpoints = endpoints
        self.client = client

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema_name: str,
        schema: dict[str, Any],
        parse: Callable[[Any], T],
        max_tokens: int = 4096,
        only: set[str] | None = None,
    ) -> tuple[T, LLMCall]:
        """Return the first endpoint's schema-valid answer; ``parse`` validates (and may raise).
        ``only`` restricts the chain to the named endpoints."""
        errors: list[str] = []
        for endpoint in self.endpoints:
            if only is not None and endpoint.name not in only:
                continue
            if not endpoint.usable:
                errors.append(f"{endpoint.name}: not configured")
                continue
            try:
                raw, call = await self._call(
                    endpoint, system, user, schema_name, schema, max_tokens
                )
                return parse(raw), call
            # ValueError covers bad JSON and pydantic ValidationError from ``parse``.
            except (
                EndpointError,
                httpx.HTTPError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
            ) as exc:
                msg = f"{endpoint.name}: {type(exc).__name__}: {str(exc)[:200]}"
                log.warning("llm endpoint failed, trying the next one", extra={"error": msg})
                errors.append(msg)
        raise LLMUnavailable("; ".join(errors) or "no LLM endpoint configured")

    async def _call(
        self,
        ep: LLMEndpoint,
        system: str,
        user: str,
        schema_name: str,
        schema: dict[str, Any],
        max_tokens: int,
    ) -> tuple[Any, LLMCall]:
        body = {
            "model": ep.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": 0,
            "max_tokens": max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            },
        }
        headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
        url = ep.base_url.rstrip("/") + "/chat/completions"
        start = time.perf_counter()
        for attempt in (1, 2):
            resp = await self.client.post(
                url, json=body, headers=headers, timeout=ep.timeout_seconds
            )
            if resp.status_code == 429 and attempt == 1:
                wait = _retry_after(resp)
                if wait is not None and wait <= MAX_INLINE_RETRY_AFTER:
                    await asyncio.sleep(wait)
                    continue
            break
        if resp.status_code != 200:
            raise EndpointError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        choice = payload["choices"][0]
        if choice.get("finish_reason") == "length":
            raise EndpointError("output truncated (max_tokens)")
        content = choice["message"].get("content") or ""
        data = orjson.loads(_strip_fences(content))
        usage = payload.get("usage") or {}
        return data, LLMCall(
            endpoint=ep.name,
            model=ep.model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            seconds=round(time.perf_counter() - start, 2),
        )


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text
