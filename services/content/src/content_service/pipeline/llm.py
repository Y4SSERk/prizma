"""Structured JSON from any OpenAI-compatible chat endpoint, with an ordered fallback chain.

Chain (configured in the worker): a free hosted model, a second hosted model with its own quota,
then local Ollama. All speak ``/chat/completions``, so one small httpx client covers them; no
vendor SDK.

Free tiers are tight (Groq: ~8K tokens/min), so the client is rate-aware: it reads the
``x-ratelimit-*`` headers and, when the next call would not fit, waits for the window to reset
if that is quick, instead of burning a request on a 429. A long wait (daily quota) moves on to the
next endpoint; when none is left, ``LLMUnavailable.retry_after`` tells the caller when to retry.
"""

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx

log = logging.getLogger(__name__)

T = TypeVar("T")

# Set while filling in the rest of a lesson nobody is waiting for. Such calls leave room in the rate
# window for one urgent call: the first section of a level a learner just opened, or a quiz.
background: ContextVar[bool] = ContextVar("background", default=False)
URGENT_RESERVE = 3000  # tokens: one section in, three formats out

DEFAULT_MAX_WAIT = 5.0  # seconds a caller is willing to wait for a rate window by default


class LLMUnavailable(Exception):
    """Every endpoint in the chain failed (quota, network, invalid output)."""

    def __init__(
        self, message: str, *, retry_after: float | None = None, truncated: bool = False
    ) -> None:
        super().__init__(message)
        self.retry_after = retry_after
        self.truncated = truncated


class EndpointError(Exception):
    def __init__(self, message: str, *, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class OutputTruncated(EndpointError):
    pass


@dataclass(frozen=True, slots=True)
class LLMEndpoint:
    name: str
    base_url: str
    model: str
    timeout_seconds: float
    api_key: str = ""
    requires_key: bool = False
    extra: dict[str, Any] = field(default_factory=dict)  # e.g. {"reasoning_effort": "low"}

    @property
    def usable(self) -> bool:
        return bool(self.base_url and self.model) and bool(self.api_key or not self.requires_key)


@dataclass(frozen=True, slots=True)
class LLMCall:
    endpoint: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    seconds: float
    cached_tokens: int = 0


@dataclass(slots=True)
class RateState:
    """Last-seen rate-limit window of one endpoint (monotonic clock)."""

    limit_tokens: int | None = None
    remaining_tokens: int | None = None
    seen_at: float = 0.0
    tokens_reset_at: float = 0.0
    remaining_requests: int | None = None
    requests_reset_at: float = 0.0
    blocked_until: float = 0.0  # the daily quota is used up: the headers do not show it

    def wait_for(self, tokens_needed: int, now: float) -> float:
        waits = [0.0, self.blocked_until - now]
        if self.remaining_requests is not None and self.remaining_requests < 1:
            waits.append(self.requests_reset_at - now)
        if self.remaining_tokens is not None and self.remaining_tokens < tokens_needed:
            waits.append(self._refill(tokens_needed) - now)
        return max(waits)

    def _refill(self, tokens_needed: int) -> float:
        """When enough tokens are back. The bucket refills steadily and the reset time is when it
        is full, so a call that needs part of it can go much earlier."""
        if self.limit_tokens is None or self.remaining_tokens is None:
            return self.tokens_reset_at
        empty = self.limit_tokens - self.remaining_tokens
        wanted = min(tokens_needed, self.limit_tokens) - self.remaining_tokens
        if empty <= 0:
            return self.seen_at
        return self.seen_at + (self.tokens_reset_at - self.seen_at) * wanted / empty

    def update(self, headers: httpx.Headers, now: float) -> None:
        tokens = _int(headers.get("x-ratelimit-remaining-tokens"))
        if tokens is not None:
            self.remaining_tokens = tokens
            self.limit_tokens = _int(headers.get("x-ratelimit-limit-tokens"))
            self.seen_at = now
            self.tokens_reset_at = now + (_duration(headers.get("x-ratelimit-reset-tokens")) or 0)
        requests = _int(headers.get("x-ratelimit-remaining-requests"))
        if requests is not None:
            self.remaining_requests = requests
            self.requests_reset_at = now + (
                _duration(headers.get("x-ratelimit-reset-requests")) or 0
            )


class LLMClient:
    def __init__(
        self,
        endpoints: list[LLMEndpoint],
        client: httpx.AsyncClient,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        self.endpoints = endpoints
        self.client = client
        self.clock = clock
        self.sleep = sleep
        self.rates: dict[str, RateState] = {e.name: RateState() for e in endpoints}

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
        max_wait: float = DEFAULT_MAX_WAIT,
        prefer: str | None = None,
    ) -> tuple[T, LLMCall]:
        """Return the first endpoint's schema-valid answer; ``parse`` validates (and may raise).

        ``only`` restricts the chain to the named endpoints; ``max_wait`` is how long to wait for
        a rate window on one endpoint before moving to the next. ``prefer`` names the endpoint to
        try first (the cheap model for quizzes).
        """
        errors: list[str] = []
        retry_after: list[float] = []
        truncated = False
        for endpoint in sorted(self.endpoints, key=lambda e: e.name != prefer):
            if only is not None and endpoint.name not in only:
                continue
            if not endpoint.usable:
                errors.append(f"{endpoint.name}: not configured")
                continue
            try:
                raw, call = await self._call(
                    endpoint, system, user, schema_name, schema, max_tokens, max_wait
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
                if isinstance(exc, EndpointError) and exc.retry_after is not None:
                    retry_after.append(exc.retry_after)
                truncated = truncated or isinstance(exc, OutputTruncated)
                msg = f"{endpoint.name}: {type(exc).__name__}: {str(exc)[:200]}"
                log.warning("llm endpoint failed, trying the next one", extra={"error": msg})
                errors.append(msg)
        raise LLMUnavailable(
            "; ".join(errors) or "no LLM endpoint configured",
            retry_after=min(retry_after) if retry_after else None,
            truncated=truncated,
        )

    async def _call(
        self,
        ep: LLMEndpoint,
        system: str,
        user: str,
        schema_name: str,
        schema: dict[str, Any],
        max_tokens: int,
        max_wait: float,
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
            **ep.extra,
        }
        headers = {"Authorization": f"Bearer {ep.api_key}"} if ep.api_key else {}
        url = ep.base_url.rstrip("/") + "/chat/completions"
        rate = self.rates.setdefault(ep.name, RateState())
        # Rough budget the provider counts: the user part (~4 chars/token) and some output. The
        # system prompt is a stable prefix the provider caches, and cached tokens do not count
        # toward rate limits; underestimating costs at most one short 429 wait.
        needed = len(user) // 4 + max_tokens // 4

        if background.get():
            needed += URGENT_RESERVE

        wait = rate.wait_for(needed, self.clock())
        if wait > max_wait:
            raise EndpointError(f"rate window resets in {wait:.0f}s", retry_after=wait)
        if wait > 0:
            log.info("waiting for the rate window", extra={"endpoint": ep.name, "seconds": wait})
            await self.sleep(wait)

        start = time.perf_counter()
        for attempt in (1, 2):
            resp = await self.client.post(
                url, json=body, headers=headers, timeout=ep.timeout_seconds
            )
            rate.update(resp.headers, self.clock())
            if resp.status_code == 429:
                wait = _retry_after(resp)
                if attempt == 1 and wait is not None and wait <= max_wait:
                    await self.sleep(wait)
                    continue
                if wait is not None and wait > max_wait:
                    rate.blocked_until = self.clock() + wait
                raise EndpointError(f"HTTP 429: {resp.text[:200]}", retry_after=wait)
            break
        if resp.status_code != 200:
            # With strict JSON, Groq reports a cut-off answer as a 400 instead of
            # finish_reason=length; treat it as truncation so callers can split the batch.
            if resp.status_code == 400 and "max completion tokens" in resp.text.lower():
                raise OutputTruncated(f"output truncated (HTTP 400): {resp.text[:200]}")
            raise EndpointError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        choice = payload["choices"][0]
        if choice.get("finish_reason") == "length":
            raise OutputTruncated("output truncated (max_tokens)")
        content = choice["message"].get("content") or ""
        data = _strict_json(_strip_fences(content))
        usage = payload.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        return data, LLMCall(
            endpoint=ep.name,
            model=ep.model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=int(details.get("cached_tokens") or 0),
            seconds=round(time.perf_counter() - start, 2),
        )


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    if value is None:
        return _duration(resp.headers.get("x-ratelimit-reset-tokens"))
    try:
        return float(value)
    except ValueError:
        return None


_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")


def _duration(value: str | None) -> float | None:
    """Parse Groq-style durations: "7.66s", "2m59.56s", "1h2m", "120ms"."""
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        pass
    parts = _DURATION_PART.findall(value)
    if not parts:
        return None
    scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(n) * scale[unit] for n, unit in parts)


def _int(value: str | None) -> int | None:
    try:
        return int(float(value)) if value is not None else None
    except ValueError:
        return None


def _strict_json(text: str) -> Any:
    """``json`` also lets NaN and half emoji through; PostgreSQL then refuses to store them."""

    def refuse(name: str) -> None:
        raise ValueError(f"{name} is not JSON")

    data = json.loads(text, parse_constant=refuse)
    json.dumps(data, ensure_ascii=False).encode()  # UnicodeEncodeError is a ValueError
    return data


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text
