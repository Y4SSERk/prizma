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
import contextlib
import heapq
import itertools
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx

log = logging.getLogger(__name__)

T = TypeVar("T")

# Set while filling in the rest of a lesson nobody is waiting for. Such calls leave room in the rate
# window for one urgent call: the first section of a level a learner just opened, or a quiz.
background: ContextVar[bool] = ContextVar("background", default=False)
URGENT_RESERVE = 4000  # tokens: the prompt, one long section and three formats

SHORT_WAIT = 2.0  # seconds worth waiting for the better model when another one is free now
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
    cached_tokens: int = 0  # of the last prompt: the provider does not count them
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

    def take(self, tokens: int, now: float) -> None:
        """Book a call that is about to start: another one starting meanwhile must not count on
        the same tokens. The provider's next answer replaces this estimate."""
        if self.remaining_requests is not None:
            self.remaining_requests -= 1
        if self.limit_tokens is None or self.remaining_tokens is None:
            return
        empty, span = self.limit_tokens - self.remaining_tokens, self.tokens_reset_at - self.seen_at
        refill = empty / span if empty > 0 and span > 0 else self.limit_tokens / 60
        back = min(self.limit_tokens, self.remaining_tokens + refill * (now - self.seen_at))
        self.remaining_tokens = max(0, int(back) - tokens)
        self.seen_at = now
        self.tokens_reset_at = now + (self.limit_tokens - self.remaining_tokens) / refill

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


class Turns:
    """One call at a time for the local model, which uses the whole CPU; the lowest rank first."""

    GRACE = 5.0  # seconds: a call takes minutes, so see first whether a more urgent one comes

    def __init__(self, sleep: Callable[[float], Any] = asyncio.sleep) -> None:
        self.sleep = sleep
        self.busy = False
        self.queue: list[tuple[int, int, asyncio.Future[None]]] = []
        self.count = itertools.count()

    @contextlib.asynccontextmanager
    async def turn(self, rank: int) -> AsyncIterator[None]:
        if rank > 0 and not self.busy:
            await self.sleep(self.GRACE)
        if self.busy:
            mine: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            heapq.heappush(self.queue, (rank, next(self.count), mine))
            try:
                await mine
            except asyncio.CancelledError:
                if mine.done() and not mine.cancelled():  # the turn came at the same moment
                    self._next()
                raise
        self.busy = True
        try:
            yield
        finally:
            self._next()

    def _next(self) -> None:
        while self.queue:
            _, _, waiting = heapq.heappop(self.queue)
            if not waiting.done():
                waiting.set_result(None)  # still busy: nobody can slip in between
                return
        self.busy = False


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
        self.local = Turns(sleep)
        self.waiting = 0  # calls a learner is waiting for, themselves waiting for a rate window
        self.rates: dict[str, RateState] = {e.name: RateState() for e in endpoints}

    def can_reach(self, names: set[str]) -> bool:
        """Whether any of these endpoints is configured at all."""
        return any(e.usable for e in self.endpoints if e.name in names)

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
        rank: int = 0,
    ) -> tuple[T, LLMCall]:
        """Return the first endpoint's schema-valid answer; ``parse`` validates (and may raise).

        Hosted models are tried in order, except that one with room in its rate window goes before
        one that would make the caller wait. ``only`` restricts the chain to the named endpoints;
        ``max_wait`` is how long to wait for a rate window on one endpoint before moving to the
        next. ``prefer`` names the endpoint to try first (the cheap model for quizzes).
        ``rank``: who goes first on the local model, 0 for what someone waits for.
        """

        def needed(endpoint: LLMEndpoint) -> int:
            cached = self.rates[endpoint.name].cached_tokens
            return tokens_needed(system, user, max_tokens, cached)

        errors: list[str] = []
        retry_after: list[float] = []
        truncated = False
        left = [e for e in self.endpoints if only is None or e.name in only]
        left.sort(key=lambda e: e.name != prefer)

        def turn(endpoint: LLMEndpoint) -> tuple[bool, float]:
            wait = self.rates[endpoint.name].wait_for(needed(endpoint), self.clock())
            return not endpoint.requires_key, wait if wait > SHORT_WAIT else 0.0

        while left:
            endpoint = min(left, key=turn)  # the first of equals: the configured order
            left.remove(endpoint)
            if not endpoint.usable:
                errors.append(f"{endpoint.name}: not configured")
                continue
            try:
                hosted = endpoint.requires_key
                async with contextlib.nullcontext() if hosted else self.local.turn(rank):
                    raw, call = await self._call(
                        endpoint,
                        system,
                        user,
                        schema_name,
                        schema,
                        max_tokens,
                        max_wait,
                        needed(endpoint),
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

    async def _wait_turn(self, name: str, rate: RateState, needed: int, max_wait: float) -> None:
        """Wait for room in the rate window. Background calls also let waiting learners go first."""
        behind = background.get()
        deadline = self.clock() + max_wait
        queued = False
        try:
            while True:
                wait = rate.wait_for(needed, self.clock())
                if behind and self.waiting:
                    wait = max(wait, 1.0)
                if wait <= 0.01:
                    return
                if self.clock() + wait > deadline:
                    raise EndpointError(f"rate window resets in {wait:.0f}s", retry_after=wait)
                if not behind and not queued:
                    self.waiting, queued = self.waiting + 1, True
                log.info("waiting for the rate window", extra={"endpoint": name, "seconds": wait})
                await self.sleep(wait)  # then look again: another call may have gone first
        finally:
            self.waiting -= queued

    async def _call(
        self,
        ep: LLMEndpoint,
        system: str,
        user: str,
        schema_name: str,
        schema: dict[str, Any],
        max_tokens: int,
        max_wait: float,
        needed: int,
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
        await self._wait_turn(ep.name, rate, needed, max_wait)
        rate.take(needed - (URGENT_RESERVE if background.get() else 0), self.clock())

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
            if resp.status_code == 400 and (rejected := _rejected_answer(resp)) is not None:
                seconds = round(time.perf_counter() - start, 2)
                log.info("using an answer the provider's schema check refused")
                # No usage in an error: estimated, so that budgets do not look better than they are.
                prompt, written = (len(system) + len(user)) // 4, len(json.dumps(rejected)) // 4
                return rejected, LLMCall(ep.name, ep.model, prompt, written, seconds)
            raise EndpointError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        choice = payload["choices"][0]
        if choice.get("finish_reason") == "length":
            raise OutputTruncated("output truncated (max_tokens)")
        content = choice["message"].get("content") or ""
        data = _strict_json(_strip_fences(content))
        usage = payload.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        rate.cached_tokens = int(details.get("cached_tokens") or 0)
        return data, LLMCall(
            endpoint=ep.name,
            model=ep.model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cached_tokens=int(details.get("cached_tokens") or 0),
            seconds=round(time.perf_counter() - start, 2),
        )


def _rejected_answer(resp: httpx.Response) -> Any:
    """Groq refuses an answer with a forgotten empty field, and sends it along with the error. The
    caller's ``parse`` decides whether it is good enough, as it does for every other answer."""
    try:
        text = resp.json()["error"]["failed_generation"]
        data = _strict_json(_strip_fences(text))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        log.info("a refused answer could not be read", extra={"error": str(exc)[:120]})
        return None
    return data if isinstance(data, dict) else None


def tokens_needed(system: str, user: str, max_tokens: int, cached: int) -> int:
    """Rough budget the provider counts: the prompt (~4 chars/token) without the prefix it has
    cached, and the usual output. Underestimating costs at most one short 429 wait."""
    reserve = URGENT_RESERVE if background.get() else 0
    prompt = max(0, len(system) // 4 - cached) + len(user) // 4
    return prompt + max_tokens // 2 + reserve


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

    # strict=False: models forget to escape the line breaks of a diagram.
    data = json.loads(text, parse_constant=refuse, strict=False)
    json.dumps(data, ensure_ascii=False).encode()  # UnicodeEncodeError is a ValueError
    return data


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text
