"""Client for inference-service (embeddings, DIKW tags, NLI). Lessons work without it.

Every failure becomes ``InferenceUnavailable``. After a connection error or timeout, calls fail at
once for a minute, so a stopped inference-service never slows a job down. An error *answer* (say
503, no DIKW model promoted yet) is quick and must not switch the other endpoints off.
"""

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx

log = logging.getLogger(__name__)

BATCH = 32  # spec section 9
MAX_TEXT = 8000
COOLDOWN_SECONDS = 60


class InferenceUnavailable(Exception):
    pass


class InferenceClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.client = client
        self.base_url = base_url.rstrip("/")
        self.headers = {"X-API-Key": api_key}
        self.timeout = timeout
        self.clock = clock
        self.down_until = 0.0

    async def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if self.clock() < self.down_until:
            raise InferenceUnavailable("inference-service failed recently")
        try:
            resp = await self.client.post(
                self.base_url + path, json=body, headers=self.headers, timeout=self.timeout
            )
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            if isinstance(exc, httpx.TransportError):
                self.down_until = self.clock() + COOLDOWN_SECONDS
            log.warning("inference call failed", extra={"path": path, "error": repr(exc)[:200]})
            raise InferenceUnavailable(f"{path}: {type(exc).__name__}") from exc

    async def embed(self, texts: Sequence[str]) -> tuple[list[list[float]], str]:
        vectors: list[list[float]] = []
        version = ""
        for i in range(0, len(texts), BATCH):
            body = {"texts": [t[:MAX_TEXT] for t in texts[i : i + BATCH]]}
            data = await self._post("/embed", body)
            vectors += data["vectors"]
            version = data["model_version"]
        return vectors, version

    async def dikw(self, vectors: Sequence[Sequence[float]]) -> list[str]:
        levels: list[str] = []
        for i in range(0, len(vectors), BATCH):
            data = await self._post(
                "/predict/dikw", {"embeddings": [list(v) for v in vectors[i : i + BATCH]]}
            )
            levels += [p["level"] for p in data["predictions"]]
        return levels

    async def entailment(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Probability that each (premise, hypothesis) premise entails its hypothesis."""
        scores: list[float] = []
        for i in range(0, len(pairs), BATCH):
            batch = [{"premise": a, "hypothesis": b} for a, b in pairs[i : i + BATCH]]
            data = await self._post("/predict/nli", {"pairs": batch})
            scores += [p["probabilities"]["entailment"] for p in data["predictions"]]
        return scores
