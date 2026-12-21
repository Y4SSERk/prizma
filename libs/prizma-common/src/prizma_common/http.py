"""One shared httpx.AsyncClient per service: 2 s timeout, 1 retry on connect errors."""

import httpx


def make_http_client(timeout_seconds: float = 2.0) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_seconds),
        transport=httpx.AsyncHTTPTransport(retries=1),
    )
