"""Prometheus metrics: an ASGI middleware and a /metrics route."""

import time

from fastapi import APIRouter, FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from prizma_common.inputs import refuse_cleanly
from prizma_common.logging import RequestLogMiddleware

REQUESTS = Counter(
    "http_requests_total",
    "HTTP requests handled",
    ["service", "method", "route", "status"],
)
LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency",
    ["service", "method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.5, 5.0),
)


class PrometheusMiddleware:
    """Records count + latency per route template (never the raw path: bounded cardinality)."""

    def __init__(self, app: ASGIApp, service: str) -> None:
        self.app = app
        self.service = service

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] == "/metrics":
            await self.app(scope, receive, send)
            return
        status = 500
        start = time.perf_counter()
        opened: float | None = None  # an event stream: its latency is the time to open it

        async def send_wrapper(message: Message) -> None:
            nonlocal status, opened
            if message["type"] == "http.response.start":
                status = message["status"]
                kind = dict(message.get("headers") or []).get(b"content-type", b"")
                if kind.startswith(b"text/event-stream"):
                    opened = time.perf_counter()
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            route = scope.get("route")
            template = getattr(route, "path", None) or "unmatched"
            method = scope["method"]
            REQUESTS.labels(self.service, method, template, str(status)).inc()
            LATENCY.labels(self.service, method, template).observe(
                (opened or time.perf_counter()) - start
            )


metrics_router = APIRouter()


@metrics_router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def instrument_app(app: FastAPI, service: str) -> None:
    """Add access logging, Prometheus metrics, the /metrics route and clean 422s to an app."""
    app.add_middleware(PrometheusMiddleware, service=service)
    app.add_middleware(RequestLogMiddleware)
    app.include_router(metrics_router)
    refuse_cleanly(app)
