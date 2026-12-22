"""content-worker: same image as content-service, started with ``python -m content_service.worker``.

Polls the Postgres ``jobs`` table (SKIP LOCKED), runs one job at a time, touches a heartbeat
file the container health check reads, and puts back jobs whose worker died.
"""

import asyncio
import contextlib
import logging
import os
import signal
import socket
import time
import uuid
from pathlib import Path

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from content_service import jobqueue
from content_service.cache import DbCache
from content_service.config import ContentSettings, get_settings
from content_service.db import make_engine, make_sessionmaker
from content_service.inference import InferenceClient
from content_service.models import CourseStatus, Job
from content_service.pipeline.generate import LEVELS, FormatGenerator
from content_service.pipeline.graph import build_graph
from content_service.pipeline.llm import LLMClient, LLMEndpoint
from content_service.pipeline.pdf import PdfRejected
from content_service.processing import (
    GENERATE_KIND,
    JOB_KIND,
    RetryLater,
    generate_formats,
    process_course,
    set_course_status,
)
from prizma_common.logging import configure_logging

log = logging.getLogger("content.worker")

STALE_CHECK_SECONDS = 30


def build_llm(settings: ContentSettings, client: httpx.AsyncClient) -> LLMClient:
    def extra(model: str) -> dict[str, str]:
        effort = settings.llm_reasoning_effort
        return {"reasoning_effort": effort} if effort and "gpt-oss" in model else {}

    hosted = [
        LLMEndpoint(
            name=name,
            base_url=settings.llm_primary_url,
            model=model,
            api_key=settings.llm_primary_key,
            timeout_seconds=settings.llm_primary_timeout_seconds,
            requires_key=True,
            extra=extra(model),
        )
        for name, model in (
            ("primary", settings.llm_primary_model),
            ("secondary", settings.llm_secondary_model),
        )
        if model
    ]
    local = LLMEndpoint(
        name="fallback",
        base_url=settings.llm_fallback_url,
        model=settings.llm_fallback_model,
        timeout_seconds=settings.llm_fallback_timeout_seconds,
    )
    return LLMClient([*hosted, local], client)


def build_inference(settings: ContentSettings, client: httpx.AsyncClient) -> InferenceClient | None:
    key = settings.content_inference_api_key.get_secret_value()
    if not settings.inference_url or not key:
        log.warning("inference-service not configured: no DIKW tags or faithfulness check")
        return None
    return InferenceClient(client, settings.inference_url, key, settings.inference_timeout_seconds)


MAX_DEFERRALS = 48  # a generate job waiting on the LLM quota gives up after this many waits


class Worker:
    def __init__(
        self,
        settings: ContentSettings,
        sessionmaker: async_sessionmaker[AsyncSession],
        graph,
        generator: FormatGenerator | None = None,
        worker_id: str | None = None,
        inference: InferenceClient | None = None,
    ) -> None:
        self.settings = settings
        self.sessionmaker = sessionmaker
        self.graph = graph
        self.generator = generator
        self.inference = inference
        self.worker_id = worker_id or f"{socket.gethostname()}-{os.getpid()}"
        self.stop = asyncio.Event()
        self.heartbeat = Path(settings.worker_heartbeat_path)

    def beat(self) -> None:
        with contextlib.suppress(OSError):
            self.heartbeat.touch()

    async def run_once(self) -> bool:
        """Claim and run one job. Returns False when the queue was empty."""
        async with self.sessionmaker() as session:
            job = await jobqueue.claim(session, self.worker_id)
        if job is None:
            return False
        await self.handle(job)
        return True

    async def _execute(self, job: Job, course_id: uuid.UUID) -> dict:
        if job.kind == JOB_KIND:
            return await process_course(
                self.sessionmaker, self.graph, course_id, self.settings.max_pages
            )
        if job.kind == GENERATE_KIND and self.generator is not None:
            levels = [lv for lv in job.payload.get("levels", []) if lv in LEVELS]
            if not levels:
                raise PdfRejected("generate job without valid levels")
            return await generate_formats(
                self.sessionmaker, self.generator, course_id, levels, self.inference
            )
        raise PdfRejected(f"unknown job kind {job.kind!r}")

    async def handle(self, job: Job) -> None:
        log.info(
            "job started", extra={"job_id": str(job.id), "kind": job.kind, "attempt": job.attempts}
        )
        try:
            course_id = uuid.UUID(job.payload["course_id"])
        except (KeyError, ValueError, TypeError):
            course_id = None
        try:
            if course_id is None:
                raise PdfRejected("job payload has no valid course_id")
            result = await self._execute(job, course_id)
        except RetryLater as later:
            deferrals = int((job.result or {}).get("deferrals", 0)) + 1
            if deferrals <= MAX_DEFERRALS:
                async with self.sessionmaker() as session:
                    await jobqueue.defer(
                        session,
                        job,
                        later.seconds,
                        str(later),
                        result={**later.result, "deferrals": deferrals},
                    )
                log.warning(
                    "job deferred",
                    extra={
                        "job_id": str(job.id),
                        "seconds": later.seconds,
                        "missing": later.result,
                    },
                )
                return
            await self._fail(job, course_id, f"gave up after {MAX_DEFERRALS} waits: {later}", False)
            return
        except Exception as exc:
            retryable = not isinstance(exc, PdfRejected | LookupError)
            message = str(exc) if isinstance(exc, PdfRejected) else f"{type(exc).__name__}: {exc}"
            await self._fail(job, course_id, message, retryable)
            return
        async with self.sessionmaker() as session:
            await jobqueue.complete(session, job.id, result)
        log.info("job succeeded", extra={"job_id": str(job.id), "kind": job.kind})

    async def _fail(
        self, job: Job, course_id: uuid.UUID | None, message: str, retryable: bool
    ) -> None:
        async with self.sessionmaker() as session:
            retry = await jobqueue.fail(session, job, message, retryable=retryable)
            # Only the analysis job decides the course status; a format job failing leaves the
            # course readable (its levels report what is missing).
            if course_id is not None and job.kind == JOB_KIND:
                status = CourseStatus.QUEUED if retry else CourseStatus.FAILED
                await set_course_status(session, course_id, status, None if retry else message)
        log.log(
            logging.WARNING if retry else logging.ERROR,
            "job failed",
            extra={"job_id": str(job.id), "retry": retry, "error": message},
            exc_info=retryable,
        )

    async def run(self) -> None:
        log.info("worker started", extra={"worker_id": self.worker_id})
        last_stale_check = 0.0
        while not self.stop.is_set():
            self.beat()
            if time.monotonic() - last_stale_check > STALE_CHECK_SECONDS:
                last_stale_check = time.monotonic()
                async with self.sessionmaker() as session:
                    requeued = await jobqueue.requeue_stale(
                        session, self.settings.job_lease_seconds
                    )
                if requeued:
                    log.warning("requeued stale jobs", extra={"count": requeued})
            try:
                busy = await self.run_once()
            except Exception:
                log.exception("worker loop error")
                busy = False
            if not busy:
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.stop.wait(), self.settings.worker_poll_seconds)
        log.info("worker stopped")


async def main() -> None:
    settings = get_settings()
    configure_logging("content-worker", settings.log_level)
    # Pool: the job loop + one cache session per concurrent section.
    engine = make_engine(settings.database_url, pool_size=settings.generation_concurrency + 2)
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(retries=1)) as client:
        sessionmaker = make_sessionmaker(engine)
        llm = build_llm(settings, client)
        cache = DbCache(sessionmaker)
        inference = build_inference(settings, client)
        generator = FormatGenerator(
            llm,
            cache,
            concurrency=settings.generation_concurrency,
            max_wait=settings.generation_max_wait_seconds,
            nli=inference,
        )
        worker = Worker(
            settings, sessionmaker, build_graph(llm, cache), generator, inference=inference
        )
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            with contextlib.suppress(NotImplementedError):  # not available on Windows
                loop.add_signal_handler(sig, worker.stop.set)
        try:
            await worker.run()
        finally:
            await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
