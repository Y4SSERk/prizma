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
from content_service.config import ContentSettings, get_settings
from content_service.db import make_engine, make_sessionmaker
from content_service.models import CourseStatus, Job
from content_service.pipeline.graph import build_graph
from content_service.pipeline.llm import LLMClient, LLMEndpoint
from content_service.pipeline.pdf import PdfRejected
from content_service.processing import JOB_KIND, process_course, set_course_status
from prizma_common.logging import configure_logging

log = logging.getLogger("content.worker")

STALE_CHECK_SECONDS = 30


def build_llm(settings: ContentSettings, client: httpx.AsyncClient) -> LLMClient:
    return LLMClient(
        [
            LLMEndpoint(
                name="primary",
                base_url=settings.llm_primary_url,
                model=settings.llm_primary_model,
                api_key=settings.llm_primary_key,
                timeout_seconds=settings.llm_primary_timeout_seconds,
                requires_key=True,
            ),
            LLMEndpoint(
                name="fallback",
                base_url=settings.llm_fallback_url,
                model=settings.llm_fallback_model,
                timeout_seconds=settings.llm_fallback_timeout_seconds,
            ),
        ],
        client,
    )


class Worker:
    def __init__(
        self,
        settings: ContentSettings,
        sessionmaker: async_sessionmaker[AsyncSession],
        graph,
        worker_id: str | None = None,
    ) -> None:
        self.settings = settings
        self.sessionmaker = sessionmaker
        self.graph = graph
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

    async def handle(self, job: Job) -> None:
        log.info(
            "job started", extra={"job_id": str(job.id), "kind": job.kind, "attempt": job.attempts}
        )
        course_id = uuid.UUID(job.payload["course_id"]) if "course_id" in job.payload else None
        try:
            if job.kind != JOB_KIND or course_id is None:
                raise PdfRejected(f"unknown job kind {job.kind!r}")
            result = await process_course(
                self.sessionmaker, self.graph, course_id, self.settings.max_pages
            )
        except Exception as exc:
            retryable = not isinstance(exc, PdfRejected | LookupError)
            message = str(exc) if isinstance(exc, PdfRejected) else f"{type(exc).__name__}: {exc}"
            async with self.sessionmaker() as session:
                retry = await jobqueue.fail(session, job, message, retryable=retryable)
                if course_id is not None:
                    status = CourseStatus.QUEUED if retry else CourseStatus.FAILED
                    await set_course_status(session, course_id, status, None if retry else message)
            level = logging.WARNING if retry else logging.ERROR
            log.log(
                level,
                "job failed",
                extra={"job_id": str(job.id), "retry": retry, "error": message},
                exc_info=retryable,
            )
            return
        async with self.sessionmaker() as session:
            await jobqueue.complete(session, job.id, result)
        log.info("job succeeded", extra={"job_id": str(job.id)})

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
    engine = make_engine(settings.database_url, pool_size=2)
    async with httpx.AsyncClient(transport=httpx.AsyncHTTPTransport(retries=1)) as client:
        worker = Worker(
            settings, make_sessionmaker(engine), build_graph(build_llm(settings, client))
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
