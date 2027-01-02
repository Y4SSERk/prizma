"""content-worker: same image as content-service, started with ``python -m content_service.worker``.

Polls the Postgres ``jobs`` table (SKIP LOCKED) from a few loops, so a quiz never waits behind a
long lesson. A separate task touches the heartbeat file the container health check reads, extends
the lease of running jobs and puts back jobs whose worker died.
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
from prometheus_client import start_http_server
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from content_service import jobqueue, metrics
from content_service.cache import Cache, DbCache, cache_owner
from content_service.changes import announce, current_course
from content_service.config import ContentSettings, get_settings
from content_service.db import make_engine, make_sessionmaker
from content_service.erase import erase_leftovers
from content_service.inference import InferenceClient
from content_service.models import CourseStatus, Job
from content_service.pipeline.generate import LEVELS, FormatGenerator
from content_service.pipeline.graph import build_graph
from content_service.pipeline.llm import LLMClient, LLMEndpoint
from content_service.pipeline.pdf import PdfRejected
from content_service.processing import (
    EXPLAIN_KIND,
    GENERATE_KIND,
    JOB_KIND,
    QUIZ_KIND,
    RetryLater,
    explain_concept,
    generate_formats,
    process_course,
    process_quiz,
    set_course_status,
)
from prizma_common.logging import configure_logging

log = logging.getLogger("content.worker")

STALE_CHECK_SECONDS = 30
BEAT_SECONDS = 10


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


def _course_of(job: Job) -> uuid.UUID | None:
    try:
        return uuid.UUID(job.payload["course_id"])
    except (KeyError, ValueError, TypeError):
        return None


class Worker:
    def __init__(
        self,
        settings: ContentSettings,
        sessionmaker: async_sessionmaker[AsyncSession],
        graph,
        generator: FormatGenerator | None = None,
        worker_id: str | None = None,
        inference: InferenceClient | None = None,
        llm: LLMClient | None = None,
        cache: Cache | None = None,
    ) -> None:
        self.llm = llm
        self.cache = cache or DbCache(sessionmaker)
        self.running: set[uuid.UUID] = set()
        self.tasks: dict[uuid.UUID, asyncio.Task[None]] = {}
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

    async def run_once(self, kind: str | None = None) -> bool:
        """Claim and run one job (of one kind). Returns False when the queue was empty."""
        async with self.sessionmaker() as session:
            job = await jobqueue.claim(session, self.worker_id, kind)
        if job is None:
            return False
        self.running.add(job.id)
        owner = cache_owner.set(job.owner_id)
        course = current_course.set(_course_of(job))
        start = time.perf_counter()
        try:
            await self._run(job)
            async with self.sessionmaker() as session:  # done, failed or put off: the page says so
                await announce(session)
                await session.commit()
        finally:
            metrics.JOB_SECONDS.labels(job.kind).observe(time.perf_counter() - start)
            cache_owner.reset(owner)
            current_course.reset(course)
            self.running.discard(job.id)
        return True

    async def _run(self, job: Job) -> None:
        """``keep_alive`` cancels the task when the job's course is erased: nobody will read what
        it writes, and it would go on using the free quota."""
        task = self.tasks[job.id] = asyncio.create_task(self.handle(job))
        try:
            await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():  # the worker itself stops
                task.cancel()
                raise
            await self._erased(job)
        finally:
            del self.tasks[job.id]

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
                self.sessionmaker,
                self.generator,
                course_id,
                levels,
                self.inference,
                job.payload.get("sections"),
                job.payload.get("reading"),
                job.payload.get("intelligences"),
                job.payload.get("concepts", ()),
            )
        if job.kind == QUIZ_KIND:
            level = job.payload.get("level")
            if level not in LEVELS:
                raise PdfRejected("quiz job without a valid level")
            exam = job.payload.get("exam_id")
            return await process_quiz(
                self.sessionmaker,
                self.llm,
                self.cache,
                course_id,
                level,
                self.inference,
                uuid.UUID(exam) if exam else None,
                drafts=self.settings.local_drafts,
            )
        if job.kind == EXPLAIN_KIND and self.generator is not None:
            return await explain_concept(
                self.sessionmaker,
                self.generator,
                course_id,
                uuid.UUID(job.payload["concept_id"]),
                job.payload["level"],
                job.payload["intelligence"],
            )
        raise PdfRejected(f"unknown job kind {job.kind!r}")

    async def handle(self, job: Job) -> None:
        log.info(
            "job started", extra={"job_id": str(job.id), "kind": job.kind, "attempt": job.attempts}
        )
        course_id = _course_of(job)
        try:
            if course_id is None:
                raise PdfRejected("job payload has no valid course_id")
            result = await self._execute(job, course_id)
        except RetryLater as later:
            if await self._erased(job):
                return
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
                metrics.JOBS.labels(job.kind, "deferred").inc()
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
            if await self._erased(job):
                return
            retryable = not isinstance(exc, PdfRejected | LookupError)
            message = str(exc) if isinstance(exc, PdfRejected) else f"{type(exc).__name__}: {exc}"
            await self._fail(job, course_id, message, retryable)
            return
        if await self._erased(job):
            return
        async with self.sessionmaker() as session:
            await jobqueue.complete(session, job.id, result)
        metrics.JOBS.labels(job.kind, "succeeded").inc()
        log.info("job succeeded", extra={"job_id": str(job.id), "kind": job.kind})

    async def _erased(self, job: Job) -> bool:
        """The course was deleted while its job ran: end quietly and drop what the job wrote."""
        async with self.sessionmaker() as session:
            if await session.scalar(select(Job.id).where(Job.id == job.id)) is not None:
                return False
            await erase_leftovers(session, job.owner_id)
            await session.commit()
        metrics.JOBS.labels(job.kind, "erased").inc()
        log.info("job dropped, its course was erased", extra={"job_id": str(job.id)})
        return True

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
        metrics.JOBS.labels(job.kind, "retried" if retry else "failed").inc()
        log.log(
            logging.WARNING if retry else logging.ERROR,
            "job failed",
            extra={"job_id": str(job.id), "retry": retry, "error": message},
            exc_info=retryable,
        )

    async def _sleep(self, seconds: float) -> None:
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self.stop.wait(), seconds)

    async def keep_alive(self) -> None:
        """Heartbeat, job leases and stale jobs, independent of how long a job runs."""
        last_stale_check = 0.0
        while not self.stop.is_set():
            self.beat()
            try:
                async with self.sessionmaker() as session:
                    if self.running:
                        mine = dict(self.tasks)
                        alive = await jobqueue.renew(session, list(self.running))
                        for job_id in mine.keys() - alive:
                            await self._stop_if_erased(session, job_id)
                    if time.monotonic() - last_stale_check > STALE_CHECK_SECONDS:
                        last_stale_check = time.monotonic()
                        lease = self.settings.job_lease_seconds
                        if requeued := await jobqueue.requeue_stale(session, lease):
                            log.warning("requeued stale jobs", extra={"count": requeued})
            except Exception:
                log.exception("keep-alive error")
            await self._sleep(BEAT_SECONDS)

    async def _stop_if_erased(self, session: AsyncSession, job_id: uuid.UUID) -> None:
        """A job that just ended is not "running" any more either, but it is still there."""
        row = (await session.execute(select(Job.last_error).where(Job.id == job_id))).first()
        gone = row is None or row.last_error == jobqueue.ERASED
        if gone and (task := self.tasks.get(job_id)) is not None:
            task.cancel()

    async def _loop(self, kind: str | None = None) -> None:
        while not self.stop.is_set():
            try:
                busy = await self.run_once(kind)
            except Exception:
                log.exception("worker loop error")
                busy = False
            if not busy:
                await self._sleep(self.settings.worker_poll_seconds)

    async def run(self) -> None:
        log.info("worker started", extra={"worker_id": self.worker_id})
        loops = [self._loop() for _ in range(max(1, self.settings.worker_concurrency))]
        # A new PDF is read at once, even when every lesson waits for the LLM quota.
        await asyncio.gather(self.keep_alive(), self._loop(JOB_KIND), *loops)
        log.info("worker stopped")


async def main() -> None:
    settings = get_settings()
    configure_logging("content-worker", settings.log_level)
    if settings.worker_metrics_port:
        start_http_server(settings.worker_metrics_port)
    # Pool: each job loop, the keep-alive task, one cache session per concurrent section.
    pool = settings.generation_concurrency + settings.worker_concurrency + 3
    engine = make_engine(settings.database_url, pool_size=pool)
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
            drafts=settings.local_drafts,
        )
        worker = Worker(
            settings,
            sessionmaker,
            build_graph(llm, cache),
            generator,
            inference=inference,
            llm=llm,
            cache=cache,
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
