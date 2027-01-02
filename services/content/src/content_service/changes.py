"""Live progress: the worker says "something changed in this course", open pages hear it.

Postgres NOTIFY carries the course id from the worker to the API, which passes it on as server-sent
events. An event holds no data: the page then asks for what it shows, so there is one source of
truth and one access check. One connection listens for the whole process, however many pages wait.
"""

import asyncio
import contextlib
import logging
import uuid
from collections import Counter, defaultdict
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import asyncpg
from sqlalchemy import func, select
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession

log = logging.getLogger(__name__)

CHANNEL = "course_changed"
STREAMS_PER_USER = 6  # tabs; each one holds a connection open
HEARTBEAT_SECONDS = 15.0  # keeps proxies from closing a quiet stream, and finds closed pages
TOGETHER_SECONDS = 0.2  # changes this close are one event

# The course whose job is running: the cache announces what it stores for it.
current_course: ContextVar[uuid.UUID | None] = ContextVar("current_course", default=None)


async def announce(session: AsyncSession, course_id: uuid.UUID | None = None) -> None:
    """Tell open pages, once this transaction commits."""
    if course_id := course_id or current_course.get():
        await session.execute(select(func.pg_notify(CHANNEL, str(course_id))))


class TooManyStreams(Exception):
    pass


class Changes:
    def __init__(self, database_url: str) -> None:
        url = make_url(database_url).set(drivername="postgresql")
        self._dsn = url.render_as_string(hide_password=False)
        self._waiting: defaultdict[uuid.UUID, set[asyncio.Event]] = defaultdict(set)
        self._users: Counter[uuid.UUID] = Counter()
        self.listening = asyncio.Event()

    def _hear(self, _conn: object, _pid: int, _channel: str, payload: str) -> None:
        with contextlib.suppress(ValueError):
            self.wake(uuid.UUID(payload))

    def wake(self, course_id: uuid.UUID) -> None:
        for event in self._waiting.get(course_id, ()):
            event.set()

    async def listen(self) -> None:
        """Runs for the life of the process, and connects again when Postgres restarts."""
        while True:
            lost = asyncio.Event()
            try:
                conn = await asyncpg.connect(self._dsn, timeout=10)
                try:
                    conn.add_termination_listener(lambda _conn, lost=lost: lost.set())
                    await conn.add_listener(CHANNEL, self._hear)
                    self.listening.set()
                    for course_id in list(self._waiting):  # what was missed while away
                        self.wake(course_id)
                    await lost.wait()
                finally:
                    self.listening.clear()
                    conn.terminate()
            except (OSError, TimeoutError, asyncpg.PostgresError) as exc:
                log.warning("not listening for changes", extra={"error": str(exc)[:200]})
            await asyncio.sleep(2)

    @contextmanager
    def subscribe(self, course_id: uuid.UUID, user_id: uuid.UUID) -> Iterator[asyncio.Event]:
        if self._users[user_id] >= STREAMS_PER_USER:
            raise TooManyStreams
        event = asyncio.Event()
        self._users[user_id] += 1
        self._waiting[course_id].add(event)
        try:
            yield event
        finally:
            self._users[user_id] -= 1
            self._waiting[course_id].discard(event)
            if not self._waiting[course_id]:
                del self._waiting[course_id]
            if not self._users[user_id]:
                del self._users[user_id]

    async def stream(
        self, course_id: uuid.UUID, user_id: uuid.UUID, seconds: float
    ) -> AsyncIterator[str]:
        """Ends after ``seconds``: the page connects again, and is checked again."""
        end = asyncio.get_running_loop().time() + seconds
        try:
            with self.subscribe(course_id, user_id) as event:
                yield "event: change\ndata:\n\n"  # what changed before the page listened
                while (left := end - asyncio.get_running_loop().time()) > 0.05:
                    try:
                        await asyncio.wait_for(event.wait(), min(left, HEARTBEAT_SECONDS))
                    except TimeoutError:
                        yield ": waiting\n\n"
                        continue
                    await asyncio.sleep(TOGETHER_SECONDS)
                    event.clear()
                    yield "event: change\ndata:\n\n"
        except TooManyStreams:
            yield "event: busy\ndata:\n\n"
