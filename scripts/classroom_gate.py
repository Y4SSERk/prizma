"""Weeks 10-11 exit gate on the running stack: a class of 30, its groups, an exam, the dashboard.

    make gate-classroom

Runs inside the Compose network, past Caddy's login limit, with throw-away accounts that it erases.
It works with any LLM; the mock one (infra/k8s/ci/mock_llm.py) costs no quota. Prints one JSON
report; exit code 1 when a check fails.
"""

import asyncio
import json
import random
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from smoke import QUICK_LINES, one_page_pdf

CORE, CONTENT = "http://core:8000", "http://content:8000"
STUDENTS = 30
PATIENCE = 300  # seconds for the lesson or the exam to be written
TASTES = (
    ("linguistic", "logical", "spatial"),
    ("bodily", "musical", "interpersonal"),
    ("intrapersonal", "naturalistic", "existential"),
)
PASSWORD = f"gate-{uuid.uuid4().hex}"
AT_ONCE = asyncio.Semaphore(10)


class Person:
    def __init__(self, http: httpx.AsyncClient, token: str, user_id: str) -> None:
        self.http, self.id = http, user_id
        self.headers = {"Authorization": f"Bearer {token}"}

    async def call(self, method: str, url: str, **kw: Any) -> Any:
        async with AT_ONCE:
            resp = await self.http.request(method, url, headers=self.headers, **kw)
        resp.raise_for_status()
        return resp.json() if resp.content else None

    async def until(self, url: str, done: Any) -> Any:
        end = time.monotonic() + PATIENCE
        while True:
            data = await self.call("GET", url)
            if done(data):
                return data
            if time.monotonic() > end:
                raise TimeoutError(url)
            await asyncio.sleep(1)


async def account(http: httpx.AsyncClient, role: str) -> Person:
    who = {"email": f"gate-{uuid.uuid4().hex[:12]}@example.com", "password": PASSWORD}
    async with AT_ONCE:
        made = await http.post(f"{CORE}/auth/register", json=who | {"role": role})
        login = await http.post(f"{CORE}/auth/login", json=who)
    return Person(http, login.raise_for_status().json()["access_token"], made.json()["id"])


def likert(items: list[dict[str, str]], taste: tuple[str, ...], rng: random.Random) -> dict:
    """Someone with these preferences, answering as people do: not always the same way."""
    return {
        i["id"]: min(5, max(1, (4 if i["id"].startswith(taste) else 2) + rng.choice((-1, 0, 0, 1))))
        for i in items
    }


async def run(http: httpx.AsyncClient, people: list[Person], checks: dict, report: dict) -> None:
    rng = random.Random(7)  # noqa: S311 (made-up answers)
    teacher = await account(http, "teacher")
    people.append(teacher)
    students = await asyncio.gather(*(account(http, "student") for _ in range(STUDENTS)))
    people += students
    room = await teacher.call("POST", f"{CORE}/classes", json={"name": "Gate"})
    items = (await teacher.call("GET", f"{CORE}/mi-test"))["items"]

    async def enrol(n: int, student: Person) -> None:
        answers = likert(items, TASTES[n % 3], random.Random(n))  # noqa: S311
        await student.call("POST", f"{CORE}/mi-test", json={"answers": answers})
        await student.call("POST", f"{CORE}/classes/join", json={"code": room["join_code"]})

    await asyncio.gather(*(enrol(n, s) for n, s in enumerate(students)))

    start = time.perf_counter()
    profile = await teacher.call("GET", f"{CORE}/classes/{room['id']}/profile")
    report["grouping_ms"] = round((time.perf_counter() - start) * 1000)
    report["groups"] = [len(g["members"]) for g in profile["groups"]]
    checks["three groups of ten are found"] = report["groups"] == [10, 10, 10]

    # A text of its own, so that no cached format hides the cost.
    lines = [*QUICK_LINES, f"Station {uuid.uuid4().hex[:8]} measures the rain of this valley."]
    files = {"file": ("gate.pdf", one_page_pdf(lines), "application/pdf")}
    form = {"class_id": room["id"]}
    made = await teacher.call("POST", f"{CONTENT}/courses", files=files, data=form)
    course = made["course_id"]
    written: dict[tuple[int, str], set[str]] = {}
    own = 0
    for level in ("data", "information", "knowledge"):
        path = f"{CONTENT}/lessons/{course}/levels/{level}"
        read = await asyncio.gather(
            *(s.until(path, lambda d: d["status"] in ("ready", "complete")) for s in students)
        )
        for n, lesson in enumerate(read):
            own += sum(i.startswith(TASTES[n % 3]) for i in lesson["intelligences"])
            for section in lesson["sections"]:
                place = written.setdefault((section["ord"], level), set())
                place.update(f["intelligence"] for f in section["formats"])
    report["formats_per_section_and_level"] = sorted({len(f) for f in written.values()})
    checks["at most 9 formats per section and level"] = max(map(len, written.values())) <= 9
    report["formats_that_fit_the_student"] = round(own / (3 * 3 * STUDENTS), 3)
    checks["students read formats of their own taste"] = own >= 0.9 * 3 * 3 * STUDENTS

    body = {"course_id": course, "title": "Gate", "levels": ["data", "information"]}
    exam = await teacher.call("POST", f"{CORE}/classes/{room['id']}/exams", json=body)
    url = f"{CORE}/exams/{exam['id']}"
    draft = await teacher.until(url, lambda e: e["writing"] != "writing")
    due = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    await teacher.call("POST", f"{url}/publish", json={"due_at": due})
    key = {q["id"]: q["correct"] for q in draft["questions"]}
    waits: list[float] = []

    async def sit(n: int, student: Person) -> None:
        paper = await student.call("GET", url)
        checks["no answers in the paper"] = checks.get("no answers in the paper", True) and all(
            q["correct"] is None for q in paper["questions"]
        )
        level = rng.choice((0.4, 0.7, 0.95))
        answers = [
            {"question_id": q, "choice": right if rng.random() < level else (right + 1) % 4}
            for q, right in key.items()
        ]
        start = time.perf_counter()
        await student.call("POST", f"{url}/submission", json={"answers": answers})
        waits.append(time.perf_counter() - start)

    await asyncio.gather(*(sit(n, s) for n, s in enumerate(students)))
    report["hand_in_p95_ms"] = round(sorted(waits)[int(len(waits) * 0.95)] * 1000)
    # All thirty click at the same second: this is the wait of the last one.
    checks["the whole class hands in within 5 s"] = max(waits) < 5

    board = await teacher.call("GET", f"{CORE}/classes/{room['id']}/courses/{course}/mastery")
    report["concepts_on_the_dashboard"] = len(board["concepts"])
    tried = {
        level: cell["students"] for c in board["concepts"] for level, cell in c["levels"].items()
    }
    checks["dashboard shows mastery per concept"] = tried == {
        "data": STUDENTS,
        "information": STUDENTS,
    }


async def main() -> int:
    checks: dict[str, bool] = {}
    report: dict[str, Any] = {"checks": checks}
    people: list[Person] = []
    async with httpx.AsyncClient(timeout=30) as http:
        try:
            await run(http, people, checks, report)
        except (httpx.HTTPError, TimeoutError, KeyError) as exc:
            checks["run"] = False
            report["error"] = repr(exc)[:300]
        finally:
            gone = await asyncio.gather(
                *(
                    p.call("DELETE", f"{CORE}/users/me", json={"password": PASSWORD})
                    for p in people
                ),
                return_exceptions=True,
            )
            checks["accounts erased"] = not any(isinstance(g, Exception) for g in gone)
    print(json.dumps(report, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
