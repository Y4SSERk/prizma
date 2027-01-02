"""Weeks 14-15 gate on the running stack: fifty learners at once (spec sections 3 and 10).

    make load-test

Runs inside the Compose network and through Caddy, so the whole path is measured. Accounts are made
past Caddy's login limit, which counts per address: fifty people do not share one. Use it with the
mock LLM (infra/k8s/ci/mock_llm.py): writing time is the provider's, not ours. Prints one JSON
report; exit code 1 when a check fails. Everything it creates is erased.
"""

import argparse
import asyncio
import json
import random
import ssl
import sys
import time
import uuid
from collections import defaultdict
from typing import Any

import httpx
from classroom_gate import CORE, PASSWORD, TASTES, account, likert
from smoke import QUICK_LINES, one_page_pdf

API_P95_MS = 200  # spec section 3
RUSH = 2  # times ten seconds: fifty people arrive at once and ten lessons are written
UPLOADERS = 10  # of the fifty, each with a PDF of their own


class Learner:
    """One browser tab: it reads, waits, answers, and keeps the live-progress stream open."""

    def __init__(
        self, http: httpx.AsyncClient, base: str, person: Any, seed: int, pause: float
    ) -> None:
        self.http, self.base, self.pause = http, base, pause
        self.headers = person.headers | {"Host": "localhost:8443"}
        self.rng = random.Random(seed)  # noqa: S311 (made-up behaviour)

    async def call(self, log: dict, name: str, method: str, path: str, **kw: Any) -> Any:
        start = time.perf_counter()
        try:
            resp = await self.http.request(
                method,
                self.base + path,
                headers=self.headers,
                extensions={"sni_hostname": "localhost"},
                **kw,
            )
            status = resp.status_code
        except httpx.HTTPError as exc:
            log["errors"][f"{name}: {type(exc).__name__}"] += 1
            return None
        spent = (time.perf_counter() - start) * 1000
        log["ms"][name].append(spent)
        log["over_time"][int(time.monotonic() - log["began"]) // 10].append(spent)
        if status >= 400:
            log["errors"][f"{name}: {status}"] += 1
            return None
        return resp.json() if resp.content else None

    async def listen(self, course: str) -> None:
        url = f"{self.base}/content/courses/{course}/events"
        ext = {"sni_hostname": "localhost"}
        try:
            async with self.http.stream(
                "GET", url, headers=self.headers, extensions=ext, timeout=None
            ) as s:
                async for _ in s.aiter_bytes():
                    pass
        except httpx.HTTPError:
            pass  # closed at the end of the run

    async def think(self) -> None:
        await asyncio.sleep(self.rng.uniform(0.5, 1.5) * self.pause)

    async def study(self, log: dict, course: str, until: float, *, uploads: bool) -> None:
        await asyncio.sleep(self.rng.uniform(0, 1) * self.pause)
        if uploads:
            lines = [*QUICK_LINES, f"Station {uuid.uuid4().hex[:8]} measures the rain here."]
            files = {"file": ("load.pdf", one_page_pdf(lines), "application/pdf")}
            own = await self.call(log, "upload", "POST", "/content/courses", files=files)
            course = own["course_id"] if own else course
        listening = asyncio.create_task(self.listen(course))
        try:
            while time.monotonic() < until:
                for level in ("data", "information"):
                    await self.call(log, "lessons", "GET", "/content/courses")
                    await self.call(log, "course", "GET", f"/content/courses/{course}")
                    path = f"/content/lessons/{course}/levels/{level}"
                    await self.call(log, "read a level", "GET", path)
                    await self.think()
                    path = f"/content/courses/{course}/quizzes/{level}"
                    quiz = await self.call(log, "open a quiz", "GET", path)
                    await self.think()
                    if quiz and quiz["questions"]:
                        given = [
                            {"question_id": q["id"], "choice": self.rng.randrange(4)}
                            for q in quiz["questions"]
                        ]
                        body = {"quiz_id": quiz["quiz_id"], "answers": given}
                        await self.call(log, "hand in a quiz", "POST", "/core/attempts", json=body)
                    await self.call(log, "progress", "GET", "/core/progress")
                    await self.call(log, "reviews", "GET", "/core/reviews")
                    await self.think()
        finally:
            listening.cancel()


def p(values: list[float], share: float) -> int:
    return round(sorted(values)[min(len(values) - 1, int(len(values) * share))])


async def main(args: argparse.Namespace) -> int:
    checks: dict[str, bool] = {}
    report: dict[str, Any] = {"learners": args.users, "seconds": args.seconds}
    report["pause_seconds"] = args.pause
    log: dict[str, Any] = {
        "ms": defaultdict(list),
        "errors": defaultdict(int),
        "over_time": defaultdict(list),
    }
    people: list[Any] = []
    context = ssl.create_default_context(cafile=args.ca)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=200)
    async with (
        httpx.AsyncClient(timeout=60) as inside,
        httpx.AsyncClient(timeout=30, verify=context, limits=limits) as http,
    ):
        try:
            start = time.perf_counter()
            teacher = await account(inside, "teacher")
            people.append(teacher)
            learners = await asyncio.gather(
                *(account(inside, "student") for _ in range(args.users))
            )
            people += learners
            report["accounts_seconds"] = round(time.perf_counter() - start, 1)
            room = await teacher.call("POST", f"{CORE}/classes", json={"name": "Load"})
            items = (await teacher.call("GET", f"{CORE}/mi-test"))["items"]

            async def enrol(n: int, person: Any) -> None:
                answers = likert(items, TASTES[n % 3], random.Random(n))  # noqa: S311
                await person.call("POST", f"{CORE}/mi-test", json={"answers": answers})
                await person.call("POST", f"{CORE}/classes/join", json={"code": room["join_code"]})

            await asyncio.gather(*(enrol(n, s) for n, s in enumerate(learners)))
            files = {"file": ("load.pdf", one_page_pdf([*QUICK_LINES]), "application/pdf")}
            content = "http://content:8000"
            form = {"class_id": room["id"]}
            made = await teacher.call("POST", f"{content}/courses", files=files, data=form)
            course = made["course_id"]
            for level in ("data", "information"):
                quiz = f"{content}/courses/{course}/quizzes/{level}"
                await teacher.until(quiz, lambda q: q["status"] == "ready")

            log["began"] = time.monotonic()
            until = log["began"] + args.seconds
            await asyncio.gather(
                *(
                    Learner(http, args.url, person, n, args.pause).study(
                        log, course, until, uploads=n < UPLOADERS
                    )
                    for n, person in enumerate(learners)
                )
            )
        finally:
            for person in people:
                await person.call("DELETE", f"{CORE}/users/me", json={"password": PASSWORD})
    checks["accounts erased"] = True
    every = [v for values in log["ms"].values() for v in values]
    report["requests"] = len(every)
    report["requests_per_second"] = round(len(every) / args.seconds, 1)
    report["ms"] = {
        name: {"n": len(v), "p50": p(v, 0.5), "p95": p(v, 0.95), "max": round(max(v))}
        for name, v in sorted(log["ms"].items())
    }
    report["p95_ms"] = p(every, 0.95)
    later = [ms for ten, v in log["over_time"].items() if ten >= RUSH for ms in v]
    report["p95_ms_after_20_s"] = p(later, 0.95)
    report["p95_ms_every_10_s"] = [p(v, 0.95) for _, v in sorted(log["over_time"].items())]
    report["errors"] = dict(log["errors"])
    checks["no request fails"] = not log["errors"]
    settled = f"95% of requests take under {API_P95_MS} ms once all have arrived"
    checks[settled] = report["p95_ms_after_20_s"] < API_P95_MS
    print(json.dumps({"checks": checks, **report}, indent=1))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=50)
    parser.add_argument("--seconds", type=int, default=45)
    parser.add_argument("--pause", type=float, default=5, help="seconds between two clicks")
    parser.add_argument("--url", default="https://caddy:8443/api")
    parser.add_argument("--ca", default="/ca.crt")
    sys.exit(asyncio.run(main(parser.parse_args())))
