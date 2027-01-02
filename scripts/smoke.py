"""End-to-end check through Caddy: MI test, upload, lesson, quiz, next level, class, erasure.

    uv run python scripts/smoke.py --pdf ml/corpus/nasa-water-cycle.pdf
    uv run python scripts/smoke.py --quick          # kind and CD: a one-page PDF, the mock LLM

It creates throw-away accounts and deletes them at the end, which also checks the erasure.
Prints one JSON report; exit code 1 when a check fails.
"""

import argparse
import json
import ssl
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
LEVELS = ("data", "information", "knowledge", "wisdom")
PASSWORD = f"smoke-{uuid.uuid4().hex}"

QUICK_LINES = [
    "1 The Water Cycle",
    "The water cycle is the movement of water between the ocean, the air and the land.",
    "Evaporation is the change of liquid water into water vapour when the sun heats it.",
    "Condensation is the change of water vapour into droplets when the vapour rises and cools.",
    "Precipitation is water that falls from clouds as rain or snow.",
    "Runoff is precipitation that flows over land into rivers and back to the ocean.",
    "Evaporation depends on heat, so a warm ocean gives more water vapour than a cold one.",
    "Condensation forms clouds, and precipitation starts when the droplets become heavy.",
]


def one_page_pdf(lines: list[str]) -> bytes:
    text = "".join(f"({line}) Tj T*\n" for line in lines)
    stream = f"BT /F1 10 Tf 16 TL 40 780 Td\n{text}ET".encode()
    bodies = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 5 0 R"
        b" /Resources << /Font << /F1 4 0 R >> >> >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(bodies, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref
    return bytes(out)


RENEW_AFTER = 600.0  # seconds; access tokens live 15 minutes, a long PDF takes more


class Smoke:
    def __init__(self, client: httpx.Client, timeout: float, reading: float = 0) -> None:
        self.client = client
        self.timeout = timeout
        self.reading = reading
        self.report: dict[str, Any] = {"checks": {}}
        # First token of an account -> its current token, refresh cookie and age.
        self.sessions: dict[str, tuple[str, httpx.Cookies, float]] = {}

    def check(self, name: str, ok: bool, detail: object = None) -> None:
        self.report["checks"][name] = ok if ok or detail is None else f"FAILED: {detail}"
        print(f"{'ok  ' if ok else 'FAIL'} {name}{'' if ok else f': {detail}'}", file=sys.stderr)

    def call(self, method: str, path: str, who: str | None = None, **kw: Any) -> httpx.Response:
        headers = {"Authorization": f"Bearer {self.current(who)}"} if who else {}
        return self.client.request(method, f"/api{path}", headers=headers, **kw)

    def current(self, who: str) -> str:
        """The account's valid access token, renewed with its refresh cookie when it gets old."""
        token, cookies, since = self.sessions.get(who, (who, None, 0.0))
        if cookies is None or time.monotonic() - since < RENEW_AFTER:
            return token
        self.client.cookies = cookies
        token = self.client.post("/api/core/auth/refresh").raise_for_status().json()["access_token"]
        return self.remember(who, token)

    def remember(self, who: str, token: str) -> str:
        self.sessions[who] = (token, httpx.Cookies(self.client.cookies), time.monotonic())
        self.client.cookies.clear()  # two people share this client
        return token

    def get(self, path: str, who: str) -> Any:
        return self.call("GET", path, who).raise_for_status().json()

    def wait(self, path: str, who: str, done: Any, pause: float = 0.5) -> tuple[Any, float]:
        start = time.perf_counter()
        while True:
            data = self.get(path, who)
            if done(data):
                return data, time.perf_counter() - start
            if time.perf_counter() - start > self.timeout:
                raise TimeoutError(f"{path} not ready after {self.timeout:.0f} s")
            time.sleep(pause)

    def account(self, role: str) -> str:
        who = {"email": f"smoke-{uuid.uuid4().hex[:12]}@example.com", "password": PASSWORD}
        self.call("POST", "/core/auth/register", json=who | {"role": role}).raise_for_status()
        login = self.call("POST", "/core/auth/login", json=who).raise_for_status()
        token = login.json()["access_token"]
        return self.remember(token, token)

    def upload(self, who: str, pdf: bytes, **form: str) -> dict[str, str]:
        files = {"file": ("smoke.pdf", pdf, "application/pdf")}
        sent = self.call("POST", "/content/courses", who, files=files, data=form)
        return sent.raise_for_status().json()

    def spent(self, job: dict[str, Any]) -> dict[str, int]:
        found = job.get("result") or {}
        calls = [found, found.get("llm") or {}]
        return {
            k: sum(c.get(k) or 0 for c in calls)
            for k in ("prompt_tokens", "cached_tokens", "completion_tokens")
        }

    def master(self, course: str, level: str, who: str) -> tuple[str | None, int, float]:
        """Take the quiz until the level is mastered, learning the key from the corrections."""
        quiz, seconds = self.wait(
            f"/content/courses/{course}/quizzes/{level}", who, lambda q: q["status"] == "ready"
        )
        self.report.setdefault("quiz_seconds", {})[level] = round(seconds, 1)
        tried: dict[str, int] = {q["id"]: 0 for q in quiz["questions"]}
        for question in quiz["questions"]:  # the mock LLM marks its right answers
            for n, option in enumerate(question["options"]):
                if option.startswith("right "):
                    tried[question["id"]] = n
        for attempt in range(1, 16):
            answers = [{"question_id": q, "choice": c} for q, c in tried.items()]
            body = {"quiz_id": quiz["quiz_id"], "answers": answers}
            result = self.call("POST", "/core/attempts", who, json=body).raise_for_status().json()
            for a in result["answers"]:
                if not a["correct"]:
                    tried[a["question_id"]] = (tried[a["question_id"]] + 1) % 4
            if result["level"]["next_step"] == "advance":
                self.own_words(quiz, result["answers"], who)
                return result["unlocked_level"], attempt, result["level"]["mastery"]
        return None, attempt, result["level"]["mastery"]

    def own_words(self, quiz: dict[str, Any], answers: list[dict[str, Any]], who: str) -> None:
        """The explanation itself, said back, is a right answer; about something else, a wrong one.
        Without a grading model (kind has none) the service must say so instead of guessing."""
        solved = next(a for a in answers if a["correct"])
        body = {"quiz_id": quiz["quiz_id"], "question_id": solved["question_id"]}
        got = []
        for text in (solved["explanation"], "My bicycle needs a new bell."):
            answer = self.call("POST", "/core/open-answers", who, json=body | {"answer": text})
            got.append(answer.json()["grade"] if answer.status_code == 200 else answer.status_code)
        self.check("own words are graded", got in (["right", "wrong"], [503, 503]), got)

    def refusals(self, student: str, other: str, course: str) -> None:
        expect = [
            ("no token", "GET", "/content/courses", None, 401),
            ("forged token", "GET", "/core/auth/me", student[:-6] + "AAAAAA", 401),
            ("wrong role", "POST", "/core/classes", student, 403),
            ("another user's course", "GET", f"/content/courses/{course}", other, 404),
            (
                "quiz of a later level",
                "GET",
                f"/content/courses/{course}/quizzes/wisdom",
                student,
                403,
            ),
            ("prediction without a key", "POST", "/inference/predict/dikw", None, 401),
            ("prediction with a user token", "POST", "/inference/predict/dikw", student, 401),
            ("internal route", "GET", f"/content/internal/quizzes/{uuid.uuid4()}", None, 404),
            ("metrics", "GET", "/core/metrics", None, 404),
        ]
        for name, method, path, who, status in expect:
            body = {"json": {"name": "x"}} if method == "POST" else {}
            got = self.call(method, path, who, **body).status_code
            self.check(f"refused: {name}", got == status, f"got {got}, wanted {status}")

    def run(self, pdf: bytes, full: bool) -> None:
        people: list[str] = []
        try:
            people.append(student := self.account("student"))
            people.append(teacher := self.account("teacher"))
            items = self.get("/core/mi-test", student)["items"]
            answers = {i["id"]: 2 for i in items}
            answers |= {i: 5 for i in answers if i.startswith(("linguistic", "logical", "spatial"))}
            profile = self.call("POST", "/core/mi-test", student, json={"answers": answers})
            top = profile.raise_for_status().json()["top"]

            start = time.perf_counter()
            made = self.upload(student, pdf)
            course = made["course_id"]
            lesson, _ = self.wait(
                f"/content/lessons/{course}/levels/data",
                student,
                lambda d: any(len(s["formats"]) == 3 for s in d["sections"]),
            )
            first = round(time.perf_counter() - start, 1)
            self.report["first_formats_seconds"] = first
            self.report["pages"] = self.get(f"/content/courses/{course}", student)["page_count"]
            self.check("first 3 formats in under 60 s", first < 60, first)
            self.check("formats follow the MI profile", lesson["intelligences"] == top, top)
            self.refusals(student, teacher, course)

            time.sleep(self.reading)
            _, tries, _ = self.master(course, "data", student)
            time.sleep(self.reading)
            opened, more, mastery = self.master(course, "information", student)
            self.report["quiz_rounds"] = {"data": tries, "information": more}
            self.check("mastery opens the next level", opened == "knowledge", mastery)
            _, seconds = self.wait(
                f"/content/lessons/{course}/levels/knowledge",
                student,
                lambda d: any(len(s["formats"]) == 3 for s in d["sections"]),
            )
            self.report["deeper_level_seconds"] = round(seconds, 1)
            self.check("the opened level reads in under 20 s", seconds < 20, seconds)
            self.check(
                "reviews are planned", bool(self.get("/core/reviews?due_only=false", student))
            )

            room = self.call("POST", "/core/classes", teacher, json={"name": "Smoke"}).json()
            join = {"code": room["join_code"]}
            self.call("POST", "/core/classes/join", student, json=join).raise_for_status()
            shared = self.upload(teacher, one_page_pdf(QUICK_LINES), class_id=room["id"])
            path = f"/content/courses/{shared['course_id']}"
            seen = [self.call("GET", path, who).status_code for who in people]
            self.check("teacher and student see the class lesson", seen == [200, 200], seen)

            wrong = {"email": "nobody@example.com", "password": uuid.uuid4().hex}
            tries = [
                self.call("POST", "/core/auth/login", json=wrong).status_code for _ in range(6)
            ]
            refused = tries == [401] * 5 + [429]
            self.check("sixth wrong password in a minute refused", refused, tries)

            if full:
                self.costs(student, made, pdf)
        finally:
            for who in people:
                self.erase(who)

    def erase(self, who: str) -> None:
        """A failure is reported, and does not keep the next account from being erased."""
        try:
            gone = self.call("DELETE", "/core/users/me", who, json={"password": PASSWORD})
            ok, detail = gone.status_code == 204, gone.text[:200]
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            ok, detail = False, repr(exc)[:200]
        name = "account erased"
        if self.report["checks"].get(name, True) is True:  # keep the first failure
            self.check(name, ok, detail)

    def costs(self, student: str, made: dict[str, str], pdf: bytes) -> None:
        """Read every section (Data + Information) one after the other, then the same PDF again."""

        def whole(made: dict[str, str]) -> dict[str, int]:
            job, _ = self.wait(f"/content/jobs/{made['job_id']}", student, _finished)
            path = f"/content/lessons/{made['course_id']}/levels/data"
            jobs, waits = {job["result"]["generate_job_id"]}, []
            for n in range(self.get(path, student)["total_sections"]):

                def readable(level: dict[str, Any], n: int = n) -> bool:
                    jobs.update(level["job_ids"])
                    return len(level["sections"][n]["formats"]) == 3

                waits.append(round(self.wait(f"{path}?section={n}", student, readable)[1], 1))
            done = [self.wait(f"/content/jobs/{j}", student, _finished)[0] for j in jobs]
            parts = [self.spent(job), *map(self.spent, done)]
            self.report.setdefault("section_wait_seconds", []).append(waits)
            return {k: sum(p[k] for p in parts) for k in parts[0]}

        self.report["tokens"] = spent = whole(made)
        # The provider does not count the prompt prefix it has cached toward the quota.
        total = spent["prompt_tokens"] + spent["completion_tokens"] - spent["cached_tokens"]
        self.check("lesson within 35k tokens", total <= 35_000, total)
        again = whole(self.upload(student, pdf))
        self.check("the same PDF again costs 0 tokens", sum(again.values()) == 0, again)


def _finished(job: dict[str, Any]) -> bool:
    return job["status"] in ("succeeded", "failed")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="https://localhost:8443")
    parser.add_argument("--ca", type=Path, default=ROOT / "secrets" / "caddy_root.crt")
    parser.add_argument("--pdf", type=Path, help="default: a one-page PDF made here")
    parser.add_argument("--quick", action="store_true", help="skip the token and cache checks")
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--reading",
        type=float,
        default=0,
        help="seconds spent on a level before its quiz; a free LLM's quota is per minute",
    )
    args = parser.parse_args()
    verify: Any = True
    if args.url.startswith("https"):
        verify = ssl.create_default_context(cafile=args.ca)
    pdf = args.pdf.read_bytes() if args.pdf else one_page_pdf(QUICK_LINES)
    with httpx.Client(base_url=args.url, verify=verify, timeout=30) as client:
        smoke = Smoke(client, args.timeout, args.reading)
        try:
            smoke.run(pdf, full=not args.quick)
        except (httpx.HTTPError, TimeoutError, KeyError, ValueError) as exc:  # bad JSON too
            smoke.check("run", False, repr(exc)[:300])
    print(json.dumps(smoke.report, indent=1))
    return 0 if all(v is True for v in smoke.report["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
