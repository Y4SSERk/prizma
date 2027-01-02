"""Class groups read their own formats (F17); exam questions are new and for core only (F19)."""

import asyncio
import uuid

import pytest
from sqlalchemy import func, select

from content_service.cache import DbCache
from content_service.models import AdaptedOutput, Course, Job, Quiz
from content_service.pipeline.generate import FormatGenerator
from content_service.pipeline.graph import build_graph
from content_service.pipeline.quiz import validate
from content_service.pipeline.routing import INTELLIGENCES, nearest_group
from content_service.worker import Worker

KEY = {"X-API-Key": "core"}


def liking(*names: str) -> list[float]:
    return [0.9 if i in names else 0.3 for i in INTELLIGENCES]


WORDS = liking("linguistic", "logical_mathematical", "spatial")
MOVERS = liking("bodily_kinesthetic", "musical", "interpersonal")
THINKERS = liking("spatial", "naturalistic", "existential")  # shares spatial with WORDS


def sub() -> str:
    return str(uuid.uuid4())


class OneAtATime(DbCache):
    """The tests' single connection cannot serve two queries at once."""

    def __init__(self, sessionmaker):
        super().__init__(sessionmaker)
        self.lock = asyncio.Lock()

    async def get_formats(self, keys):
        async with self.lock:
            return await super().get_formats(keys)

    async def put_formats(self, rows):
        async with self.lock:
            return await super().put_formats(rows)


@pytest.fixture
def work(settings, sessionmaker, tmp_path, fake_llm):
    async def drain() -> None:
        llm, cache = fake_llm.client(), OneAtATime(sessionmaker)
        quiet = settings.model_copy(update={"worker_heartbeat_path": str(tmp_path / "hb")})
        graph, writer = build_graph(llm, cache), FormatGenerator(llm, cache, max_wait=60)
        worker = Worker(quiet, sessionmaker, graph, writer, worker_id="t", llm=llm, cache=cache)
        while await worker.run_once():
            pass

    return drain


@pytest.fixture
async def shared(api, core, sample_pdf):
    """A lesson for a class with three groups, and one student of each (plus one untested)."""
    teacher, students = sub(), [sub() for _ in range(4)]
    class_id = core.add_class(teacher, *students)
    core.class_profiles[class_id] = [0.5] * 9
    core.class_groups[class_id] = [WORDS, MOVERS, THINKERS]
    for student, profile in zip(students, (WORDS, MOVERS, THINKERS), strict=False):
        core.profiles[student] = profile
    token = api.token("teacher", teacher)
    made = await api.upload(token, sample_pdf, class_id=class_id)
    assert made.status_code == 202, made.text
    heads = [api.bearer(api.token(sub=s)) for s in students]
    return made.json()["course_id"], class_id, api.bearer(token), heads


async def test_each_group_reads_its_own_formats(api, shared, work, session):
    cid, _, teacher, (words, movers, thinkers, untested) = shared
    await work()
    path = f"/lessons/{cid}/levels/data"
    seen = []
    for head in (words, movers, thinkers, untested):
        out = (await api.client.get(path, headers=head)).json()
        assert out["status"] in ("complete", "ready")  # written at upload: nobody waits
        assert [f["intelligence"] for f in out["sections"][0]["formats"]] == out["intelligences"]
        seen.append(set(out["intelligences"]))
        listed = (await api.client.get(f"/courses/{cid}", headers=head)).json()
        assert listed["top_intelligences"] == out["intelligences"]
    assert seen[1] == {"bodily_kinesthetic", "musical", "interpersonal"}
    assert seen[2] == {"spatial", "naturalistic", "existential"}
    assert seen[0] == seen[3] == {"linguistic", "logical_mathematical", "spatial"}
    # The teacher may read as any group; a student may not choose.
    as_movers = (await api.client.get(f"{path}?group=1", headers=teacher)).json()
    assert set(as_movers["intelligences"]) == seen[1]
    forced = (await api.client.get(f"{path}?group=1", headers=words)).json()
    assert set(forced["intelligences"]) == seen[0]


async def test_three_groups_cost_at_most_nine_formats(api, shared, work, session, fake_llm):
    """The week 10-11 gate, per section and level; shared formats are written once."""
    await work()
    per_place = (
        select(func.count())
        .select_from(AdaptedOutput)
        .group_by(AdaptedOutput.text_hash, AdaptedOutput.dikw_level)
    )
    counts = list(await session.scalars(per_place))
    assert counts and max(counts) <= 9
    assert set(counts) == {8}  # spatial serves two groups


async def test_a_deeper_level_is_written_only_for_the_group_that_opens_it(
    api, shared, work, session
):
    cid, _, _, (words, movers, thinkers, _) = shared
    await work()
    path = f"/lessons/{cid}/levels/knowledge"
    first = (await api.client.get(path, headers=words)).json()
    second = (await api.client.get(path, headers=movers)).json()
    again = (await api.client.get(path, headers=words)).json()
    assert len(first["job_ids"]) == len(second["job_ids"]) == 1
    assert set(first["job_ids"]).isdisjoint(second["job_ids"])
    assert again["job_ids"] == first["job_ids"]  # not queued twice
    # The third group needs Pictures too, which the first job already writes.
    last = (await api.client.get(path, headers=thinkers)).json()
    assert set(first["job_ids"]) < set(last["job_ids"]) and len(last["job_ids"]) == 2
    job = await session.get(Job, uuid.UUID(last["job_ids"][-1]))
    assert set(job.payload["intelligences"]) == {"naturalistic", "existential"}
    await work()
    for head in (words, movers, thinkers):
        assert (await api.client.get(path, headers=head)).status_code == 200


async def test_one_group_is_the_class_average(api, core, sample_pdf, session):
    teacher = sub()
    class_id = core.add_class(teacher)
    core.class_profiles[class_id] = MOVERS
    core.class_groups[class_id] = [MOVERS]
    made = await api.upload(api.token("teacher", teacher), sample_pdf, class_id=class_id)
    course = await session.get(Course, uuid.UUID(made.json()["course_id"]))
    assert course.groups == []
    assert set(course.top_intelligences) == {"bodily_kinesthetic", "musical", "interpersonal"}


def test_nearest_group_ignores_how_generously_someone_rates():
    low_mover = [s * 0.5 for s in MOVERS]
    high_mover = [min(1, s + 0.1) for s in MOVERS]
    for profile in (low_mover, high_mover):
        assert nearest_group(profile, [WORDS, MOVERS]) == 1
    assert nearest_group(None, [WORDS, MOVERS]) == 0


# --- exams ---------------------------------------------------------------------------------------


@pytest.fixture
async def keys(app, core):
    core.keys = {"core": ["quiz:read", "exams:write"], "other": ["predict:read"]}
    await app.state.keys.refresh()


def order(cid: str, class_id: str, exam: str, *levels: str) -> dict:
    return {
        "exam_id": exam,
        "course_id": cid,
        "class_id": class_id,
        "levels": levels or ["data", "information"],
    }


async def test_exam_questions_are_new_and_hidden(api, shared, work, keys, session):
    cid, class_id, _, (student, *_) = shared
    await work()
    exam = sub()
    body = order(cid, class_id, exam)
    for queued in (2, 0):  # asking twice queues once
        resp = await api.client.post("/internal/exams", json=body, headers=KEY)
        assert (resp.status_code, resp.json()) == (202, {"queued": queued})
    path = f"/internal/exams/{exam}"
    assert (await api.client.get(path, headers=KEY)).json()["status"] == "writing"
    await work()
    made = (await api.client.get(path, headers=KEY)).json()
    assert made["status"] == "ready"
    assert [q["level"] for q in made["questions"]] == sorted(q["level"] for q in made["questions"])
    assert all(q["options"][q["correct"]].startswith("right") for q in made["questions"])
    practice = set()
    for level in ("information", "data"):  # information had no practice quiz before the exam
        quiz = (await api.client.get(f"/courses/{cid}/quizzes/{level}", headers=student)).json()
        practice |= {q["stem"] for q in quiz["questions"]}
    assert practice and practice.isdisjoint(q["stem"] for q in made["questions"])
    # Neither the learner's route nor the grading route gives an exam away.
    exams = list(await session.scalars(select(Quiz.id).where(Quiz.exam_id == uuid.UUID(exam))))
    assert quiz["quiz_id"] not in {str(i) for i in exams}
    for quiz_id in exams:
        got = await api.client.get(f"/internal/quizzes/{quiz_id}", headers=KEY)
        assert got.status_code == 404
    # A second exam does not repeat the first.
    later = sub()
    await api.client.post("/internal/exams", json=order(cid, class_id, later, "data"), headers=KEY)
    await work()
    second = (await api.client.get(f"/internal/exams/{later}", headers=KEY)).json()["questions"]
    assert {q["stem"] for q in second}.isdisjoint({q["stem"] for q in made["questions"]} | practice)


async def test_exam_routes_refuse_strangers_and_other_classes(api, shared, work, keys):
    cid, class_id, *_ = shared
    body = order(cid, class_id, sub())
    early = await api.client.post("/internal/exams", json=body, headers=KEY)
    assert early.status_code == 409  # the lesson is still being read
    await work()
    for headers, status in (({}, 401), ({"X-API-Key": "other"}, 403)):
        for method, path in (
            ("POST", "/internal/exams"),
            ("GET", f"/internal/exams/{sub()}"),
            ("GET", f"/internal/courses/{cid}"),
        ):
            sent = {"json": body} if method == "POST" else {}
            got = await api.client.request(method, path, headers=headers, **sent)
            assert got.status_code == status
    for wrong in (order(cid, sub(), sub()), order(sub(), class_id, sub())):
        got = await api.client.post("/internal/exams", json=wrong, headers=KEY)
        assert got.status_code == 404
    bad = order(cid, class_id, sub(), "genius")
    assert (await api.client.post("/internal/exams", json=bad, headers=KEY)).status_code == 422
    assert (await api.client.get(f"/internal/exams/{sub()}", headers=KEY)).status_code == 404


async def test_a_failed_exam_can_be_asked_for_again(api, shared, work, keys, fake_llm, session):
    cid, class_id, *_ = shared
    await work()
    body = order(cid, class_id, sub(), "data")
    await api.client.post("/internal/exams", json=body, headers=KEY)
    job = await session.scalar(select(Job).where(Job.payload.has_key("exam_id")))
    job.status = "failed"
    await session.commit()
    path = f"/internal/exams/{body['exam_id']}"
    assert (await api.client.get(path, headers=KEY)).json()["status"] == "failed"
    again = await api.client.post("/internal/exams", json=body, headers=KEY)
    assert again.json() == {"queued": 1}


async def test_course_key(api, shared, work, keys):
    cid, class_id, *_ = shared
    await work()
    out = (await api.client.get(f"/internal/courses/{cid}", headers=KEY)).json()
    assert (out["class_id"], out["status"]) == (class_id, "ready")
    assert 2 <= len(out["concepts"]) <= 4
    assert (await api.client.get(f"/internal/courses/{sub()}", headers=KEY)).status_code == 404


def test_reworded_questions_are_dropped():
    def raw(concept: int, stem: str) -> dict:
        return {
            "concept": concept,
            "stem": stem,
            "answer": "right",
            "distractors": ["a", "b", "c"],
            "explanation": "Because.",
        }

    seen = ["What does ATP store in the cell?", "Where does glycolysis happen first?"]
    new = [raw(c, f"{w} question number {c}?") for c in (1, 2) for w in ("Which", "Whose")]
    copies = [raw(1, "what does ATP store in the cell"), raw(1, "What does ATP store in a cell?")]
    kept = validate({"questions": copies + new}, 2, seen)
    assert len(kept) == 4 and all("number" in q.stem for q in kept)
    with pytest.raises(ValueError):
        validate({"questions": copies}, 1, seen)


async def test_a_lesson_has_five_exams_a_day(api, shared, work, keys):
    cid, class_id, *_ = shared
    await work()
    exams = [sub() for _ in range(6)]
    codes = []
    for exam in (*exams, exams[0]):
        r = await api.client.post(
            "/internal/exams", json=order(cid, class_id, exam, "data"), headers=KEY
        )
        codes.append(r.status_code)
    assert codes == [202] * 5 + [429, 202]  # the first one may still be asked for again
