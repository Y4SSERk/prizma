"""Exams with a deadline (F19), class groups (F17) and the teacher's dashboard (F18)."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, update

from core_service.learning import MI_TEST
from core_service.models import Attempt, Exam, ExamSubmission, Mastery


def later(**delta: float) -> str:
    return (datetime.now(UTC) + timedelta(**delta)).isoformat()


@pytest.fixture
async def room(client, api, services):
    """A class with two students and a lesson on two concepts."""
    _, teacher = await api.user("teacher")
    made = (await client.post("/classes", json={"name": "2B"}, headers=teacher)).json()
    students = [await api.user() for _ in range(2)]
    for _, auth in students:
        join = await client.post("/classes/join", json={"code": made["join_code"]}, headers=auth)
        assert join.status_code == 200
    course = services.add_course(made["id"], "atp", "glucose")
    return made["id"], course, teacher, students


async def draft(client, room, **kw):
    class_id, course, teacher, _ = room
    body = {"course_id": course, "title": "Chapter 1", "levels": ["information", "data"]} | kw
    return await client.post(f"/classes/{class_id}/exams", json=body, headers=teacher)


@pytest.fixture
async def published(client, room):
    exam = (await draft(client, room)).json()["id"]
    resp = await client.post(
        f"/exams/{exam}/publish", json={"due_at": later(hours=1)}, headers=room[2]
    )
    assert resp.status_code == 200, resp.text
    return exam


async def close(session, exam: str) -> None:
    past = datetime.now(UTC) - timedelta(hours=1)
    await session.execute(update(Exam).where(Exam.id == uuid.UUID(exam)).values(due_at=past))
    await session.commit()
    session.expire_all()


def choices(detail: dict, wrong: int = 0, blank: int = 0) -> dict:
    picked = [
        {"question_id": q["id"], "choice": 0 if n < wrong else 1}
        for n, q in enumerate(detail["questions"])
    ]
    return {"answers": picked[: len(picked) - blank]}


async def test_an_exam_from_draft_to_results(client, room, services, session):
    class_id, _, teacher, [(_, ana), (_, ben)] = room
    made = (await draft(client, room)).json()
    assert (made["status"], made["levels"]) == ("draft", ["data", "information"])
    url = f"/exams/{made['id']}"
    seen = (await client.get(url, headers=teacher)).json()
    assert (seen["total"], seen["questions"][0]["correct"]) == (8, 1)
    assert (await client.get(url, headers=ana)).status_code == 404  # a draft does not exist
    assert (await client.get("/exams", headers=ana)).json() == []

    weak = seen["questions"][0]["id"]
    body = {"due_at": later(days=2), "dropped": [weak]}
    out = (await client.post(f"{url}/publish", json=body, headers=teacher)).json()
    assert (out["status"], out["total"]) == ("open", 7)

    paper = await client.get(url, headers=ana)
    assert 'explanation":"' not in paper.text
    shown = paper.json()["questions"]
    assert len(shown) == 7 and all(q["correct"] is None and q["page"] is None for q in shown)
    sent = await client.post(f"{url}/submission", json=choices(paper.json(), 2), headers=ana)
    assert sent.status_code == 201, sent.text
    assert (sent.json()["status"], sent.json()["score"]) == ("submitted", None)
    waiting = (await client.get(url, headers=ana)).json()
    assert (waiting["questions"], waiting["score"]) == ([], None)

    results = (await client.get(url, headers=teacher)).json()
    assert [r["score"] for r in results["results"]] == [5]
    assert sum(q["right"] for q in results["questions"]) == 5

    await close(session, made["id"])
    final = (await client.get(url, headers=ana)).json()
    assert (final["status"], final["score"]) == ("closed", 5)
    assert sorted(q["choice"] for q in final["questions"]) == [0, 0, 1, 1, 1, 1, 1]
    assert final["questions"][0]["explanation"]
    missed = (await client.get(url, headers=ben)).json()  # did not take it: may learn from it
    assert (missed["score"], missed["questions"][0]["correct"]) == (None, 1)
    listed = (await client.get(f"/exams?class_id={class_id}", headers=ben)).json()
    assert [(e["status"], e["submissions"]) for e in listed] == [("closed", None)]


async def test_one_attempt_which_feeds_knowledge_tracing(client, room, published, session):
    _class_id, course, _teacher, [(ana, auth), _] = room
    url = f"/exams/{published}"
    paper = (await client.get(url, headers=auth)).json()
    answers = choices(paper, blank=1)
    assert (await client.post(f"{url}/submission", json=answers, headers=auth)).status_code == 201
    again = await client.post(f"{url}/submission", json=answers, headers=auth)
    assert again.status_code == 409
    who = uuid.UUID(ana["id"])
    count = select(func.count(), func.sum(func.cast(Attempt.correct, Attempt.choice.type)))
    assert (await session.execute(count.where(Attempt.user_id == who))).one() == (8, 7)
    marks = list(await session.scalars(select(Mastery).where(Mastery.user_id == who)))
    assert {(m.concept, m.dikw_level) for m in marks} == {
        (c, lv) for c in ("atp", "glucose") for lv in ("data", "information")
    }
    progress = (await client.get(f"/progress/{course}", headers=auth)).json()
    assert progress["answered"] == 8


async def test_the_order_of_questions_differs_between_students(client, room, published):
    orders = []
    for _, auth in room[3] * 2:
        paper = (await client.get(f"/exams/{published}", headers=auth)).json()
        orders.append([q["id"] for q in paper["questions"]])
    assert orders[0] == orders[2] and orders[0] != orders[1]
    assert sorted(orders[0]) == sorted(orders[1])


async def test_after_the_deadline(client, room, published, session):
    _, _, teacher, [(_, auth), _] = room
    url = f"/exams/{published}"
    paper = (await client.get(url, headers=auth)).json()
    just_over = datetime.now(UTC) - timedelta(seconds=20)
    await session.execute(
        update(Exam).where(Exam.id == uuid.UUID(published)).values(due_at=just_over)
    )
    await session.commit()
    session.expire_all()
    # Within the grace minute: the answers are still hidden, and a late click still counts.
    assert (await client.get(url, headers=auth)).json()["questions"][0]["correct"] is None
    await close(session, published)
    late = await client.post(f"{url}/submission", json=choices(paper), headers=auth)
    assert (late.status_code, late.json()["detail"]) == (409, "The deadline has passed")
    moved = {"due_at": later(days=1)}  # the answers are out: it cannot open again
    assert (await client.post(f"{url}/publish", json=moved, headers=teacher)).status_code == 409


async def test_the_deadline_can_move_but_not_the_questions(client, room, published):
    url, teacher = f"/exams/{published}", room[2]
    moved = await client.post(f"{url}/publish", json={"due_at": later(days=3)}, headers=teacher)
    assert moved.status_code == 200
    question = (await client.get(url, headers=teacher)).json()["questions"][0]["id"]
    body = {"due_at": later(days=3), "dropped": [question]}
    assert (await client.post(f"{url}/publish", json=body, headers=teacher)).status_code == 409


@pytest.mark.parametrize(
    "due", [later(minutes=-5), later(minutes=1), later(days=400), "2027-06-01T10:00:00"]
)
async def test_bad_deadlines(client, room, due):
    exam = (await draft(client, room)).json()["id"]
    resp = await client.post(f"/exams/{exam}/publish", json={"due_at": due}, headers=room[2])
    assert resp.status_code == 422


async def test_publishing_needs_enough_finished_questions(client, room, services):
    exam, teacher = (await draft(client, room)).json()["id"], room[2]
    url = f"/exams/{exam}"
    ids = [q["id"] for q in (await client.get(url, headers=teacher)).json()["questions"]]
    body = {"due_at": later(days=1), "dropped": ids[:6]}
    assert (await client.post(f"{url}/publish", json=body, headers=teacher)).status_code == 422
    services.exam_status = "writing"
    body = {"due_at": later(days=1)}
    assert (await client.post(f"{url}/publish", json=body, headers=teacher)).status_code == 409
    services.exam_status = "failed"
    assert (await client.get(url, headers=teacher)).json()["writing"] == "failed"
    assert (await client.post(f"{url}/retry", headers=teacher)).status_code == 204


async def test_who_may_do_what_with_exams(client, api, room, published, services, session):
    class_id, course, teacher, [(_, auth), _] = room
    _, stranger = await api.user()
    _, other = await api.user("teacher")
    url, body = f"/exams/{published}", {"due_at": later(days=1)}
    for who in (stranger, other):
        assert (await client.get(url, headers=who)).status_code == 404
        sent = await client.post(f"{url}/submission", json={"answers": []}, headers=who)
        assert sent.status_code == 404
        assert (await client.get(f"/exams?class_id={class_id}", headers=who)).json() == []
    for who in (stranger, other, auth):
        assert (await client.post(f"{url}/publish", json=body, headers=who)).status_code == 404
        assert (await client.post(f"{url}/retry", headers=who)).status_code == 404
        assert (await client.delete(url, headers=who)).status_code == 404
        new = {"course_id": course, "title": "x", "levels": ["data"]}
        made = await client.post(f"/classes/{class_id}/exams", json=new, headers=who)
        assert made.status_code == 404
    own = await client.post(f"{url}/submission", json={"answers": []}, headers=teacher)
    assert own.status_code == 403
    assert (await client.get(url)).status_code == 401
    # Answers of another exam, or one answered twice.
    paper = (await client.get(url, headers=auth)).json()
    one = choices(paper)["answers"][0]
    for answers in ([one, one], [{"question_id": str(uuid.uuid4()), "choice": 1}]):
        bad = await client.post(f"{url}/submission", json={"answers": answers}, headers=auth)
        assert bad.status_code == 422
    assert await session.scalar(select(func.count()).select_from(ExamSubmission)) == 0
    assert (await client.delete(url, headers=teacher)).status_code == 204
    assert (await client.get(url, headers=auth)).status_code == 404


async def test_an_exam_needs_a_ready_lesson_of_the_class(client, room, services):
    class_id = room[0]
    private = services.add_course(None, "atp")
    reading = services.add_course(class_id, "atp", status="processing")
    assert (await draft(client, room, course_id=private)).status_code == 404
    assert (await draft(client, room, course_id=str(uuid.uuid4()))).status_code == 404
    assert (await draft(client, room, course_id=reading)).status_code == 409
    services.content_down = True
    assert (await draft(client, room)).status_code == 503
    services.content_down = False
    assert (await client.get("/exams", headers=room[2])).json() == []  # nothing was stored
    for _ in range(5):
        assert (await draft(client, room)).status_code == 201
    assert (await draft(client, room)).status_code == 429


# --- groups --------------------------------------------------------------------------------------


async def take_test(client, auth, liked: str) -> None:
    answers = {i["id"]: 5 if i["intelligence"] == liked else 2 for i in MI_TEST["items"]}
    resp = await client.post("/mi-test", json={"answers": answers}, headers=auth)
    assert resp.status_code == 200


async def test_class_groups_and_a_students_own_scores(client, room, services):
    class_id, _, teacher, [(ana, a), (ben, b)] = room
    url = f"/classes/{class_id}"
    assert (await client.get(url, headers=a)).json()["my_scores"] is None
    await take_test(client, a, "musical")
    await take_test(client, b, "spatial")
    order = sorted([ana["id"], ben["id"]])  # both joined in the test's one transaction
    services.groups = [[order.index(ben["id"])], [order.index(ana["id"])]]
    out = (await client.get(f"{url}/profile", headers=teacher)).json()
    assert [g["members"] for g in out["groups"]] == [[ben["id"]], [ana["id"]]]
    mine = (await client.get(url, headers=a)).json()
    assert mine["my_scores"] == out["groups"][1]["scores"]
    assert (await client.get(url, headers=teacher)).json()["my_scores"] is None
    services.inference_down = True  # the class is then one group
    alone = (await client.get(f"{url}/profile", headers=teacher)).json()
    assert [len(g["members"]) for g in alone["groups"]] == [2]
    assert alone["groups"][0]["scores"] == alone["scores"]


# --- dashboard -----------------------------------------------------------------------------------


async def test_dashboard_shows_mastery_per_concept_and_who_needs_help(
    client, api, room, services, published
):
    class_id, course, teacher, [(_ana, a), (ben, b)] = room
    _, late = await api.user()
    code = (await client.get(f"/classes/{class_id}", headers=teacher)).json()["join_code"]
    await client.post("/classes/join", json={"code": code}, headers=late)
    for auth, mastery in ((a, 0.9), (b, 0.4)):
        services.mastery = mastery
        paper = (await client.get(f"/exams/{published}", headers=auth)).json()
        sent = await client.post(
            f"/exams/{published}/submission", json=choices(paper), headers=auth
        )
        assert sent.status_code == 201
    url = f"/classes/{class_id}/courses/{course}/mastery"
    out = (await client.get(url, headers=teacher)).json()
    assert [c["concept"] for c in out["concepts"]] == ["atp", "glucose"]
    assert out["concepts"][0]["levels"] == {
        "data": {"mastery": 0.65, "students": 2},
        "information": {"mastery": 0.65, "students": 2},
    }
    rows = [(s["status"], s["mastery"], s["answered"]) for s in out["students"]]
    assert rows == [("behind", 0.4, 8), ("not_started", None, 0), ("on_track", 0.9, 8)]
    assert out["students"][0]["email"] == ben["email"] and out["students"][0]["weakest"]
    assert out["students"][2]["mastered"] == ["data", "information"]
    assert out["students"][2]["weakest"] is None


async def test_dashboard_is_for_this_teacher_and_this_class(client, api, room, services):
    class_id, course, teacher, [(_ana, a), _] = room
    _, other = await api.user("teacher")
    url = f"/classes/{class_id}/courses"
    for who in (a, other):
        assert (await client.get(f"{url}/{course}/mastery", headers=who)).status_code == 404
    # A student's private lesson is not the teacher's business.
    for hidden in (services.add_course(None, "x"), str(uuid.uuid4())):
        assert (await client.get(f"{url}/{hidden}/mastery", headers=teacher)).status_code == 404
    services.content_down = True
    assert (await client.get(f"{url}/{course}/mastery", headers=teacher)).status_code == 503
