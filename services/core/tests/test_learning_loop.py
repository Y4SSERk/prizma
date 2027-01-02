"""Quiz -> grade -> mastery -> next step -> unlock -> reviews, against fake neighbours."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, update

from core_service.cli import seed_api_keys
from core_service.models import Attempt, Mastery, PredictionOutcome


def answer(quiz: dict, wrong: set[int] = frozenset(), only: str | None = None) -> list[dict]:
    return [
        {"question_id": q["id"], "choice": 0 if i in wrong else 1}
        for i, q in enumerate(quiz["questions"])
        if only is None or q["concept_id"] == only
    ]


async def submit(client, headers, quiz, *, mode="quiz", **kw):
    body = {"quiz_id": quiz["id"], "mode": mode, "answers": answer(quiz, **kw)}
    return await client.post("/attempts", json=body, headers=headers)


@pytest.fixture
async def learner(api):
    return await api.user()


async def test_grading_reveals_explanations_only_for_right_answers(client, learner, services):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    resp = await submit(client, auth, quiz, wrong={0})
    assert resp.status_code == 201, resp.text
    out = resp.json()
    assert (out["score"], out["total"]) == (5, 6)
    first, second = out["answers"][:2]
    assert (first["correct"], first["explanation"], first["page"]) == (False, None, 3)
    assert (second["correct"], second["explanation"]) == (True, "because atp")
    assert "choice" not in str(out)
    assert out["model_version"] == "4"


async def test_mastery_updates_after_each_quiz(client, learner, services):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    first = (await submit(client, auth, quiz, wrong={0, 1, 2})).json()
    assert [c["next_step"] for c in first["concepts"]] == ["remediate", "review"]
    second = (await submit(client, auth, quiz)).json()
    assert second["level"]["mastery"] > first["level"]["mastery"]
    # The second call saw six answers per concept: the history is replayed.
    assert services.features[0][0] == pytest.approx(1.9459, abs=1e-3)  # log1p(6)
    progress = (await client.get(f"/progress/{quiz['course_id']}", headers=auth)).json()
    assert (progress["answered"], progress["correct"]) == (12, 9)
    assert progress["levels"][1]["concepts"][0]["concept"] == "atp"  # weakest first
    assert (await client.get("/progress", headers=auth)).json() == [progress]


async def test_mastering_data_and_information_unlocks_knowledge_for_good(client, learner, services):
    user, auth = learner
    info = services.add_quiz(user["id"])
    data = services.add_quiz(user["id"], level="data", course_id=info["course_id"])
    services.mastery = 0.9
    assert (await submit(client, auth, data)).json()["unlocked_level"] is None
    deeper = services.add_quiz(user["id"], level="knowledge", course_id=info["course_id"])
    assert (await submit(client, auth, deeper)).status_code == 403
    services.mastery = 0.849
    assert (await submit(client, auth, info)).json()["unlocked_level"] is None
    services.mastery = 0.85
    out = (await submit(client, auth, info)).json()
    assert out["unlocked_level"] == "knowledge"
    assert out["level"]["next_step"] == "advance"
    services.mastery = 0.3  # a bad day does not lock the level again
    assert (await submit(client, auth, info)).json()["unlocked_level"] is None
    assert (await submit(client, auth, deeper)).status_code == 201
    levels = (await client.get(f"/progress/{info['course_id']}", headers=auth)).json()["levels"]
    assert [x["unlocked"] for x in levels] == [True, True, True, False]


async def test_knowledge_opens_whichever_quiz_is_passed_last(client, learner, services):
    user, auth = learner
    info = services.add_quiz(user["id"])
    data = services.add_quiz(user["id"], level="data", course_id=info["course_id"])
    deeper = services.add_quiz(user["id"], level="knowledge", course_id=info["course_id"])
    services.mastery = 0.9
    assert (await submit(client, auth, info)).json()["unlocked_level"] is None
    assert (await submit(client, auth, deeper)).status_code == 403
    assert (await submit(client, auth, data)).json()["unlocked_level"] == "knowledge"
    assert (await submit(client, auth, deeper)).status_code == 201


async def test_mastering_data_does_not_announce_an_open_level(client, learner, services):
    user, auth = learner
    services.mastery = 0.9
    out = (await submit(client, auth, services.add_quiz(user["id"], level="data"))).json()
    assert out["level"]["next_step"] == "advance"
    assert out["unlocked_level"] is None


async def test_learning_goes_on_without_inference_service(client, learner, services, session):
    user, auth = learner
    services.inference_down = True
    out = (await submit(client, auth, services.add_quiz(user["id"]))).json()
    assert out["model_version"] == "fallback"
    assert out["level"]["mastery"] == pytest.approx(0.8)
    assert await session.scalar(select(func.count()).select_from(PredictionOutcome)) == 0


async def test_content_service_down_is_503_and_stores_nothing(client, learner, services, session):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    services.content_down = True
    assert (await submit(client, auth, quiz)).status_code == 503
    assert await session.scalar(select(func.count()).select_from(Attempt)) == 0


@pytest.mark.parametrize("case", ["missing", "twice", "foreign", "choice"])
async def test_invalid_submissions(client, learner, services, case):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    answers = answer(quiz)
    if case == "missing":
        answers.pop()
    elif case == "twice":
        answers[1] = answers[0]
    elif case == "foreign":
        answers.append({"question_id": str(uuid.uuid4()), "choice": 1})
    else:
        answers[0]["choice"] = 4
    resp = await client.post(
        "/attempts", json={"quiz_id": quiz["id"], "answers": answers}, headers=auth
    )
    assert resp.status_code == 422


async def test_someone_elses_quiz_is_not_found(client, api, learner, services):
    _, stranger = await api.user()
    quiz = services.add_quiz(learner[0]["id"])
    assert (await submit(client, stranger, quiz)).status_code == 404
    assert (await submit(client, {}, quiz)).status_code == 401
    ghost = {"id": str(uuid.uuid4()), "questions": quiz["questions"]}
    assert (await submit(client, learner[1], ghost)).status_code == 404


async def test_progress_and_reviews_are_private(client, api, learner, services):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    await submit(client, auth, quiz)
    _, stranger = await api.user()
    other = (await client.get(f"/progress/{quiz['course_id']}", headers=stranger)).json()
    assert other["answered"] == 0
    assert all(x["mastery"] is None for x in other["levels"])
    assert (await client.get("/reviews?due_only=false", headers=stranger)).json() == []


async def test_reviews_fall_due_and_cover_one_concept(client, learner, services, session):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    await submit(client, auth, quiz)
    assert (await client.get("/reviews", headers=auth)).json() == []
    planned = (await client.get("/reviews?due_only=false", headers=auth)).json()
    assert {r["box"] for r in planned} == {1}
    concept = planned[0]["concept_id"]
    await session.execute(
        update(Mastery)
        .where(Mastery.concept_id == uuid.UUID(concept))
        .values(due_at=datetime.now(UTC) - timedelta(hours=1))
    )
    await session.commit()
    due = (await client.get("/reviews", headers=auth)).json()
    assert [r["concept_id"] for r in due] == [concept]
    # Half of a concept is refused, the whole concept is enough.
    half = {"quiz_id": quiz["id"], "mode": "review", "answers": answer(quiz, only=concept)[:1]}
    assert (await client.post("/attempts", json=half, headers=auth)).status_code == 422
    out = await submit(client, auth, quiz, mode="review", only=concept)
    assert (out.status_code, out.json()["total"]) == (201, 3)
    assert (await client.get("/reviews", headers=auth)).json() == []
    planned = (await client.get("/reviews?due_only=false", headers=auth)).json()
    assert {r["concept_id"]: r["box"] for r in planned}[concept] == 2


async def test_the_next_answer_becomes_the_label_of_the_last_prediction(
    client, learner, services, session
):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    await submit(client, auth, quiz)
    await submit(client, auth, quiz, wrong={0})  # first answer on "atp" wrong, on "glucose" right
    key = "pk_test_" + "m" * 32
    await seed_api_keys(session, [{"name": "mlops", "scopes": ["outcomes:read"], "key": key}])
    since = {"since": (datetime.now(UTC) - timedelta(hours=1)).isoformat()}
    resp = await client.get("/internal/outcomes", params=since, headers={"X-API-Key": key})
    labels = {o["prediction_id"]: o["label"] for o in resp.json()}
    assert labels == {f"{1:032x}": "0", f"{2:032x}": "1"}
    assert (await client.get("/internal/outcomes", params=since, headers=auth)).status_code == 401


async def test_priors_come_from_other_learners(client, api, services):
    teacher, teacher_auth = await api.user("teacher")
    room = (await client.post("/classes", json={"name": "Bio"}, headers=teacher_auth)).json()
    quiz = services.add_quiz(teacher["id"], class_id=room["id"])
    students = [await api.user() for _ in range(2)]
    for _, auth in students:
        await client.post("/classes/join", json={"code": room["join_code"]}, headers=auth)
    await submit(client, students[0][1], quiz, wrong=set(range(6)))
    assert services.features[0][-1] == pytest.approx(0.65)  # nobody else yet
    await submit(client, students[1][1], quiz)
    assert services.features[0][-1] < 0.6  # the first student got them all wrong


async def test_teacher_previews_every_level_of_a_class_course(client, api, services):
    teacher, auth = await api.user("teacher")
    room = (await client.post("/classes", json={"name": "Bio"}, headers=auth)).json()
    quiz = services.add_quiz(teacher["id"], class_id=room["id"], level="wisdom")
    assert (await submit(client, auth, quiz)).status_code == 201
    _, student = await api.user()
    await client.post("/classes/join", json={"code": room["join_code"]}, headers=student)
    assert (await submit(client, student, quiz)).status_code == 403


async def test_attempts_keep_the_order_of_the_questions(client, learner, services, session):
    """Knowledge tracing replays them by ``seq``."""
    user, auth = learner
    concepts = {str(uuid.uuid4()): f"c{n}" for n in range(4)}
    quiz = services.add_quiz(user["id"], concepts=concepts, per_concept=5)
    assert (await submit(client, auth, quiz)).status_code == 201
    stored = select(Attempt.question_id).where(Attempt.user_id == uuid.UUID(user["id"]))
    asked = [uuid.UUID(q["id"]) for q in quiz["questions"]]
    assert list(await session.scalars(stored.order_by(Attempt.seq))) == asked


async def test_reviews_follow_the_half_life_and_fall_back_to_fixed_steps(client, learner, services):
    user, auth = learner

    async def days_to_review(**kw) -> set[int]:
        quiz = services.add_quiz(user["id"])
        assert (await submit(client, auth, quiz, **kw)).status_code == 201
        rows = (await client.get("/reviews?due_only=false", headers=auth)).json()
        return {
            round((datetime.fromisoformat(r["due_at"]) - datetime.now(UTC)) / timedelta(days=1))
            for r in rows
            if r["quiz_id"] == quiz["id"]
        }

    assert await days_to_review() == {1}  # no review model: box 1
    services.half_life = 50.0
    assert await days_to_review() == {12}
    assert services.records == [{"right": 3, "wrong": 0}] * 2  # these answers are counted
    assert await days_to_review(wrong={0, 3}) == {1}  # a miss comes back tomorrow


async def open_answer(client, headers, quiz, n=0, text="Cells store energy in it"):
    body = {"quiz_id": quiz["id"], "question_id": quiz["questions"][n]["id"], "answer": text}
    return await client.post("/open-answers", json=body, headers=headers)


async def test_an_answer_in_your_own_words(client, learner, services, session):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    await submit(client, auth, quiz, wrong={0})
    before = (await client.get("/progress", headers=auth)).json()
    resp = await open_answer(client, auth, quiz, n=1)
    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "grade": "partial",
        "reference": "because atp",
        "missing": [],
        "page": 3,
    }
    sent = {"answer": "Cells store energy in it", "references": ["atp because atp"]}
    assert services.open_answers == [sent]
    assert (await client.get("/progress", headers=auth)).json() == before  # practice only


async def test_open_answers_never_leak_the_key(client, learner, services, api):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    assert (await open_answer(client, auth, quiz)).status_code == 403  # not answered yet
    await submit(client, auth, quiz, wrong={0})
    resp = await open_answer(client, auth, quiz)  # answered wrong
    assert resp.status_code == 403 and "because" not in resp.text
    _, stranger = await api.user()
    assert (await open_answer(client, stranger, quiz, n=1)).status_code == 404
    assert (await open_answer(client, {}, quiz, n=1)).status_code == 401
    other = services.add_quiz(user["id"])
    mixed = {**quiz, "questions": other["questions"]}
    assert (await open_answer(client, auth, mixed)).status_code == 404
    assert services.open_answers == []


@pytest.mark.parametrize("text", ["", "   ", "x" * 1501, "a\x00b"])
async def test_bad_open_answers_are_422(client, learner, services, text):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    await submit(client, auth, quiz)
    assert (await open_answer(client, auth, quiz, text=text)).status_code == 422


async def test_open_answers_without_the_model(client, learner, services):
    user, auth = learner
    quiz = services.add_quiz(user["id"])
    await submit(client, auth, quiz)
    services.inference_down = True
    resp = await open_answer(client, auth, quiz)
    assert resp.status_code == 503 and "because" not in resp.text
