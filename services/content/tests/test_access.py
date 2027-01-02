"""Classes, mastery gates and erasure: who can read what."""

import json
import uuid

import httpx
import pytest
from sqlalchemy import func, select

from content_service.core_client import CoreClient, CoreUnavailable
from content_service.models import AdaptedOutput, Course, Job, LLMCacheEntry
from content_service.pipeline.routing import INTELLIGENCES


def _sub() -> str:
    return str(uuid.uuid4())


async def _class_course(api, core, pdf):
    teacher, student = _sub(), _sub()
    class_id = core.add_class(teacher, student)
    r = await api.upload(api.token("teacher", teacher), pdf, class_id=class_id)
    assert r.status_code == 202, r.text
    return teacher, student, class_id, r.json()["course_id"]


async def test_class_members_read_a_shared_course(api, core, sample_pdf):
    _, student, class_id, cid = await _class_course(api, core, sample_pdf)
    h = api.bearer(api.token(sub=student))
    course = await api.client.get(f"/courses/{cid}", headers=h)
    assert course.status_code == 200 and course.json()["class_id"] == class_id
    for path in (f"/courses/{cid}/concepts", f"/lessons/{cid}", f"/lessons/{cid}/levels/data"):
        assert (await api.client.get(path, headers=h)).status_code in (200, 202)
    listed = await api.client.get("/courses", params={"class_id": class_id}, headers=h)
    assert [c["id"] for c in listed.json()] == [cid]
    assert (await api.client.get("/courses", headers=h)).json() == []  # not their own


async def test_students_cannot_delete_a_shared_course(api, core, sample_pdf):
    _, student, _, cid = await _class_course(api, core, sample_pdf)
    r = await api.client.delete(f"/courses/{cid}", headers=api.bearer(api.token(sub=student)))
    assert r.status_code == 404


async def test_outsiders_see_nothing_of_a_class(api, core, sample_pdf):
    _, _, class_id, cid = await _class_course(api, core, sample_pdf)
    h = api.bearer(api.token("teacher"))
    for path in (
        f"/courses/{cid}",
        f"/courses/{cid}/chunks",
        f"/courses/{cid}/quizzes/data",
        f"/lessons/{cid}",
        f"/lessons/{cid}/levels/data",
        f"/courses?class_id={class_id}",
    ):
        assert (await api.client.get(path, headers=h)).status_code == 404, path


async def test_a_private_course_stays_private_inside_a_class(api, core, sample_pdf):
    teacher, student = _sub(), _sub()
    core.add_class(teacher, student)
    cid = (await api.upload(api.token("teacher", teacher), sample_pdf)).json()["course_id"]
    h = api.bearer(api.token(sub=student))
    assert (await api.client.get(f"/courses/{cid}", headers=h)).status_code == 404


@pytest.mark.parametrize("who", ["student", "outsider"])
async def test_only_the_teacher_shares_with_a_class(api, core, sample_pdf, who):
    student = _sub()
    class_id = core.add_class(_sub(), student)
    sub = student if who == "student" else _sub()
    r = await api.upload(api.token("teacher", sub), sample_pdf, class_id=class_id)
    assert r.status_code == 404


async def test_profile_comes_from_the_mi_test_or_the_class(api, core, sample_pdf):
    teacher = _sub()
    token = api.token("teacher", teacher)
    core.profiles[teacher] = [0.1, 0.1, 0.1, 0.9, 0.8, 0.7, 0.1, 0.1, 0.1]
    class_id = core.add_class(teacher)
    core.class_profiles[class_id] = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.7, 0.9, 0.8]
    own = (await api.upload(token, sample_pdf)).json()["course_id"]
    shared = (await api.upload(token, sample_pdf, class_id=class_id)).json()["course_id"]
    explicit = [0.9, 0.8, 0.7] + [0.0] * 6
    forced = (await api.upload(token, sample_pdf, mi_scores=json.dumps(explicit))).json()
    top = {}
    for cid in (own, shared, forced["course_id"]):
        course = (await api.client.get(f"/courses/{cid}", headers=api.bearer(token))).json()
        top[cid] = course["top_intelligences"]
    order = list(INTELLIGENCES)
    assert top[own] == order[3:6]
    assert top[shared] == [order[7], order[8], order[6]]
    assert top[forced["course_id"]] == order[:3]


async def test_deeper_levels_can_be_read_but_their_quizzes_wait(api, core, sample_pdf):
    token = api.token()
    cid = (await api.upload(token, sample_pdf)).json()["course_id"]
    h = api.bearer(token)
    for level in ("knowledge", "wisdom"):
        read = await api.client.get(f"/lessons/{cid}/levels/{level}", headers=h)
        quiz = await api.client.get(f"/courses/{cid}/quizzes/{level}", headers=h)
        assert (read.status_code, quiz.status_code) == (202, 403)
    core.unlocked.add("knowledge")
    for level, status in (("knowledge", 202), ("wisdom", 403)):
        quiz = await api.client.get(f"/courses/{cid}/quizzes/{level}", headers=h)
        assert quiz.status_code == status


async def test_the_class_teacher_previews_closed_quizzes(api, core, sample_pdf):
    teacher, student, _, cid = await _class_course(api, core, sample_pdf)
    path = f"/courses/{cid}/quizzes/wisdom"
    as_teacher = api.bearer(api.token("teacher", teacher))
    assert (await api.client.get(path, headers=as_teacher)).status_code == 202
    as_student = api.bearer(api.token(sub=student))
    assert (await api.client.get(path, headers=as_student)).status_code == 403


async def test_core_outage_closes_quizzes_but_not_own_lessons(api, core, sample_pdf):
    token = api.token()
    cid = (await api.upload(token, sample_pdf)).json()["course_id"]
    core.down = True
    h = api.bearer(token)
    for level in ("data", "wisdom"):
        assert (
            await api.client.get(f"/lessons/{cid}/levels/{level}", headers=h)
        ).status_code == 202
    locked = await api.client.get(f"/courses/{cid}/quizzes/wisdom", headers=h)
    assert locked.status_code == 503 and "retry-after" in locked.headers


async def test_a_removed_student_loses_the_lesson_at_once(api, core, sample_pdf):
    _, student, class_id, cid = await _class_course(api, core, sample_pdf)
    h = api.bearer(api.token(sub=student))
    paths = [f"/courses/{cid}", f"/lessons/{cid}/levels/data"]
    for path in paths:
        assert (await api.client.get(path, headers=h)).status_code in (200, 202)
    core.members[class_id].clear()
    for path in paths:
        assert (await api.client.get(path, headers=h)).status_code == 404


async def test_class_role_when_core_is_down(core, api):
    class_id = uuid.UUID(core.add_class(_sub()))
    http = httpx.AsyncClient(transport=httpx.MockTransport(core.handler))
    core.down = True
    with pytest.raises(CoreUnavailable):
        await CoreClient(http, "http://core.test").class_access(class_id, f"Bearer {api.token()}")


# --- erasure -------------------------------------------------------------------------------------


async def _count(session, model, *where) -> int:
    return await session.scalar(select(func.count()).select_from(model).where(*where))


@pytest.fixture
async def two_owners(api, sample_pdf, sessionmaker, session):
    """Two people with the same PDF: their formats are shared by text."""
    people = []
    for _ in range(2):
        sub = _sub()
        cid = (await api.upload(api.token("teacher", sub), sample_pdf)).json()["course_id"]
        people.append((sub, cid))
    from content_service.models import Section

    async with sessionmaker() as s:
        for _, cid in people:
            s.add(
                Section(
                    course_id=uuid.UUID(cid),
                    ord=0,
                    heading=None,
                    chunk_ords=[0],
                    page_start=1,
                    page_end=1,
                    token_estimate=10,
                    text_hash="a" * 64,
                )
            )
        s.add(
            AdaptedOutput(
                text_hash="a" * 64,
                intelligence="spatial",
                dikw_level="data",
                prompt_version="v",
                cache_key="c" * 64,
                content={"blocks": []},
                model="m",
            )
        )
        s.add(
            LLMCacheEntry(
                key="k" * 64,
                endpoint="primary",
                model="m",
                response={},
                owner_id=uuid.UUID(people[0][0]),
            )
        )
        await s.commit()
    return people


async def test_deleting_a_course_keeps_what_others_still_use(api, two_owners, session):
    (a, cid_a), (b, cid_b) = two_owners
    for sub, cid, left in ((a, cid_a, 1), (b, cid_b, 0)):
        h = api.bearer(api.token("teacher", sub))
        assert (await api.client.delete(f"/courses/{cid}", headers=h)).status_code == 204
        assert (await api.client.get(f"/courses/{cid}", headers=h)).status_code == 404
        assert await _count(session, AdaptedOutput, AdaptedOutput.text_hash == "a" * 64) == left


async def test_erase_owner_needs_the_right_service_key(api, core, two_owners, session):
    (a, _), (b, _) = two_owners
    path = f"/internal/owners/{a}"
    core.keys = {"good": ["owners:delete"], "reader": ["quiz:read"]}
    core.down = True  # the keys cannot be checked: closed, even to a good one
    assert (await api.client.delete(path, headers={"X-API-Key": "good"})).status_code == 503
    core.down = False
    assert (await api.client.delete(path)).status_code == 401
    assert (await api.client.delete(path, headers={"X-API-Key": "bad"})).status_code == 401
    assert (await api.client.delete(path, headers={"X-API-Key": "reader"})).status_code == 403
    jwt_only = api.bearer(api.token("admin", a))
    assert (await api.client.delete(path, headers=jwt_only)).status_code == 401
    assert (await api.client.delete(path, headers={"X-API-Key": "good"})).status_code == 204
    owner = uuid.UUID(a)
    assert await _count(session, Course, Course.owner_id == owner) == 0
    assert await _count(session, Job, Job.owner_id == owner) == 0
    assert await _count(session, LLMCacheEntry, LLMCacheEntry.owner_id == owner) == 0
    assert await _count(session, Course, Course.owner_id == uuid.UUID(b)) == 1
