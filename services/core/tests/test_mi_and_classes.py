import uuid

import pytest
from sqlalchemy import func, select

from core_service.learning import MI_TEST
from core_service.models import Attempt, Mastery, Membership, MIProfile, RefreshToken, User


def answers(value: int = 3, **by_intelligence: int) -> dict[str, int]:
    return {i["id"]: by_intelligence.get(i["intelligence"], value) for i in MI_TEST["items"]}


async def take_test(client, auth, **kw):
    return await client.post("/mi-test", json={"answers": answers(**kw)}, headers=auth)


async def test_mi_test_gives_a_profile_and_can_be_retaken(client, api):
    _, auth = await api.user()
    items = (await client.get("/mi-test", headers=auth)).json()["items"]
    assert len(items) == 36
    assert set(items[0]) == {"id", "text"}  # the scale is not disclosed
    assert (await client.get("/mi-test/profile", headers=auth)).status_code == 404
    out = (await take_test(client, auth, value=2, musical=5, spatial=4)).json()
    assert out["top"] == ["musical", "spatial", "linguistic"]
    await take_test(client, auth, value=2, existential=5)
    again = (await client.get("/mi-test/profile", headers=auth)).json()
    assert again["top"][0] == "existential"
    assert len(again["scores"]) == 9


async def test_mi_test_rejects_bad_answers_and_anonymous_callers(client, api):
    _, auth = await api.user()
    assert (await client.post("/mi-test", json={"answers": {}}, headers=auth)).status_code == 422
    assert (await take_test(client, auth, value=9)).status_code == 422
    assert (await client.get("/mi-test")).status_code == 401


@pytest.fixture
async def room(client, api):
    teacher, auth = await api.user("teacher")
    resp = await client.post("/classes", json={"name": "  Biology 2B "}, headers=auth)
    assert resp.status_code == 201, resp.text
    return teacher, auth, resp.json()


async def test_join_by_code_and_what_each_side_sees(client, api, room):
    _, teacher_auth, created = room
    assert created["name"] == "Biology 2B"
    code = created["join_code"]
    student, auth = await api.user()
    for typed in (code.lower(), f"{code[:4]}-{code[4:]}"):  # twice: no duplicate
        resp = await client.post("/classes/join", json={"code": typed}, headers=auth)
        assert resp.status_code == 200, resp.text
    assert resp.json()["join_code"] is None
    mine = (await client.get(f"/classes/{created['id']}", headers=auth)).json()
    assert (mine["member_count"], mine["members"], mine["join_code"]) == (1, None, None)
    theirs = (await client.get(f"/classes/{created['id']}", headers=teacher_auth)).json()
    assert [m["email"] for m in theirs["members"]] == [student["email"]]
    for headers in (auth, teacher_auth):
        assert [c["id"] for c in (await client.get("/classes", headers=headers)).json()] == [
            created["id"]
        ]


async def test_roles_and_strangers(client, api, room):
    _, teacher_auth, created = room
    _, student = await api.user()
    _, other_teacher = await api.user("teacher")
    url = f"/classes/{created['id']}"
    assert (await client.post("/classes", json={"name": "x"}, headers=student)).status_code == 403
    join = {"code": created["join_code"]}
    assert (await client.post("/classes/join", json=join, headers=teacher_auth)).status_code == 403
    assert (await client.post("/classes/join", json=join)).status_code == 401
    wrong = {"code": "ZZZZZZZZ"}
    assert (await client.post("/classes/join", json=wrong, headers=student)).status_code == 404
    for path in ("", "/profile", "/qr.svg"):
        for auth in (student, other_teacher):
            assert (await client.get(url + path, headers=auth)).status_code == 404
    await client.post("/classes/join", json=join, headers=student)
    for path in ("/profile", "/qr.svg"):  # members may not see the class average or the code
        assert (await client.get(url + path, headers=student)).status_code == 404
    assert (await client.get(f"/classes/{uuid.uuid4()}", headers=student)).status_code == 404


async def test_class_average_and_qr(client, api, room):
    _, teacher_auth, created = room
    url = f"/classes/{created['id']}"
    empty = (await client.get(f"{url}/profile", headers=teacher_auth)).json()
    assert (empty["profiles"], empty["scores"]) == (0, [0.5] * 9)
    for value in (1, 5, None):
        _, auth = await api.user()
        await client.post("/classes/join", json={"code": created["join_code"]}, headers=auth)
        if value:
            await take_test(client, auth, value=value)
    out = (await client.get(f"{url}/profile", headers=teacher_auth)).json()
    assert (out["members"], out["profiles"], out["scores"]) == (3, 2, [0.5] * 9)
    qr = await client.get(f"{url}/qr.svg", headers=teacher_auth)
    assert qr.headers["content-type"].startswith("image/svg+xml")
    assert qr.text.startswith("<svg")


async def test_leaving_and_removing(client, api, room):
    _, teacher_auth, created = room
    url = f"/classes/{created['id']}"
    (a, a_auth), (b, b_auth) = [await api.user() for _ in range(2)]
    for auth in (a_auth, b_auth):
        await client.post("/classes/join", json={"code": created["join_code"]}, headers=auth)
    assert (await client.delete(f"{url}/members/{b['id']}", headers=a_auth)).status_code == 404
    assert (await client.delete(f"{url}/members/{a['id']}", headers=a_auth)).status_code == 204
    assert (await client.get(url, headers=a_auth)).status_code == 404
    resp = await client.delete(f"{url}/members/{b['id']}", headers=teacher_auth)
    assert resp.status_code == 204
    assert (await client.get(url, headers=b_auth)).status_code == 404


async def test_deleting_an_account_removes_every_row(client, api, services, session, room):
    _, _, created = room
    user, auth = await api.user()
    await take_test(client, auth)
    await client.post("/classes/join", json={"code": created["join_code"]}, headers=auth)
    quiz = services.add_quiz(user["id"])
    await client.post(
        "/attempts",
        json={
            "quiz_id": quiz["id"],
            "answers": [{"question_id": q["id"], "choice": 1} for q in quiz["questions"]],
        },
        headers=auth,
    )

    async def erase(password: str):
        return await client.request(
            "DELETE", "/users/me", json={"password": password}, headers=auth
        )

    assert (await erase("wrong-password")).status_code == 403
    services.content_down = True
    assert (await erase(api.password)).status_code == 503
    assert await session.get(User, uuid.UUID(user["id"])) is not None
    services.content_down = False
    assert (await erase(api.password)).status_code == 204
    assert services.erased == [user["id"]]
    session.expire_all()
    for model in (MIProfile, Membership, Attempt, Mastery, RefreshToken):
        rows = select(func.count()).where(model.user_id == uuid.UUID(user["id"]))
        assert await session.scalar(rows) == 0, model
    assert (await client.get("/auth/me", headers=auth)).status_code == 401
    assert (await api.login(user["email"])).status_code == 401
