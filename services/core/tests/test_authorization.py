"""Ownership (BOLA) checks: a user reads only their own resources."""

import asyncio
import uuid

import pytest

from core_service.security import hash_password_async, verify_password_async


async def test_user_reads_own_profile(api, student):
    user, token = student
    resp = await api.client.get(f"/users/{user['id']}", headers=api.bearer(token))
    assert resp.status_code == 200
    assert resp.json()["email"] == user["email"]


async def test_user_cannot_read_another_users_profile_403(api, student):
    _, token = student
    other = await api.register("student")
    resp = await api.client.get(f"/users/{other['id']}", headers=api.bearer(token))
    assert resp.status_code == 403


async def test_non_admin_gets_403_not_404_for_unknown_ids(api, student):
    _, token = student
    resp = await api.client.get(f"/users/{uuid.uuid4()}", headers=api.bearer(token))
    assert resp.status_code == 403  # no way to probe which ids exist


async def test_admin_can_read_any_user(api, admin):
    _, token = admin
    other = await api.register("teacher")
    resp = await api.client.get(f"/users/{other['id']}", headers=api.bearer(token))
    assert resp.status_code == 200
    missing = await api.client.get(f"/users/{uuid.uuid4()}", headers=api.bearer(token))
    assert missing.status_code == 404


async def test_a_former_admin_loses_the_rights_at_once(api, admin, session):
    """The token still says admin for up to 15 minutes; the account does not."""
    user, token = admin
    someone, _ = await api.user()
    body = {"name": "x", "scopes": ["predict:read"]}
    user.role = "teacher"
    await session.commit()
    headers = api.bearer(token)
    assert (await api.client.post("/admin/api-keys", json=body, headers=headers)).status_code == 403
    assert (await api.client.get(f"/users/{someone['id']}", headers=headers)).status_code == 403
    user.is_active = False
    await session.commit()
    assert (await api.client.post("/admin/api-keys", json=body, headers=headers)).status_code == 401


@pytest.mark.parametrize(
    ("path", "raw"),
    [
        ("/auth/login", '{"email":"a@example.com","password":"\\ud800"}'),
        ("/auth/login", '{"email":"a@example.com","password":"x","\\ud800":1}'),
        ("/auth/register", '{"email":"a@example.com","password":"secret\\u0000","role":"student"}'),
        ("/mi-test", '{"answers":{"a":NaN}}'),
        ("/mi-test", '{"answers":{"a":' + "9" * 400 + "}}"),
        ("/classes", '{"name":"a\\u0000b"}'),
    ],
)
async def test_unusable_input_is_a_422_that_does_not_repeat_it(api, path, raw):
    _, headers = await api.user("teacher")
    json_type = {"content-type": "application/json"}
    r = await api.client.post(path, content=raw, headers=headers | json_type)
    assert r.status_code == 422
    assert "input" not in r.text and "secret" not in r.text


async def test_hashing_does_not_stop_other_requests():
    """Twenty sign-ups at once: the event loop goes on answering."""
    signing_up = asyncio.gather(*(hash_password_async(f"password-{n}") for n in range(20)))
    turns = 0
    while not signing_up.done():
        await asyncio.sleep(0)
        turns += 1
    assert turns > 100
    first = (await signing_up)[0]
    assert await verify_password_async(first, "password-0")
    assert not await verify_password_async(first, "password-1")
    assert not await verify_password_async(None, "password-0")
