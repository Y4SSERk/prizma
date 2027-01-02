"""Ownership (BOLA) checks: a user reads only their own resources."""

import uuid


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
