"""Admin API-key management and X-API-Key authentication."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Annotated

from fastapi import Depends
from sqlalchemy import select, update

from core_service.cli import rotate_api_key
from core_service.deps import require_api_key
from core_service.models import ApiKey
from core_service.security import sha256_hex


async def _create(api, token: str, **body) -> dict:
    payload = {"name": "content-worker", "scopes": ["predict:read"]} | body
    resp = await api.client.post("/admin/api-keys", json=payload, headers=api.bearer(token))
    assert resp.status_code == 201, resp.text
    return resp.json()


# --- role checks: only admins manage keys ---


async def test_student_cannot_create_api_key_403(api, student):
    _, token = student
    resp = await api.client.post(
        "/admin/api-keys", json={"name": "x", "scopes": ["predict:read"]}, headers=api.bearer(token)
    )
    assert resp.status_code == 403


async def test_teacher_cannot_revoke_api_key_403(api):
    teacher = await api.register("teacher")
    token = (await api.login(teacher["email"])).json()["access_token"]
    resp = await api.client.delete(f"/admin/api-keys/{uuid.uuid4()}", headers=api.bearer(token))
    assert resp.status_code == 403


async def test_admin_endpoint_without_token_401(api):
    resp = await api.client.post("/admin/api-keys", json={"name": "x", "scopes": ["predict:read"]})
    assert resp.status_code == 401


async def test_admin_creates_key_shown_once_and_stored_hashed(api, admin, session):
    _, token = admin
    created = await _create(api, token, expires_in_days=30)
    raw = created["key"]
    assert raw.startswith("pk_test_")
    assert len(raw) > len("pk_test_") + 40
    assert raw.startswith(created["prefix"])
    assert created["scopes"] == ["predict:read"]

    row = await session.get(ApiKey, uuid.UUID(created["id"]))
    assert row.key_hash == sha256_hex(raw)
    assert raw not in (row.key_hash, row.prefix, row.name)
    assert timedelta(days=29) < row.expires_at - datetime.now(UTC) <= timedelta(days=30)


async def test_create_key_rejects_unknown_scope_and_bad_expiry(api, admin):
    _, token = admin
    for body in (
        {"name": "x", "scopes": ["root"]},
        {"name": "x", "scopes": []},
        {"name": "x", "scopes": ["predict:read"], "expires_in_days": 0},
        {"name": "x", "scopes": ["predict:read"], "expires_in_days": 366},
    ):
        resp = await api.client.post("/admin/api-keys", json=body, headers=api.bearer(token))
        assert resp.status_code == 422, body


async def test_valid_key_authenticates(api, admin):
    _, token = admin
    created = await _create(api, token, scopes=["predict:read", "models:admin"])
    resp = await api.client.get("/api-keys/self", headers={"X-API-Key": created["key"]})
    assert resp.status_code == 200
    assert resp.json()["id"] == created["id"]
    assert resp.json()["scopes"] == ["models:admin", "predict:read"]
    assert "key" not in resp.json()


async def test_missing_api_key_401(api):
    assert (await api.client.get("/api-keys/self")).status_code == 401


async def test_unknown_api_key_401(api):
    resp = await api.client.get("/api-keys/self", headers={"X-API-Key": "pk_test_nope"})
    assert resp.status_code == 401


async def test_revoked_api_key_401(api, admin):
    _, token = admin
    created = await _create(api, token)
    resp = await api.client.delete(f"/admin/api-keys/{created['id']}", headers=api.bearer(token))
    assert resp.status_code == 204
    resp = await api.client.get("/api-keys/self", headers={"X-API-Key": created["key"]})
    assert resp.status_code == 401


async def test_expired_api_key_401(api, admin, session):
    _, token = admin
    created = await _create(api, token)
    await session.execute(
        update(ApiKey)
        .where(ApiKey.id == uuid.UUID(created["id"]))
        .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
    )
    await session.commit()
    resp = await api.client.get("/api-keys/self", headers={"X-API-Key": created["key"]})
    assert resp.status_code == 401


async def test_user_jwt_is_not_an_api_key(api, student):
    _, token = student
    resp = await api.client.get("/api-keys/self", headers=api.bearer(token))
    assert resp.status_code == 401


async def test_revoke_unknown_key_404_and_revoke_is_idempotent(api, admin, session):
    _, token = admin
    resp = await api.client.delete(f"/admin/api-keys/{uuid.uuid4()}", headers=api.bearer(token))
    assert resp.status_code == 404
    created = await _create(api, token)
    for _ in range(2):
        resp = await api.client.delete(
            f"/admin/api-keys/{created['id']}", headers=api.bearer(token)
        )
        assert resp.status_code == 204
    row = await session.scalar(select(ApiKey).where(ApiKey.id == uuid.UUID(created["id"])))
    assert row.revoked_at is not None


async def test_scope_enforced(api, admin):
    @api.app.get("/_test/models-admin")
    async def models_admin(key: Annotated[ApiKey, Depends(require_api_key("models:admin"))]):
        return {"ok": True}

    _, token = admin
    reader = await _create(api, token, scopes=["predict:read"])
    owner = await _create(api, token, scopes=["models:admin"])
    path = "/_test/models-admin"
    assert (await api.client.get(path, headers={"X-API-Key": reader["key"]})).status_code == 403
    assert (await api.client.get(path, headers={"X-API-Key": owner["key"]})).status_code == 200


# --- /api-keys/active: what inference-service polls ---


async def _active(api, key: str):
    return await api.client.get("/api-keys/active", headers={"X-API-Key": key})


async def test_active_keys_lists_only_usable_hashes(api, admin, session):
    _, token = admin
    reader = await _create(api, token, name="inference", scopes=["keys:read"])
    good = await _create(api, token, name="good")
    revoked = await _create(api, token, name="revoked")
    expired = await _create(api, token, name="expired")
    await api.client.delete(f"/admin/api-keys/{revoked['id']}", headers=api.bearer(token))
    await session.execute(
        update(ApiKey)
        .where(ApiKey.id == uuid.UUID(expired["id"]))
        .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
    )
    await session.commit()

    resp = await _active(api, reader["key"])
    assert resp.status_code == 200
    assert {k["name"] for k in resp.json()} == {"inference", "good"}
    hashes = {k["name"]: k["key_hash"] for k in resp.json()}
    assert hashes["good"] == sha256_hex(good["key"])
    assert good["key"] not in resp.text  # hashes only, never the key


async def test_active_keys_needs_the_keys_read_scope(api, admin, student):
    _, token = admin
    other = await _create(api, token, scopes=["predict:read", "models:admin"])
    assert (await _active(api, other["key"])).status_code == 403
    assert (await api.client.get("/api-keys/active")).status_code == 401
    # Not even an admin's user token opens it.
    resp = await api.client.get("/api-keys/active", headers=api.bearer(token))
    assert resp.status_code == 401


async def test_cli_rotation_revokes_the_previous_key(api, session):
    old = await rotate_api_key(session, "content-worker", ["predict:read"], 30, "test")
    new = await rotate_api_key(session, "content-worker", ["predict:read"], 30, "test")
    assert old != new
    self_url = "/api-keys/self"
    assert (await api.client.get(self_url, headers={"X-API-Key": old})).status_code == 401
    assert (await api.client.get(self_url, headers={"X-API-Key": new})).status_code == 200
