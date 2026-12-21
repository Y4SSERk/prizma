"""Happy paths and negative cases for register / login / refresh / logout / me."""

from datetime import UTC, datetime, timedelta

import jwt
from sqlalchemy import select, update

from core_service.models import RefreshToken, User
from core_service.security import sha256_hex

# --- register ---------------------------------------------------------------------------------


async def test_register_creates_user_with_argon2id_hash(api, session):
    body = await api.register("teacher", email="Alice@Example.com")
    assert body["email"] == "alice@example.com"
    assert body["role"] == "teacher"
    assert "password" not in body and "password_hash" not in body
    user = await session.scalar(select(User).where(User.email == "alice@example.com"))
    assert user.password_hash.startswith("$argon2id$")


async def test_register_duplicate_email_409(api):
    await api.register(email="dup@example.com")
    resp = await api.client.post(
        "/auth/register",
        json={"email": "DUP@example.com", "password": api.password, "role": "student"},
    )
    assert resp.status_code == 409


async def test_register_as_admin_rejected(api):
    resp = await api.client.post(
        "/auth/register", json={"email": "x@example.com", "password": api.password, "role": "admin"}
    )
    assert resp.status_code == 422


async def test_register_short_password_and_bad_email_rejected(api):
    short = {"email": "y@example.com", "password": "short", "role": "student"}
    bad_email = {"email": "not-an-email", "password": api.password, "role": "student"}
    assert (await api.client.post("/auth/register", json=short)).status_code == 422
    assert (await api.client.post("/auth/register", json=bad_email)).status_code == 422


# --- login ------------------------------------------------------------------------------------


async def test_login_returns_rs256_token_with_required_claims(api, settings):
    user = await api.register("student")
    resp = await api.login(user["email"])
    assert resp.status_code == 200
    body = resp.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 900

    token = body["access_token"]
    header = jwt.get_unverified_header(token)
    assert header["alg"] == "RS256"
    assert header["kid"] == api.app.state.token_issuer.keys.kid
    claims = jwt.decode(token, options={"verify_signature": False})
    assert set(claims) == {"iss", "aud", "sub", "role", "iat", "exp", "jti"}
    assert claims["sub"] == user["id"]
    assert claims["role"] == "student"
    assert claims["iss"] == settings.jwt_issuer
    assert claims["aud"] == settings.jwt_audience
    assert claims["exp"] - claims["iat"] == 15 * 60


async def test_login_sets_strict_httponly_secure_refresh_cookie(api):
    user = await api.register()
    resp = await api.login(user["email"])
    cookie = resp.headers["set-cookie"]
    lowered = cookie.lower()
    assert cookie.startswith(f"{api.cookie}=")
    assert "httponly" in lowered
    assert "secure" in lowered
    assert "samesite=strict" in lowered
    assert "path=/auth" in lowered
    assert f"max-age={7 * 24 * 3600}" in lowered


async def test_refresh_token_stored_hashed(api, session):
    user = await api.register()
    raw = (await api.login(user["email"])).cookies[api.cookie]
    row = await session.scalar(
        select(RefreshToken).where(RefreshToken.token_hash == sha256_hex(raw))
    )
    assert row is not None
    assert raw not in (row.token_hash, str(row.id))
    assert row.expires_at - datetime.now(UTC) > timedelta(days=6, hours=23)


async def test_login_wrong_password_and_unknown_email_same_401(api):
    user = await api.register()
    wrong = await api.login(user["email"], "wrong-password-123")
    unknown = await api.login("nobody@example.com")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()
    assert "set-cookie" not in wrong.headers


async def test_login_inactive_user_401(api, session):
    user = await api.register()
    await session.execute(update(User).where(User.email == user["email"]).values(is_active=False))
    await session.commit()
    assert (await api.login(user["email"])).status_code == 401


# --- me ---------------------------------------------------------------------------------------


async def test_me_returns_current_user(api, student):
    user, token = student
    resp = await api.client.get("/auth/me", headers=api.bearer(token))
    assert resp.status_code == 200
    assert resp.json()["id"] == user["id"]


async def test_me_without_token_401(api):
    assert (await api.client.get("/auth/me")).status_code == 401


async def test_me_for_deleted_user_401(api, student, session):
    user, token = student
    await session.delete(await session.get(User, __import__("uuid").UUID(user["id"])))
    await session.commit()
    assert (await api.client.get("/auth/me", headers=api.bearer(token))).status_code == 401


# --- refresh ----------------------------------------------------------------------------------


async def test_refresh_rotates_token(api):
    user = await api.register()
    first = (await api.login(user["email"])).cookies[api.cookie]

    resp = await api.refresh_with(first)
    assert resp.status_code == 200
    assert resp.json()["access_token"]
    second = resp.cookies[api.cookie]
    assert second != first

    resp = await api.refresh_with(second)
    assert resp.status_code == 200


async def test_reused_refresh_token_revokes_whole_family(api, session):
    user = await api.register()
    first = (await api.login(user["email"])).cookies[api.cookie]
    second = (await api.refresh_with(first)).cookies[api.cookie]

    # An attacker (or the victim) replays the already-rotated token.
    replay = await api.refresh_with(first)
    assert replay.status_code == 401
    assert "max-age=0" in replay.headers["set-cookie"].lower()

    # The legitimate newest token is now dead too: the whole family is revoked.
    assert (await api.refresh_with(second)).status_code == 401
    family = (
        await session.scalars(
            select(RefreshToken).where(
                RefreshToken.token_hash.in_([sha256_hex(first), sha256_hex(second)])
            )
        )
    ).all()
    assert len(family) == 2
    assert len({t.family_id for t in family}) == 1
    assert all(t.revoked_at is not None for t in family)


async def test_reuse_does_not_touch_other_sessions(api):
    user = await api.register()
    phone = (await api.login(user["email"])).cookies[api.cookie]
    laptop = (await api.login(user["email"])).cookies[api.cookie]
    await api.refresh_with(phone)
    assert (await api.refresh_with(phone)).status_code == 401  # reuse kills the phone family
    assert (await api.refresh_with(laptop)).status_code == 200  # another family is unaffected


async def test_refresh_missing_or_unknown_cookie_401(api):
    assert (await api.refresh_with(None)).status_code == 401
    assert (await api.refresh_with("garbage-token")).status_code == 401


async def test_refresh_expired_token_401(api, session):
    user = await api.register()
    raw = (await api.login(user["email"])).cookies[api.cookie]
    await session.execute(
        update(RefreshToken)
        .where(RefreshToken.token_hash == sha256_hex(raw))
        .values(expires_at=datetime.now(UTC) - timedelta(seconds=1))
    )
    await session.commit()
    assert (await api.refresh_with(raw)).status_code == 401


async def test_refresh_for_deactivated_user_401(api, session):
    user = await api.register()
    raw = (await api.login(user["email"])).cookies[api.cookie]
    await session.execute(update(User).where(User.email == user["email"]).values(is_active=False))
    await session.commit()
    assert (await api.refresh_with(raw)).status_code == 401


# --- logout -----------------------------------------------------------------------------------


async def test_logout_revokes_family_and_clears_cookie(api):
    user = await api.register()
    first = (await api.login(user["email"])).cookies[api.cookie]
    second = (await api.refresh_with(first)).cookies[api.cookie]

    resp = await api.logout_with(second)
    assert resp.status_code == 204
    assert "max-age=0" in resp.headers["set-cookie"].lower()
    assert (await api.refresh_with(second)).status_code == 401


async def test_logout_without_cookie_is_204(api):
    assert (await api.logout_with(None)).status_code == 204


async def test_password_hash_uses_owasp_argon2id_profile(api, session):
    await api.register(email="params@example.com")
    user = await session.scalar(select(User).where(User.email == "params@example.com"))
    assert "$argon2id$v=19$m=19456,t=2,p=1$" in user.password_hash
