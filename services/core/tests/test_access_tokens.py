"""Access-token negative cases on core endpoints (spec section 5)."""

import time
import uuid

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa


def _forge(api, user_id: str, *, key=None, kid=None, **overrides) -> str:
    issuer = api.app.state.token_issuer
    now = int(time.time())
    claims = {
        "iss": issuer.issuer,
        "aud": issuer.audience,
        "sub": user_id,
        "role": "student",
        "iat": now,
        "exp": now + 900,
        "jti": uuid.uuid4().hex,
    } | overrides
    return jwt.encode(
        claims,
        key or issuer.keys.private_key,
        algorithm="RS256",
        headers={"kid": kid or issuer.keys.kid},
    )


async def test_expired_token_401(api, student):
    user, _ = student
    now = int(time.time())
    token = _forge(api, user["id"], iat=now - 1000, exp=now - 100)
    resp = await api.client.get("/auth/me", headers=api.bearer(token))
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"


async def test_wrong_audience_401(api, student):
    user, _ = student
    token = _forge(api, user["id"], aud="another-app")
    assert (await api.client.get("/auth/me", headers=api.bearer(token))).status_code == 401


async def test_wrong_issuer_401(api, student):
    user, _ = student
    token = _forge(api, user["id"], iss="someone-else")
    assert (await api.client.get("/auth/me", headers=api.bearer(token))).status_code == 401


async def test_token_signed_by_foreign_key_401(api, student):
    user, _ = student
    foreign = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    token = _forge(api, user["id"], key=foreign)
    assert (await api.client.get("/auth/me", headers=api.bearer(token))).status_code == 401


async def test_tampered_role_claim_401(api, student):
    _, token = student
    header, payload, sig = token.split(".")
    forged_payload = jwt.utils.base64url_encode(
        jwt.utils.base64url_decode(payload).replace(b'"student"', b'"admin"')
    ).decode()
    tampered = f"{header}.{forged_payload}.{sig}"
    assert (await api.client.get("/auth/me", headers=api.bearer(tampered))).status_code == 401
