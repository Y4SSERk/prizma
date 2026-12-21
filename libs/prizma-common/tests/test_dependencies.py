import httpx
import pytest
from fastapi import Depends, FastAPI

from prizma_common.auth import (
    CurrentPrincipal,
    JWTVerifier,
    Principal,
    StaticKeyProvider,
    require_role,
)
from prizma_common.metrics import instrument_app

ISSUER = "prizma-core"
AUDIENCE = "prizma"


@pytest.fixture
def app(private_key, kid) -> FastAPI:
    app = FastAPI()
    app.state.jwt_verifier = JWTVerifier(
        StaticKeyProvider({kid: private_key.public_key()}), ISSUER, AUDIENCE
    )
    instrument_app(app, "test")

    @app.get("/whoami")
    async def whoami(principal: CurrentPrincipal) -> dict:
        return {"sub": principal.sub}

    @app.get("/teachers-only")
    async def teachers_only(
        principal: Principal = Depends(require_role("teacher", "admin")),  # noqa: B008
    ) -> dict:
        return {"role": principal.role}

    @app.get("/items/{item_id}")
    async def item(item_id: str) -> dict:
        return {"id": item_id}

    return app


@pytest.fixture
async def client(app):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def test_missing_token_401(client):
    resp = await client.get("/whoami")
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"


async def test_non_bearer_scheme_401(client, make_token):
    resp = await client.get("/whoami", headers={"Authorization": f"Basic {make_token()}"})
    assert resp.status_code == 401


async def test_expired_token_401(client, make_token):
    resp = await client.get("/whoami", headers=bearer(make_token(exp_delta=-5)))
    assert resp.status_code == 401


async def test_wrong_audience_401(client, make_token):
    resp = await client.get("/whoami", headers=bearer(make_token(aud="other")))
    assert resp.status_code == 401


async def test_valid_token_200(client, make_token):
    resp = await client.get("/whoami", headers=bearer(make_token(sub="abc")))
    assert resp.status_code == 200
    assert resp.json() == {"sub": "abc"}


async def test_wrong_role_403(client, make_token):
    resp = await client.get("/teachers-only", headers=bearer(make_token(role="student")))
    assert resp.status_code == 403


async def test_allowed_roles_200(client, make_token):
    for role in ("teacher", "admin"):
        resp = await client.get("/teachers-only", headers=bearer(make_token(role=role)))
        assert resp.status_code == 200


def test_require_role_needs_roles():
    with pytest.raises(ValueError):
        require_role()


async def test_metrics_use_route_template_and_request_id(client):
    resp = await client.get("/items/42", headers={"X-Request-ID": "rid-1"})
    assert resp.headers["x-request-id"] == "rid-1"
    await client.get("/does-not-exist")
    body = (await client.get("/metrics")).text
    assert 'route="/items/{item_id}"' in body
    assert 'route="unmatched"' in body
    assert "/items/42" not in body
