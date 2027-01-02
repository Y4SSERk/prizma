"""health, metrics, JWKS, migrations and the admin CLI."""

import jwt
from jwt.algorithms import RSAAlgorithm
from sqlalchemy import inspect

from core_service import cli
from core_service.migrate import alembic_config


async def test_health_reports_db_up(api):
    resp = await api.client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "db": "up"}


async def test_metrics_exposed(api):
    await api.client.get("/health")
    resp = await api.client.get("/metrics")
    assert resp.status_code == 200
    assert 'route="/health"' in resp.text


async def test_jwks_verifies_issued_tokens(api, student):
    _, token = student
    resp = await api.client.get("/.well-known/jwks.json")
    assert resp.status_code == 200
    assert "max-age=600" in resp.headers["cache-control"]
    (jwk,) = resp.json()["keys"]
    assert jwk["kty"] == "RSA" and jwk["alg"] == "RS256" and jwk["use"] == "sig"
    assert "d" not in jwk  # never leak the private exponent
    assert jwt.get_unverified_header(token)["kid"] == jwk["kid"]
    claims = jwt.decode(token, RSAAlgorithm.from_jwk(jwk), algorithms=["RS256"], audience="prizma")
    assert claims["role"] == "student"


async def test_migration_created_core_schema(session):
    def tables(sync_conn):
        return set(inspect(sync_conn).get_table_names(schema="core"))

    conn = await session.connection()
    assert {"users", "refresh_tokens", "api_keys", "alembic_version"} <= await conn.run_sync(tables)


def test_alembic_has_single_head():
    from alembic.script import ScriptDirectory

    script = ScriptDirectory.from_config(alembic_config("postgresql+asyncpg://unused"))
    assert script.get_heads() == ["0001"]


def test_cli_rejects_short_password(monkeypatch, capsys):
    monkeypatch.setenv("ADMIN_PASSWORD", "short")
    assert cli.main(["create-admin", "--email", "a@example.com"]) == 2
