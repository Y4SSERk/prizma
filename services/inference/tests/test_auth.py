"""X-API-Key checks: every way in must be closed (spec section 5)."""

import pytest

from inference_service.auth import KeyStore

EMBED = {"texts": ["hello"]}
ROUTES = [
    ("/embed", EMBED),
    ("/predict/dikw", EMBED),
    ("/predict/nli", {"pairs": [{"premise": "a", "hypothesis": "a"}]}),
]


@pytest.mark.parametrize(("path", "body"), ROUTES)
async def test_key_required_on_every_route(client, path, body):
    assert (await client.post(path, json=body)).status_code == 401
    bad = await client.post(path, json=body, headers={"X-API-Key": "pk_dev_nope"})
    assert bad.status_code == 401
    # Authentication comes first: an invalid body from a stranger is still a 401.
    assert (await client.post(path, json={})).status_code == 401
    good = await client.post(path, json=body, headers={"X-API-Key": "reader"})
    assert good.status_code == 200, good.text


async def test_user_jwt_is_not_accepted(client):
    resp = await client.post("/embed", json=EMBED, headers={"Authorization": "Bearer reader"})
    assert resp.status_code == 401


async def test_scopes_are_separate(client):
    assert (
        await client.post("/embed", json=EMBED, headers={"X-API-Key": "admin"})
    ).status_code == 403
    assert (await client.post("/admin/reload", headers={"X-API-Key": "reader"})).status_code == 403
    assert (await client.post("/admin/reload")).status_code == 401
    assert (await client.post("/admin/reload", headers={"X-API-Key": "admin"})).status_code == 200


async def test_revoked_key_stops_working_after_a_refresh(app, client, core):
    headers = {"X-API-Key": "reader"}
    del core.keys["reader"]
    assert (await client.post("/embed", json=EMBED, headers=headers)).status_code == 200
    await app.state.keys.refresh()
    assert (await client.post("/embed", json=EMBED, headers=headers)).status_code == 401


async def test_key_expiring_between_refreshes_is_rejected(app, client, core):
    core.add("old", "predict:read", expires_in=-1)
    await app.state.keys.refresh()
    resp = await client.post("/embed", json=EMBED, headers={"X-API-Key": "old"})
    assert resp.status_code == 401


async def test_core_outage_keeps_keys_then_fails_closed(core):
    now = [0.0]
    core.add("reader", "predict:read")
    store = KeyStore(
        core.client(), "http://core", core.own_key, max_stale_seconds=900, clock=lambda: now[0]
    )
    assert not store.usable
    assert await store.refresh()
    core.down = True
    now[0] = 800
    assert not await store.refresh()
    assert store.usable and store.find("reader") is not None
    now[0] = 901
    assert not store.usable


async def test_503_until_keys_are_loaded(app, client, core):
    app.state.keys = KeyStore(core.client(), "http://core", "wrong-own-key")
    assert not await app.state.keys.refresh()
    resp = await client.post("/embed", json=EMBED, headers={"X-API-Key": "reader"})
    assert resp.status_code == 503
