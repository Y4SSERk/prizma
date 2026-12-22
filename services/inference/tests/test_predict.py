import json
import sqlite3

import pytest

READER = {"X-API-Key": "reader"}


def rows(app) -> list[sqlite3.Row]:
    conn = app.state.prediction_log._conn
    conn.row_factory = sqlite3.Row
    return conn.execute("SELECT * FROM predictions ORDER BY rowid").fetchall()


async def test_embed_shape_and_not_logged(app, client):
    resp = await client.post("/embed", json={"texts": ["ab", "abc"]}, headers=READER)
    assert [len(v) for v in resp.json()["vectors"]] == [384, 384]
    assert rows(app) == []


async def test_dikw_from_embeddings_logs_every_prediction(app, client, axis):
    body = {"embeddings": [axis(0), axis(3)]}
    resp = await client.post("/predict/dikw", json=body, headers=READER)
    out = resp.json()
    assert [p["level"] for p in out["predictions"]] == ["data", "wisdom"]
    assert out["model_version"] == "3"
    assert abs(sum(out["predictions"][0]["probabilities"].values()) - 1) < 1e-3
    logged = rows(app)
    assert [r["id"] for r in logged] == [p["id"] for p in out["predictions"]]
    assert {(r["model_name"], r["model_version"]) for r in logged} == {("dikw", "3")}
    assert all(r["label"] is None for r in logged)
    assert len(json.loads(logged[0]["features_json"])["embedding"]) == 384


async def test_dikw_from_text_equals_from_its_embedding(client):
    resp = await client.post("/predict/dikw", json={"texts": ["four"]}, headers=READER)
    assert resp.json()["predictions"][0]["level"] == "data"  # len 4 -> axis 0


async def test_nli_logs_lengths_but_never_the_text(app, client):
    pairs = [
        {"premise": "secret course text", "hypothesis": "course"},
        {"premise": "secret course text", "hypothesis": "elephants"},
    ]
    resp = await client.post("/predict/nli", json={"pairs": pairs}, headers=READER)
    assert [p["label"] for p in resp.json()["predictions"]] == ["entailment", "contradiction"]
    logged = rows(app)
    assert logged[0]["model_version"] == "fake-nli"
    assert "secret" not in json.dumps([dict(r) for r in logged])


async def test_log_uses_wal(app):
    mode = app.state.prediction_log._conn.execute("PRAGMA journal_mode").fetchone()[0]
    assert mode == "wal"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/embed", {"texts": []}),
        ("/embed", {"texts": [""]}),
        ("/embed", {"texts": ["x"] * 65}),
        ("/embed", {"texts": ["x" * 8001]}),
        ("/predict/dikw", {}),
        ("/predict/dikw", {"texts": ["a"], "embeddings": [[0.0] * 384]}),
        ("/predict/dikw", {"embeddings": [[0.0] * 383]}),
        ("/predict/nli", {"pairs": []}),
        ("/predict/nli", {"pairs": [{"premise": "a"}]}),
    ],
)
async def test_bad_input_is_422(app, client, path, body):
    assert (await client.post(path, json=body, headers=READER)).status_code == 422
    assert rows(app) == []


async def test_nan_embedding_is_422(client, axis):
    body = json.dumps({"embeddings": [axis(0)]}).replace("1.0", "NaN", 1)
    headers = READER | {"Content-Type": "application/json"}
    resp = await client.post("/predict/dikw", content=body, headers=headers)
    assert resp.status_code == 422


async def test_503_without_a_promoted_model(app, client):
    app.state.registry.models.clear()
    resp = await client.post("/predict/dikw", json={"texts": ["a"]}, headers=READER)
    assert resp.status_code == 503
    assert (await client.post("/embed", json={"texts": ["a"]}, headers=READER)).status_code == 200
