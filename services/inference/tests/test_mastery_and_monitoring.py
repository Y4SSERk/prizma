import sqlite3
import time

import pytest
from prometheus_client import REGISTRY

from inference_service.monitoring import MonitoringState
from inference_service.prediction_log import PredictionLog, PredictionRow
from prizma_common.kt import FEATURES, Learner

READER, ADMIN = {"X-API-Key": "reader"}, {"X-API-Key": "admin"}
OPERATOR = {"X-API-Key": "operator", "X-Simulation": "true"}


def learner(*answers: bool) -> list[float]:
    state = Learner()
    for ok in answers:
        state.observe("c", ok)
    return state.features("c")


async def predict(client, *items, headers=READER):
    resp = await client.post("/predict/mastery", json={"items": list(items)}, headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()


async def logged(client, **params):
    resp = await client.get("/admin/predictions", params={"model": "kt"} | params, headers=ADMIN)
    assert resp.status_code == 200, resp.text
    return resp.json()


async def test_mastery_is_predicted_and_logged_with_its_version(client):
    out = await predict(client, learner(True, True, True), learner(False, False, False))
    strong, weak = out["predictions"]
    assert strong["p"] > 0.5 > weak["p"]
    rows = {r["id"]: r for r in await logged(client)}
    assert rows[strong["id"]]["model_version"] == out["model_version"] == "7"
    assert set(rows[strong["id"]]["features"]) == set(FEATURES)
    assert rows[strong["id"]]["label"] is None


@pytest.mark.parametrize("items", [[], [[0.5] * 9], [[0.5] * 11], [["a"] * 10]])
async def test_bad_features_are_422(client, items):
    resp = await client.post("/predict/mastery", json={"items": items}, headers=READER)
    assert resp.status_code == 422


async def test_mastery_needs_a_key_and_a_model(app, client):
    body = {"items": [learner()]}
    assert (await client.post("/predict/mastery", json=body)).status_code == 401
    assert (await client.post("/predict/mastery", json=body, headers=ADMIN)).status_code == 403
    app.state.registry.models.pop("kt")
    assert (await client.post("/predict/mastery", json=body, headers=READER)).status_code == 503


async def test_late_labels_join_by_id(client):
    out = await predict(client, learner(True))
    pid = out["predictions"][0]["id"]
    body = {"labels": [{"id": pid, "label": "1"}, {"id": "0" * 32, "label": "1"}]}
    resp = await client.post("/admin/labels", json=body, headers=ADMIN)
    assert resp.json() == {"updated": 1}
    assert (await logged(client))[0]["label"] == "1"


async def test_simulated_rows_are_separate_and_need_the_admin_scope(client):
    await predict(client, learner(True))
    await predict(client, learner(False), learner(False), headers=OPERATOR)
    assert len(await logged(client)) == 1
    assert len(await logged(client, simulated=True)) == 2
    resp = await client.post(
        "/predict/mastery", json={"items": [learner()]}, headers=READER | {"X-Simulation": "true"}
    )
    assert resp.status_code == 403


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/admin/predictions?model=kt"),
        ("POST", "/admin/labels"),
        ("POST", "/admin/monitoring"),
    ],
)
async def test_admin_routes_refuse_other_keys(client, method, path):
    assert (await client.request(method, path, json={})).status_code == 401
    assert (await client.request(method, path, json={}, headers=READER)).status_code == 403


async def test_monitoring_results_become_gauges_and_survive_a_restart(client, tmp_path):
    body = {
        "drift": [{"model": "kt", "feature": "recent5", "score": 0.4}],
        "delayed": [{"model": "kt", "metric": "auc", "value": 0.7}],
    }
    resp = await client.post("/admin/monitoring", json=body, headers=ADMIN)
    assert resp.status_code == 204

    def drift():
        return REGISTRY.get_sample_value(
            "prizma_drift_score", {"model": "kt", "feature": "recent5"}
        )

    assert drift() == 0.4
    await client.post("/admin/monitoring", json={}, headers=ADMIN)
    assert drift() is None  # replaced, not merged
    await client.post("/admin/monitoring", json=body, headers=ADMIN)
    MonitoringState(tmp_path / "monitoring.json")
    assert drift() == 0.4


def test_old_logs_are_migrated_and_pruned(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE predictions (id TEXT PRIMARY KEY, ts REAL NOT NULL, model_name TEXT NOT NULL,"
        " model_version TEXT NOT NULL, input_hash TEXT NOT NULL, features_json TEXT NOT NULL,"
        " prediction TEXT NOT NULL, latency_ms REAL NOT NULL, label TEXT)"
    )
    conn.execute(
        "INSERT INTO predictions VALUES ('a', ?, 'kt', '1', 'h', '{}', '{}', 1, NULL)",
        (time.time() - 90 * 86400,),
    )
    conn.commit()
    conn.close()
    log = PredictionLog(path)
    log.write("kt", "1", [PredictionRow("h", {}, {"p": 0.5})], 1.0)
    assert len(log.read("kt", 0)) == 2
    assert log.prune(60) == 1
    assert len(log.read("kt", 0)) == 1
    log.close()
