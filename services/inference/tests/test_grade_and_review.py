"""Open answers and review timing."""

import math
import sqlite3

import pytest

from inference_service.registry import BundleError, TabularModel
from prizma_common import grading, kt

READER = {"X-API-Key": "reader"}
REFERENCE = "Water evaporates because the sun heats the ocean surface"


async def grade(client, *answers, headers=READER, references=(REFERENCE,)):
    items = [{"answer": a, "references": list(references)} for a in answers]
    return await client.post("/predict/grade", json={"items": items}, headers=headers)


async def test_grades_follow_the_reference(client):
    answers = (REFERENCE, "The sun heats the ocean", "My bicycle has two wheels")
    resp = await grade(client, *answers)
    assert resp.status_code == 200, resp.text
    out = resp.json()
    assert [p["grade"] for p in out["predictions"]] == ["right", "partial", "wrong"]
    assert out["model_version"] == "1"
    assert all(abs(sum(p["probabilities"].values()) - 1) < 0.01 for p in out["predictions"])


async def test_too_short_is_wrong_even_if_every_word_is_right(client):
    out = (await grade(client, "Water", references=["Water"])).json()
    assert out["predictions"][0]["grade"] == "wrong"


async def test_the_answer_is_never_stored(client, tmp_path):
    await grade(client, "The sun heats the ocean")
    db = sqlite3.connect(tmp_path / "predictions.db")
    stored = str(db.execute("SELECT * FROM predictions").fetchall())
    db.close()
    assert "words_covered" in stored and "ocean" not in stored


async def test_half_lives_come_from_the_record(client):
    items = [{"right": 3, "wrong": 0}, {"right": 3, "wrong": 8}]
    resp = await client.post("/predict/review", json={"items": items}, headers=READER)
    assert resp.status_code == 200, resp.text
    days = [p["half_life_days"] for p in resp.json()["predictions"]]
    assert days == pytest.approx([10 * 2 - 1, 10 * 2 - 3], abs=0.01)
    logged = await client.get("/admin/predictions?model=review", headers={"X-API-Key": "admin"})
    assert logged.json()[0]["features"]["right"] == math.sqrt(4)


GOOD = {
    "/predict/grade": {"items": [{"answer": "a b", "references": ["c"]}]},
    "/predict/review": {"items": [{"right": 1, "wrong": 0}]},
}


@pytest.mark.parametrize("path", GOOD)
async def test_a_key_and_a_model_are_needed(app, client, path):
    assert (await client.post(path, json=GOOD[path])).status_code == 401
    admin = {"X-API-Key": "admin"}
    assert (await client.post(path, json=GOOD[path], headers=admin)).status_code == 403
    simulated = READER | {"X-Simulation": "true"}
    assert (await client.post(path, json=GOOD[path], headers=simulated)).status_code == 403
    app.state.registry.models.clear()
    # Without a review model core-service keeps fixed intervals: no failure, so no alert either.
    missing = 404 if path == "/predict/review" else 503
    assert (await client.post(path, json=GOOD[path], headers=READER)).status_code == missing


@pytest.mark.parametrize(
    ("path", "item"),
    [
        ("/predict/grade", {"answer": "", "references": ["a"]}),
        ("/predict/grade", {"answer": "a", "references": []}),
        ("/predict/grade", {"answer": "a", "references": ["a"] * 4}),
        ("/predict/grade", {"answer": "a" * 2001, "references": ["a"]}),
        ("/predict/grade", {"answer": "a", "references": ["a"], "student": "x"}),
        ("/predict/review", {"right": -1, "wrong": 0}),
        ("/predict/review", {"right": 1}),
    ],
)
async def test_bad_items_are_422(client, path, item):
    assert (await client.post(path, json={"items": [item]}, headers=READER)).status_code == 422


async def test_batches_are_limited(client):
    assert (await grade(client, *["a b"] * 17)).status_code == 422


def test_a_bundle_cannot_take_another_models_place(tmp_path, kt_bundle):
    """Mastery features in the grader's place would load and answer nonsense."""
    directory = kt_bundle(tmp_path / "x")
    with pytest.raises(BundleError, match="different feature list"):
        TabularModel.load("grade", "1", directory)
    assert len(kt.FEATURES) != len(grading.FEATURES)
