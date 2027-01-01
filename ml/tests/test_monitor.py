"""Drift statistics, delayed metrics and the proposal: what fires, and what must stay quiet."""

import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

from prizma_common.kt import FEATURES
from prizma_ml import monitor, simulate
from prizma_ml.monitor import Check, Services, class_psi, embedding_shift, evaluate, gauges, psi

CFG = {"min_rows": 90, "min_labels": 50, "max_psi": 0.2, "max_metric_drop": 0.05}
RNG = np.random.default_rng(0)


def test_psi_is_small_without_drift_and_large_with_it():
    ref = RNG.normal(size=5000)
    assert psi(ref, RNG.normal(size=1000)) < 0.05
    assert psi(ref, RNG.normal(1, size=1000)) > 0.5
    counts = RNG.integers(0, 3, 5000).astype(float)  # few distinct values: no empty-bin blow-up
    assert psi(counts, RNG.integers(0, 3, 1000).astype(float)) < 0.05
    assert psi(np.zeros(100), np.zeros(100)) == 0


def test_class_psi_and_embedding_shift():
    a = np.array([0] * 50 + [1] * 50)
    assert class_psi(a, a, 4) == pytest.approx(0)
    assert class_psi(a, np.array([0] * 95 + [1] * 5), 4) > 0.2
    x = np.tile([1.0, 0.0], (5, 1))
    assert embedding_shift(x, x) == pytest.approx(0)
    assert embedding_shift(x, np.tile([0.0, 1.0], (5, 1))) == pytest.approx(1)


def kt_reference(n=3000):
    x = RNG.normal(size=(n, len(FEATURES)))
    p = 1 / (1 + np.exp(-x[:, 0]))
    return {
        "x": x,
        "p": np.stack([1 - p, p], axis=1),
        "classes": ["incorrect", "correct"],
        "metric": 0.75,
        "version": "3",
    }


def kt_rows(n, shift=0.0, informative=True, version="3"):
    rows = []
    for v in RNG.normal(shift, 1, (n, len(FEATURES))):
        p = float(1 / (1 + np.exp(-v[0])))
        right = RNG.random() < (p if informative else 0.5)
        rows.append(
            {
                "features": dict(zip(FEATURES, v, strict=True)),
                "prediction": {"p": p},
                "label": str(int(right)),
                "model_version": version,
            }
        )
    return rows


def test_same_population_raises_nothing():
    check = evaluate("kt", kt_rows(1000), kt_reference(), {**CFG, "max_metric_drop": 0.1})
    assert check.enough and check.reasons == []
    assert max(check.drift.psi.values()) < 0.2


def test_shifted_and_unpredictable_students_propose_a_retrain():
    rows = kt_rows(600, shift=-1.5, informative=False)
    check = evaluate("kt", rows, kt_reference(), CFG)
    assert any("PSI" in r for r in check.reasons) and any("auc fell" in r for r in check.reasons)
    out = gauges([check])
    assert {"model": "kt", "metric": "drop", "value": pytest.approx(0.25, abs=0.1)} in out[
        "delayed"
    ]
    assert all(np.isfinite(d["score"]) for d in out["drift"])


def test_too_few_rows_are_not_judged():
    check = evaluate("kt", kt_rows(40, shift=-3), kt_reference(), CFG)
    assert not check.enough and check.drift is None and check.reasons == []
    assert gauges([check]) == {"drift": [], "delayed": []}
    assert evaluate("kt", [], kt_reference(), CFG).rows == 0


def test_an_old_version_cannot_condemn_the_new_champion():
    rows = kt_rows(200, informative=False, version="2") + kt_rows(30)
    check = evaluate("kt", rows, kt_reference(), CFG)
    assert "2" in check.delayed and not any("auc fell" in r for r in check.reasons)
    assert gauges([check])["delayed"] == []


def test_unlabelled_rows_are_skipped():
    rows = [r | {"label": None} for r in kt_rows(200)]
    assert evaluate("kt", rows, kt_reference(), CFG).delayed == {}


def test_dikw_new_subject_is_seen_in_the_embeddings():
    classes = ["data", "information", "knowledge", "wisdom"]
    x = RNG.normal([1, 0, 0], 0.2, (200, 3))
    p = RNG.dirichlet(np.ones(4), 200)
    reference = {"x": x, "p": p, "classes": classes, "metric": 0.55, "version": "1"}

    def rows(centre):
        return [
            {
                "features": {"embedding": list(v)},
                "prediction": {"probabilities": dict(zip(classes, q, strict=True))},
                "label": None,
                "model_version": "1",
            }
            for v, q in zip(
                RNG.normal(centre, 0.2, (120, 3)), RNG.dirichlet(np.ones(4), 120), strict=True
            )
        ]

    far = evaluate("dikw", rows([0, 1, 0]), reference, CFG)
    assert far.drift.shift > 0.5 and any("centroid_similarity" in r for r in far.reasons)
    near = evaluate("dikw", rows([1, 0, 0]), reference, CFG)
    assert near.drift.shift < 0.05 and not any("centroid" in r for r in near.reasons)
    assert {d["feature"] for d in gauges([near])["drift"]} == {
        "prediction",
        "centroid_similarity",
        "embedding_shift",
    }


class Tags:
    def __init__(self, tag=None):
        self.set, self.cleared = {}, []
        self.tags = {} if tag is None else {"retrain_proposed": tag}

    def get_model_version(self, name, version):
        return SimpleNamespace(tags=self.tags)

    def set_model_version_tag(self, name, version, key, value):
        self.set[name, version, key] = value

    def delete_model_version_tag(self, name, version, key):
        self.cleared.append((name, version, key))


def test_a_proposal_tags_the_champion_and_never_promotes():
    client = Tags()  # has no alias method: promoting would raise
    report = {
        "simulated": False,
        "checks": [
            {"model": "kt", "version": "3", "reasons": ["PSI"], "enough": True},
            {"model": "dikw", "version": "1", "reasons": [], "enough": True},
        ],
    }
    assert monitor.propose(client, report) == ["kt"]
    assert client.set == {("kt", "3", "retrain_proposed"): "PSI"}
    assert client.cleared == [("dikw", "1", "retrain_proposed")]


@pytest.mark.parametrize("reasons", [[], ["PSI"]])
def test_a_simulation_leaves_a_real_proposal_alone(reasons):
    check = {"model": "kt", "version": "3", "reasons": reasons, "enough": True}
    client = Tags("calibration is off")
    monitor.propose(client, {"simulated": True, "checks": [check]})
    assert client.set == {} and client.cleared == []
    client = Tags("simulation: PSI")  # its own, it may replace or remove
    monitor.propose(client, {"simulated": True, "checks": [check]})
    assert bool(client.set) == bool(reasons) and bool(client.cleared) == (not reasons)


def test_labels_travel_from_core_to_the_log():
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/internal/outcomes":
            assert "T" in request.url.params["since"]  # core expects a date, not a number
            return httpx.Response(200, json=[{"prediction_id": "a", "label": "1"}])
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"updated": 1})

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://t")
    assert monitor.join_labels(Services(http, http), 0.0) == 1
    assert sent == [{"labels": [{"id": "a", "label": "1"}]}]


def test_simulated_traffic():
    x, y = simulate.weak_students(1)
    assert x.shape == (60 * 8 * 3 * 4, len(FEATURES)) and 0.2 < y.mean() < 0.4
    texts = simulate.new_subject(50)
    assert len(texts) == 50 and all(300 <= len(t) <= 1500 for t in texts)


def test_check_dataclass_defaults_are_not_shared():
    assert Check("kt", 0).reasons is not Check("kt", 0).reasons


def test_every_model_is_checked_over_the_same_window(monkeypatch, tmp_path):
    asked, clock = [], iter(range(1000, 9000, 1000))
    monkeypatch.setattr(monitor.time, "time", lambda: float(next(clock)))
    monkeypatch.setattr(monitor, "load_reference", lambda *_: kt_reference(100))
    monkeypatch.setattr(monitor, "REPORT", tmp_path / "report.json")

    class Fake:
        def predictions(self, name, since, simulated):
            asked.append(since)
            return []

        def publish(self, report):
            pass

    monitor.check(None, Fake(), simulated=True, days=0)
    assert asked == [1000.0, 1000.0]


def test_rounding_in_the_log_is_not_drift():
    values = np.log1p(np.arange(12)).astype(np.float32)  # counts, as the features have them
    ref, now = RNG.choice(values, 5000), RNG.choice(values, 1500)
    assert psi(ref, np.round(now.astype(float), 5)) < 0.05
