"""Class groups: agreement with scikit-learn, and no groups where there are none."""

import time

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from inference_service.groups import bic, centred, fit, group_profiles, silhouette


def students(tops: list[tuple[int, ...]], each: int, seed: int = 0, noise: float = 0.1):
    """Groups of students who prefer the given intelligences; some rate everything higher."""
    rng = np.random.default_rng(seed)
    out = []
    for top in tops:
        base = np.full(9, 0.4)
        base[list(top)] = 0.85
        out.append(base + rng.normal(0, noise, (each, 9)) + rng.normal(0, 0.1, (each, 1)))
    return np.clip(np.concatenate(out), 0, 1)


THREE = [(0, 1, 2), (3, 4, 5), (6, 7, 8)]


@pytest.mark.parametrize("k", [1, 2, 3])
def test_fit_matches_scikit_learn(k):
    x = centred(students(THREE, 10))
    likelihood, labels = fit(x, k, np.random.default_rng(0))
    theirs = GaussianMixture(k, covariance_type="spherical", n_init=8, random_state=0).fit(x)
    assert bic(likelihood, k, *x.shape) == pytest.approx(theirs.bic(x), rel=0.01)
    assert adjusted_rand_score(labels, theirs.predict(x)) == pytest.approx(1)
    if k > 1:
        assert silhouette(x, labels) == pytest.approx(silhouette_score(x, labels))


@pytest.mark.parametrize("tops", [THREE[:1], THREE[:2], THREE])
def test_recovers_the_groups_that_exist(tops):
    truth = np.repeat(np.arange(len(tops)), 10)
    for seed in range(10):
        found = group_profiles(students(tops, 10, seed))
        assert adjusted_rand_score(truth, found.labels) > 0.9


def test_one_cloud_of_students_is_rarely_split():
    """Real answers go together (people who like words like talking): still one group."""
    split = 0
    for seed in range(100):
        rng = np.random.default_rng(seed)
        mix = rng.normal(0, 0.1, (30, 2)) @ rng.normal(0, 1, (2, 9))
        split += group_profiles(np.clip(0.5 + mix + rng.normal(0, 0.12, (30, 9)), 0, 1)).k > 1
    assert split <= 10


def test_generous_raters_are_not_a_group():
    rng = np.random.default_rng(1)
    same_taste = students(THREE[:1], 20, noise=0.04) * 0.5
    same_taste[10:] += 0.4  # the same preferences, every answer higher
    assert group_profiles(np.clip(same_taste + rng.normal(0, 0.03, (20, 9)), 0, 1)).k == 1


@pytest.mark.parametrize("n", [1, 2, 5])
def test_a_few_students_are_one_group(n):
    found = group_profiles(students(THREE, 2)[:n])
    assert found.k == 1 and found.silhouette is None


def test_identical_profiles_do_not_break_it():
    assert group_profiles(np.full((12, 9), 0.5)).k == 1


def test_a_large_class_is_grouped_quickly():
    profiles = students(THREE, 160)
    start = time.perf_counter()
    assert group_profiles(profiles).k == 3
    assert time.perf_counter() - start < 1.5  # core-service waits 2 s


async def test_route_returns_the_largest_group_first(client, core):
    key = "reader"
    small, large = students(THREE[:1], 5), students(THREE[1:2], 9)
    body = {"profiles": np.concatenate([small, large]).tolist()}
    resp = await client.post("/predict/groups", json=body, headers={"X-API-Key": key})
    assert resp.status_code == 200, resp.text
    first, second = resp.json()["groups"]
    assert (first["members"], second["members"]) == (list(range(5, 14)), list(range(5)))
    assert np.argmax(first["scores"]) in (3, 4, 5)


@pytest.mark.parametrize("profiles", [[], [[0.5] * 8], [[1.5] + [0.5] * 8]])
async def test_route_refuses_bad_profiles_and_strangers(client, core, profiles):
    key = "reader"
    bad = await client.post(
        "/predict/groups", json={"profiles": profiles}, headers={"X-API-Key": key}
    )
    assert bad.status_code == 422
    good = {"profiles": [[0.5] * 9]}
    assert (await client.post("/predict/groups", json=good)).status_code == 401
    other = "admin"
    refused = await client.post("/predict/groups", json=good, headers={"X-API-Key": other})
    assert refused.status_code == 403
