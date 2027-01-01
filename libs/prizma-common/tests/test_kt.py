import math

import pytest

from prizma_common.kt import FEATURES, MONOTONE, Learner, skill_prior


def named(learner: Learner, skill: str = "a") -> dict[str, float]:
    return dict(zip(FEATURES, learner.features(skill), strict=True))


def test_a_new_learner_has_neutral_features():
    f = named(Learner())
    assert f["skill_attempts"] == f["skill_gap"] == f["skill_streak"] == 0
    assert f["skill_rate"] == f["recent20"] == 0.5
    assert len(MONOTONE) == len(FEATURES)


def test_history_is_tracked_per_skill():
    learner = Learner()
    for skill, ok in [("a", True), ("a", True), ("b", False), ("b", False), ("b", False)]:
        learner.observe(skill, ok)
    a, b = named(learner, "a"), named(learner, "b")
    assert a["skill_streak"] == 2
    assert b["skill_streak"] == -3
    assert a["skill_gap"] == pytest.approx(math.log1p(3))
    assert b["skill_gap"] == 0
    assert a["skill_rate"] > 0.5 > b["skill_rate"]
    assert a["total_rate"] == b["total_rate"]


def test_streak_flips_and_is_bounded():
    learner = Learner()
    for _ in range(15):
        learner.observe("a", True)
    assert named(learner)["skill_streak"] == 10
    learner.observe("a", False)
    assert named(learner)["skill_streak"] == -1
    learner.observe("a", True)
    assert named(learner)["skill_streak"] == 1


def test_recent_window_forgets():
    learner = Learner()
    for ok in [False] * 20 + [True] * 5:
        learner.observe("a", ok)
    f = named(learner)
    assert f["skill_recent5"] == pytest.approx(6 / 7)
    assert f["skill_rate"] < 0.3


def test_prior_needs_evidence():
    assert skill_prior(0, 0) == pytest.approx(0.65)
    assert 0.5 < skill_prior(0, 2) < 0.65
    assert skill_prior(900, 1000) > 0.88
