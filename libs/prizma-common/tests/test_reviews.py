import pytest

from prizma_common.reviews import MAX_DAYS, MIN_DAYS, TARGET_RECALL, features, interval_days, recall


def test_half_is_left_after_one_half_life():
    assert recall(5, 5) == 0.5
    assert recall(5, 0) == 1


@pytest.mark.parametrize("half_life", [10, 40, 200])
def test_a_review_falls_due_at_the_target(half_life):
    assert recall(half_life, interval_days(half_life)) == pytest.approx(TARGET_RECALL)


@pytest.mark.parametrize(("half_life", "days"), [(0.01, MIN_DAYS), (274, MAX_DAYS)])
def test_never_within_the_day_nor_after_two_months(half_life, days):
    assert interval_days(half_life) == days


def test_each_answer_adds_less_than_the_one_before():
    gains = [features(n + 1, 0)[0] - features(n, 0)[0] for n in range(5)]
    assert gains == sorted(gains, reverse=True) and features(0, 0) == [1, 1]
