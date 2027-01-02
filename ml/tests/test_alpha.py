import numpy as np
import pandas as pd
import pytest

from prizma_ml.alpha import by_intelligence, cronbach_alpha


def test_known_value():
    # Worked by hand: every item has variance 1, the totals 4, 5, 9 have variance 7.
    items = np.array([[1, 2, 1], [2, 1, 2], [3, 3, 3]], dtype=float)
    assert cronbach_alpha(items) == pytest.approx(1.5 * (1 - 3 / 7))


def test_agreeing_items_score_one_and_random_items_near_zero():
    rng = np.random.default_rng(0)
    same = np.repeat(rng.integers(1, 6, (200, 1)), 4, axis=1).astype(float)
    assert cronbach_alpha(same) == pytest.approx(1)
    assert abs(cronbach_alpha(rng.integers(1, 6, (2000, 4)).astype(float))) < 0.15
    assert np.isnan(cronbach_alpha(np.full((10, 4), 3.0)))


def test_grouped_by_intelligence():
    rng = np.random.default_rng(1)
    trait = rng.integers(1, 6, 50)
    answers = pd.DataFrame({f"logical_mathematical_{i}": trait for i in range(1, 5)})
    for i in range(1, 5):
        answers[f"musical_{i}"] = rng.integers(1, 6, 50)
    report = by_intelligence(answers).set_index("intelligence")
    assert report.loc["logical_mathematical", "items"] == 4
    assert report.loc["logical_mathematical", "ok"] and not report.loc["musical", "ok"]


def test_bad_answers_are_refused():
    with pytest.raises(Exception, match="in_range"):
        by_intelligence(pd.DataFrame({"musical_1": [1, 9]}))
    with pytest.raises(ValueError, match="two respondents"):
        by_intelligence(pd.DataFrame({"musical_1": [1]}))
