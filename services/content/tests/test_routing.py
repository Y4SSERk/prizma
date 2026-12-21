import math

import pytest

from content_service.pipeline.routing import (
    DEFAULT_PROFILE,
    INTELLIGENCES,
    InvalidProfile,
    top_intelligences,
)


def test_top_three_by_score():
    scores = [0.1, 0.9, 0.2, 0.3, 0.8, 0.0, 0.7, 0.4, 0.5]
    assert top_intelligences(scores) == ["logical_mathematical", "musical", "intrapersonal"]


def test_ties_break_in_canonical_order():
    scores = [0.5, 0.9, 0.5, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5]
    assert top_intelligences(scores) == ["logical_mathematical", "bodily_kinesthetic", "linguistic"]


def test_default_profile():
    assert top_intelligences(DEFAULT_PROFILE) == list(INTELLIGENCES[:3])


@pytest.mark.parametrize("scores", [[0.5] * 8, [0.5] * 10, [1.5] + [0.5] * 8, [math.nan] * 9])
def test_invalid_profiles(scores):
    with pytest.raises(InvalidProfile):
        top_intelligences(scores)
