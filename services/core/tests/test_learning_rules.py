from datetime import UTC, datetime, timedelta

import pytest

from core_service.learning import (
    INTELLIGENCES,
    MI_TEST,
    average_profile,
    level_unlocked,
    mi_scores,
    next_review,
    next_step,
)

NOW = datetime(2027, 1, 1, tzinfo=UTC)


def answers(value: int = 3, **by_intelligence: int) -> dict[str, int]:
    return {i["id"]: by_intelligence.get(i["intelligence"], value) for i in MI_TEST["items"]}


def test_the_test_has_four_items_per_intelligence():
    counts = {i: 0 for i in INTELLIGENCES}
    for item in MI_TEST["items"]:
        counts[item["intelligence"]] += 1
    assert set(counts.values()) == {4}
    assert len({i["text"] for i in MI_TEST["items"]}) == 36


def test_core_and_content_agree_on_the_order_of_scores():
    from content_service.pipeline.routing import INTELLIGENCES as in_content

    assert in_content == INTELLIGENCES


def test_scores_span_zero_to_one_and_weigh_the_main_item():
    scores = dict(zip(INTELLIGENCES, mi_scores(answers(1, musical=5)), strict=True))
    assert scores["musical"] == 1
    assert scores["spatial"] == 0
    main = answers(1)
    main["spatial_1"] = 5
    other = answers(1)
    other["spatial_2"] = 5
    at = INTELLIGENCES.index("spatial")
    assert mi_scores(main)[at] == pytest.approx(0.4)
    assert mi_scores(other)[at] == pytest.approx(0.2)


@pytest.mark.parametrize(
    "bad", [{}, {"spatial_1": 3}, answers() | {"x": 1}, answers(6), answers(0)]
)
def test_incomplete_or_invalid_answers(bad):
    with pytest.raises(ValueError):
        mi_scores(bad)


def test_class_average():
    assert average_profile([]) == [0.5] * 9
    assert average_profile([[0.0] * 9, [1.0] * 9]) == [0.5] * 9


@pytest.mark.parametrize(
    ("p", "step"),
    [
        (0.0, "remediate"),
        (0.599, "remediate"),
        (0.6, "review"),
        (0.849, "review"),
        (0.85, "advance"),
        (1.0, "advance"),
    ],
)
def test_next_step_thresholds(p, step):
    assert next_step(p) == step


def test_levels_open_one_after_the_other():
    assert level_unlocked("data", set()) and level_unlocked("information", set())
    assert not level_unlocked("knowledge", {"data"})
    assert not level_unlocked("knowledge", {"information"})
    assert level_unlocked("knowledge", {"data", "information"})
    assert not level_unlocked("wisdom", {"data", "information"})
    assert level_unlocked("wisdom", {"data", "information", "knowledge"})


def test_leitner_boxes():
    box, due = next_review(None, None, True, NOW)
    assert (box, due) == (1, NOW + timedelta(days=1))
    days = []
    for _ in range(4):  # answered right each time it falls due
        now = due
        box, due = next_review(box, due, True, now)
        days.append((due - now).days)
    assert days == [3, 7, 14, 14]
    assert next_review(box, due, False, now) == (1, now + timedelta(days=1))


def test_repeating_before_the_due_date_is_not_spaced_practice():
    due = NOW + timedelta(days=3)
    assert next_review(2, due, True, NOW) == (2, due)
    assert next_review(2, due, False, NOW)[0] == 1


def test_a_half_life_sets_the_date_of_a_passed_card_only():
    box, due = next_review(None, None, True, NOW, half_life=30)
    assert box == 1 and timedelta(days=7) < due - NOW < timedelta(days=7.1)
    assert next_review(box, due, True, NOW, half_life=30) == (box, due)  # not due yet
    assert next_review(box, due, False, NOW, half_life=30) == (1, NOW + timedelta(days=1))
