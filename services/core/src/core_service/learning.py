"""Learning rules as plain functions: MI scoring, next step, level unlocking, review dates."""

import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from importlib.resources import files
from typing import Literal

from prizma_common.reviews import interval_days

INTELLIGENCES: tuple[str, ...] = (
    "linguistic",
    "logical_mathematical",
    "spatial",
    "bodily_kinesthetic",
    "musical",
    "interpersonal",
    "intrapersonal",
    "naturalistic",
    "existential",
)
LEVELS: tuple[str, ...] = ("data", "information", "knowledge", "wisdom")

REMEDIATE_BELOW = 0.6
ADVANCE_FROM = 0.85
LEITNER_DAYS = (1, 3, 7, 14)  # box 1 to 4

NextStep = Literal["remediate", "review", "advance"]

MI_TEST = json.loads(files("core_service").joinpath("mi_items.json").read_text(encoding="utf-8"))


def mi_scores(answers: Mapping[str, int]) -> list[float]:
    """36 Likert answers (1 to 5) -> 9 scores in [0, 1], in the order of INTELLIGENCES.

    Each intelligence has 4 items; its most characteristic item counts double.
    """
    items = MI_TEST["items"]
    if set(answers) != {i["id"] for i in items}:
        raise ValueError(f"all {len(items)} statements must be answered, and nothing else")
    total = dict.fromkeys(INTELLIGENCES, 0.0)
    weight = dict.fromkeys(INTELLIGENCES, 0.0)
    for item in items:
        answer = answers[item["id"]]
        if not 1 <= answer <= 5:
            raise ValueError("answers go from 1 to 5")
        total[item["intelligence"]] += item["weight"] * (answer - 1) / 4
        weight[item["intelligence"]] += item["weight"]
    return [round(total[i] / weight[i], 4) for i in INTELLIGENCES]


def average_profile(profiles: Sequence[Sequence[float]]) -> list[float]:
    """Classroom-lite: one lesson for the class average (flat while nobody took the test)."""
    if not profiles:
        return [0.5] * len(INTELLIGENCES)
    return [round(sum(column) / len(profiles), 4) for column in zip(*profiles, strict=True)]


def student_status(mastery: float | None) -> Literal["not_started", "behind", "on_track"]:
    """How a student is doing on a lesson, for the teacher."""
    if mastery is None:
        return "not_started"
    return "behind" if mastery < REMEDIATE_BELOW else "on_track"


def next_step(mastery: float) -> NextStep:
    if mastery < REMEDIATE_BELOW:
        return "remediate"
    return "advance" if mastery >= ADVANCE_FROM else "review"


def level_unlocked(level: str, mastered: set[str]) -> bool:
    """Whose quiz may be taken: Data and Information at once, a deeper level after all before it."""
    position = LEVELS.index(level)
    return position <= 1 or mastered.issuperset(LEVELS[:position])


def next_review(
    box: int | None,
    due_at: datetime | None,
    passed: bool,
    now: datetime,
    half_life: float | None = None,
) -> tuple[int, datetime]:
    """Leitner: a pass moves the card up one box, a miss sends it back to box 1.

    With a ``half_life`` (days) from the review model, a passed card is due when the learner is
    about to forget it; without one, after the fixed interval of its box. A miss is due tomorrow
    either way.

    Passing again before the card is due changes nothing: repeating a quiz five times in a row is
    not spaced practice.
    """
    if passed and box is not None and due_at is not None and due_at > now:
        return box, due_at
    new_box = min((box or 0) + 1, len(LEITNER_DAYS)) if passed else 1
    if passed and half_life is not None:
        return new_box, now + timedelta(days=interval_days(half_life))
    return new_box, now + timedelta(days=LEITNER_DAYS[new_box - 1])
