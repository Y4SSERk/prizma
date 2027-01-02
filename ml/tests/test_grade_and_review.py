"""The grader and the review model on made-up data whose right answer is known."""

import csv
import gzip

import numpy as np
import pandas as pd
import pytest

from inference_service.registry import TabularModel
from prizma_ml import grade, registry, review

# --- grader ----------------------------------------------------------------------------------


def scored(per_question: int = 60) -> pd.DataFrame:
    """Ten questions; the more of the question's key words an answer has, the better its score."""
    rng = np.random.default_rng(0)
    rows = []
    for q in range(1, 11):
        keys = [f"key{chr(96 + q)}{w}" for w in ("alpha", "bravo", "delta", "gamma")]
        top = 3 if q in (1, 2, 5, 6) else 2
        for _ in range(per_question):
            score = int(rng.integers(0, top + 1))
            words = keys[: round(4 * score / top)] + [f"filler{n}" for n in rng.integers(0, 90, 6)]
            rows.append((len(rows) + 1, q, score, score, " ".join(rng.permutation(words))))
    return pd.DataFrame(rows, columns=["id", "question", "score1", "score2", "text"])


class WordEmbedder:
    def embed(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for row, text in zip(out, texts, strict=True):
            for word in text.split():
                row[sum(map(ord, word)) % 64] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)


@pytest.fixture
def graded(tmp_path, monkeypatch):
    for module in (grade, registry):
        monkeypatch.setattr(module, "GRADE_BUNDLE", tmp_path / "bundle")
        monkeypatch.setattr(module, "GRADE_METRICS", tmp_path / "metrics.json")
        monkeypatch.setattr(module, "GRADE_DATASET", tmp_path / "grade.npz")
    monkeypatch.setattr(grade, "load_raw", scored)
    grade.dataset(WordEmbedder())
    return tmp_path / "bundle"


def test_the_grader_learns_questions_it_has_never_seen(graded):
    train, test = grade.load_split("train"), grade.load_split("test")
    assert len(np.unique(test["question"])) == 3
    assert not set(train["question"]) & set(test["question"])
    metrics = grade.train()
    assert metrics["cv_qwk"] > 0.6 and metrics["raters_qwk"] == 1
    held_out = registry.GradeTest()
    model = TabularModel.load("grade", "1", graded)
    assert held_out.score(model) > 0.6
    assert set(held_out.details(model)["by_question"]) == set(test["question"].tolist())


def test_references_are_other_full_mark_answers_to_the_same_question():
    df = scored()
    df["grade"] = grade.grade_of(df)
    for i, refs in enumerate(grade.pick_references(df, np.random.default_rng(0))):
        assert 1 <= len(refs) <= 3 and i not in refs and len(set(refs)) == len(refs)
        assert (df["question"][refs] == df["question"][i]).all() and (df["grade"][refs] == 2).all()


def test_scores_of_two_and_three_points_share_one_scale():
    raw = pd.DataFrame({"question": [1, 1, 1, 1, 3, 3, 3], "score1": [0, 1, 2, 3, 0, 1, 2]})
    assert grade.grade_of(raw).tolist() == [0, 1, 1, 2, 0, 1, 2]


# --- review timing ---------------------------------------------------------------------------

TRUE = np.array([0.6, -0.5, 2.0])


def practice(n: int, learners: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    seen = rng.integers(1, 30, n)
    correct = rng.binomial(seen, 0.85)
    x = np.sqrt(1 + np.stack([correct, seen - correct], axis=1))
    days = rng.exponential(6, n) + 0.01
    p = review.recall(review.half_lives(TRUE, x), days)
    return pd.DataFrame(
        {
            "p_recall": rng.binomial(5, p) / 5,
            "timestamp": 1_360_000_000 + np.arange(n),
            "delta": (days * 86400).astype(int) + 1,
            "user_id": [f"u:{u}" for u in rng.integers(0, learners, n)],
            "lexeme_id": "x",
            "history_seen": seen,
            "history_correct": correct,
        }
    )


@pytest.fixture
def traces(tmp_path, monkeypatch):
    for module in (review, registry):
        monkeypatch.setattr(module, "REVIEW_BUNDLE", tmp_path / "bundle")
        monkeypatch.setattr(module, "REVIEW_METRICS", tmp_path / "metrics.json")
        monkeypatch.setattr(module, "REVIEW_DATASET", tmp_path / "review.npz")
    monkeypatch.setattr(review, "REVIEW_RAW", tmp_path / "thin.csv.gz")
    return tmp_path


def test_half_lives_are_recovered_and_beat_fixed_steps(traces):
    practice(40_000).to_csv(traces / "thin.csv.gz", index=False)
    review.dataset()
    metrics = review.train()
    found = [metrics["weights"][k] for k in ("right", "wrong", "bias")]
    np.testing.assert_allclose(found, TRUE, atol=0.12)
    assert metrics["rows"] == {"train": 32_000, "val": 4_000, "test": 4_000}
    test = registry.ReviewTest()
    model = TabularModel.load("review", "1", traces / "bundle")
    assert test.score(model) < test.baselines["leitner"] - 0.02
    # What is served is what was fitted.
    x = np.array([[1, 1], [3, 1], [2, 2.5]], dtype=np.float32)
    expected = review.half_lives(np.array(found), x)
    np.testing.assert_allclose(model.predict(x)[:, 0], expected, rtol=0.01)


def test_thinning_keeps_whole_learners(traces):
    full = practice(5_000)
    full.to_csv(traces / "full.csv.gz", index=False)
    review.thin(traces / "full.csv.gz")
    with gzip.open(traces / "thin.csv.gz", "rt", newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == review.COLUMNS and 200 < len(rows) < 900
    sizes = full["user_id"].value_counts()
    for user, count in pd.Series([r["user_id"] for r in rows]).value_counts().items():
        assert sizes[user] == count


def test_impossible_rows_stop_the_pipeline(traces):
    bad = practice(100)
    bad.loc[3, "history_correct"] = bad.loc[3, "history_seen"] + 1
    bad.to_csv(traces / "thin.csv.gz", index=False)
    with pytest.raises(Exception, match="Check"):
        review.dataset()


def test_gates_know_that_a_smaller_error_is_better():
    gates = {"min_gain_over_baseline": 0.02, "max_p95_ms": 100}

    def refused(score, baseline, champion=None) -> bool:
        return bool(registry.check_gates(score, baseline, champion, 1, gates, "MAE", True))

    assert not refused(0.13, 0.23)
    assert refused(0.22, 0.23) and refused(0.3, 0.23) and refused(0.13, 0.23, champion=0.12)
