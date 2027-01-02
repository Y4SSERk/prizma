import numpy as np
import pandas as pd
import pytest

from prizma_ml.validate_mi import confirmatory, exploratory, factor_count, validate

NAMES = ("linguistic", "musical", "spatial", "naturalistic")


def pilot(n: int, loading: float = 0.8, mixed: bool = False, seed: int = 0) -> pd.DataFrame:
    """Made-up respondents whose true structure is known: four statements per intelligence."""
    rng = np.random.default_rng(seed)
    shared = 0.3 * np.ones((len(NAMES), len(NAMES))) + 0.7 * np.eye(len(NAMES))
    traits = rng.multivariate_normal(np.zeros(len(NAMES)), shared, n)
    answers = {}
    for g, name in enumerate(NAMES):
        for i in range(4):
            # mixed: every statement measures another intelligence than the one it is filed under
            trait = traits[:, (g + i) % len(NAMES)] if mixed else traits[:, g]
            raw = loading * trait + np.sqrt(1 - loading**2) * rng.normal(size=n)
            answers[f"{name}_{i + 1}"] = np.clip(np.rint(3 + 1.2 * raw), 1, 5).astype(int)
    return pd.DataFrame(answers)


@pytest.mark.parametrize("n", [250, 600])
def test_a_sound_test_is_valid(n):
    report = validate(pilot(n), 42)
    assert report.passed and report.fit.cfi > 0.95 and report.fit.rmsea < 0.06
    assert report.factors == len(NAMES)
    assert (report.table["own_factor"] == 1).all()
    assert report.split is (n == 600)


def test_statements_filed_under_the_wrong_intelligence_fail():
    report = validate(pilot(600, mixed=True), 42)
    assert not report.passed and report.fit.cfi < 0.9
    assert not report.table["alpha_ok"].any()


def test_weak_statements_fail_on_alpha_even_when_the_structure_fits():
    report = validate(pilot(800, loading=0.45), 42)
    assert not report.passed and not report.table["alpha_ok"].all()


def test_recovers_the_numbers_it_was_made_from():
    rng = np.random.default_rng(3)
    groups = np.repeat([0, 1, 2], 4)
    phi = np.array([[1, 0.5, 0.2], [0.5, 1, -0.3], [0.2, -0.3, 1]])
    loadings = np.linspace(0.5, 0.9, 12)
    traits = rng.multivariate_normal(np.zeros(3), phi, 20000)
    x = traits[:, groups] * loadings + rng.normal(size=(20000, 12)) * np.sqrt(1 - loadings**2)
    fit = confirmatory(x, groups)
    assert fit.converged and fit.df == 12 * 13 // 2 - 12 - 12 - 3
    np.testing.assert_allclose(fit.loadings, loadings, atol=0.03)
    np.testing.assert_allclose(fit.correlations, phi, atol=0.03)
    assert fit.p_value > 0.001  # the true model is not rejected


def test_random_answers_hold_no_factor():
    x = np.random.default_rng(0).normal(size=(500, 16))
    assert factor_count(x, np.random.default_rng(1)) <= 1
    assert exploratory(x, np.repeat(range(4), 4), 0).mean() < 0.8


def test_too_few_or_useless_answers_are_refused():
    with pytest.raises(ValueError, match="needs 200"):
        validate(pilot(120), 42)
    flat = pilot(250)
    flat["musical_2"] = 3
    with pytest.raises(ValueError, match="same answer to musical_2"):
        validate(flat, 42)
    twice = pilot(250)
    twice["musical_2"] = twice["musical_1"]
    with pytest.raises(ValueError, match="repeat each other"):
        validate(twice, 42)
    with pytest.raises(Exception, match="in_range"):
        validate(pilot(250).replace(5, 9), 42)
