"""Compare the NumPy solvers with scikit-learn on a correlated design."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from sklearn.linear_model import Lasso, LinearRegression, Ridge

from playboy import Penalty, PenaltyType, Problem, SolveResult
from playboy._typing import FloatArray


@pytest.fixture
def regression_data() -> tuple[FloatArray, FloatArray]:
    """Return a deterministic full-rank design with correlated, uncentered columns."""
    rng: np.random.Generator = np.random.default_rng(192)
    X: FloatArray = rng.normal(size=(80, 6))
    X[:, 1] += 0.8 * X[:, 0]
    X[:, 3] += 0.4 * X[:, 2]
    X += np.array([1.0, -0.5, 0.0, 0.75, 0.1, 0.2])
    beta: FloatArray = np.array([2.0, -1.5, 0.0, 0.75, 0.0, 0.0])
    y: FloatArray = X @ beta + rng.normal(scale=0.15, size=X.shape[0])

    return X, y


def test_ols_matches_linear_regression(regression_data: tuple[FloatArray, FloatArray]) -> None:
    X, y = regression_data
    result: SolveResult = Problem.create(X, y).solve(epsi=1e-10)
    reference: LinearRegression = LinearRegression(fit_intercept=False).fit(X, y)

    assert result.converged
    assert_allclose(result.beta, reference.coef_, rtol=0, atol=1e-8)


@pytest.mark.parametrize("strength", [0.03, 0.4])
def test_ridge_matches_sklearn(
    regression_data: tuple[FloatArray, FloatArray], strength: float,
) -> None:
    X, y = regression_data
    problem: Problem = Problem.create(X, y).penalize(Penalty(PenaltyType.Ridge, strength))
    result: SolveResult = problem.solve(epsi=1e-10)

    # sklearn Ridge uses RSS + alpha ||β||². Multiply our objective by 2n.
    alpha: float = 2 * len(y) * strength
    reference: Ridge = Ridge(alpha=alpha, fit_intercept=False, solver="svd").fit(X, y)

    assert result.converged
    assert_allclose(result.beta, reference.coef_, rtol=0, atol=1e-8)


@pytest.mark.parametrize("strength", [0.08, 0.3])
def test_lasso_matches_sklearn(
    regression_data: tuple[FloatArray, FloatArray], strength: float,
) -> None:
    X, y = regression_data
    problem: Problem = Problem.create(X, y).penalize(Penalty(PenaltyType.LASSO, strength))
    result: SolveResult = problem.solve(epsi=1e-10)

    # sklearn Lasso also uses RSS / (2n) + alpha ||β||₁.
    reference: Lasso = Lasso(alpha=strength, fit_intercept=False, tol=1e-12).fit(X, y)

    assert result.converged
    assert_allclose(result.beta, reference.coef_, rtol=0, atol=1e-8)
    assert_array_equal(result.beta == 0, reference.coef_ == 0)
