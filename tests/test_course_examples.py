"""Closed-form examples from the lecture notes and exercise sheets."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from playboy import Penalty, PenaltyType, Problem, SolveResult
from playboy import least_squares_gradient, least_squares_loss
from playboy._typing import FloatArray


def test_lecture_notes_mean_fit_with_constant_design() -> None:
    """The constant-column OLS fit is the mean of the notes' five observations."""
    y: FloatArray = np.array([2.0, 4.0, 5.0, 7.0, 7.0])
    X: FloatArray = np.ones((5, 1))
    result: SolveResult = Problem.create(X, y).solve()

    assert result.converged
    assert_allclose(result.beta, [5.0], atol=1e-10)
    assert least_squares_loss(X, y, [5.0]) == pytest.approx(1.8)
    assert_allclose(least_squares_gradient(X, y, [4.0]), [-1.0])


@pytest.mark.parametrize(
    ("exercise_lambda", "expected"),
    [(1.0, (3.0, -1.0, 0.0, 0.0)), (2.5, (1.5, 0.0, 0.0, 0.0))],
)
def test_td2_orthonormal_lasso(
    exercise_lambda: float, expected: tuple[float, ...],
) -> None:
    """Series 2, exercise 4: soft-threshold (4, -2, 0.8, 0.1)."""
    identity: FloatArray = np.eye(4)
    X: FloatArray = np.vstack((identity, -identity)) / np.sqrt(2)
    scores: FloatArray = np.array([4.0, -2.0, 0.8, 0.1])
    y: FloatArray = X @ scores + 2.0  # The constant residual is orthogonal to X.

    # The exercise uses RSS / 2, so divide its full objective by n.
    problem: Problem = Problem.create(X, y).penalize(
        Penalty(PenaltyType.LASSO, exercise_lambda / len(y)),
    )
    result: SolveResult = problem.solve(beta_0=np.ones(4), epsi=1e-10)

    assert result.converged
    assert_allclose(result.beta, expected, rtol=0, atol=1e-9)
    assert_array_equal(result.beta == 0, np.asarray(expected) == 0)


def test_td5_ridge_solution_and_three_gradient_steps() -> None:
    """TD5, exercise 5: the diagonal design decouples the two gradient updates."""
    X: FloatArray = np.diag([1.0, 2.0])
    y: FloatArray = np.array([2.0, 4.0])
    exercise_lambda: float = 1.0
    exercise_step: float = 0.2

    # The sheet uses (RSS + λ ||β||²) / 2. Dividing by n scales
    # its gradient by 1/n, so multiply the step by n to match the iterates.
    problem: Problem = Problem.create(X, y).penalize(
        Penalty(PenaltyType.Ridge, exercise_lambda / (2 * len(y))),
    )

    with pytest.warns(RuntimeWarning, match="Maximum number"):
        three_steps: SolveResult = problem.solve(eta=exercise_step * len(y), max_steps=3)

    assert not three_steps.converged
    assert three_steps.n_steps == 3
    assert_allclose(three_steps.beta, [0.784, 1.6], rtol=0, atol=1e-12)
    assert len(three_steps.loss_history) == 4
    assert np.all(np.diff(three_steps.loss_history) < 0)

    result: SolveResult = problem.solve(epsi=1e-10)
    assert result.converged
    assert_allclose(result.beta, [1.0, 1.6], rtol=0, atol=1e-9)
    assert_allclose(problem.analytical_solution(), [1.0, 1.6], rtol=0, atol=1e-12)


def test_td6_total_variation_design_and_unpenalized_intercept() -> None:
    """Series 6, exercise 3: fit the jumps of a two-level signal."""
    y: FloatArray = np.array([1.0, 1.0, 5.0, 5.0])
    # Column j accumulates the jump between observations j and j + 1.
    X: FloatArray = np.tril(np.ones((len(y), len(y) - 1)), k=-1)
    means: FloatArray = X.mean(axis=0)
    response_mean: float = float(y.mean())

    # Centering profiles out the intercept, so only the jumps are penalized.
    problem: Problem = Problem.create(X - means, y - response_mean).penalize(
        Penalty(PenaltyType.LASSO, 1.0 / len(y)),
    )
    result: SolveResult = problem.solve(epsi=1e-10)
    intercept: float = response_mean - float(means @ result.beta)

    # With unit TV weight each two-point plateau shifts by 1/2 toward the other.
    assert result.converged
    assert_allclose(result.beta, [0.0, 3.0, 0.0], rtol=0, atol=1e-9)
    assert_allclose(intercept + X @ result.beta, [1.5, 1.5, 4.5, 4.5], atol=1e-9)
