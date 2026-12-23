"""Verify that validation chooses a weight while training determines the fit."""

import numpy as np
from numpy.testing import assert_allclose

from playboy import PenaltyType, Problem, SelectionResult, select_strength


def test_validation_selects_a_training_fit_by_unpenalized_mse() -> None:
    # With a constant training design and mean 3, Ridge gives β = 3/(1 + 2λ).
    training: Problem = Problem.create([[1.0], [1.0]], [2.0, 4.0])
    result: SelectionResult = select_strength(
        training,
        np.ones((3, 1)),
        [1.0, 2.0, 3.0],
        penalty_type=PenaltyType.Ridge,
        strengths=[0.0, 0.25, 1.0],
    )

    assert_allclose([fit.beta.item() for fit in result.fits], [3.0, 2.0, 1.0])
    assert_allclose(result.validation_errors, [5 / 3, 2 / 3, 5 / 3])
    assert result.strength == 0.25
    assert_allclose(result.fit.beta, [2.0])
