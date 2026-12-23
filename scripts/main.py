"""Fit on training data, select lambda on validation, then evaluate on test."""

import numpy as np
from numpy.typing import NDArray

from playboy import OrdinaryLeastSquares, PenaltyType, Problem, SolveResult
from playboy._typing import FloatArray
from playboy.helpers.data import generate_data
from playboy.selection import SelectionResult, select_strength

n: int = 1000
X: FloatArray
y: FloatArray
y, X = generate_data(n=n, alpha=2.0, sigma=1.0, seed=42)

# Shuffle once, then form disjoint 60% / 20% / 20% subsets.
# This random split suits the independent observations generated here.
rng: np.random.Generator = np.random.default_rng(43)
indices: NDArray[np.int64] = rng.permutation(n)
train_end: int = int(0.6 * n)
validation_end: int = int(0.8 * n)

train_indices: NDArray[np.int64] = indices[:train_end]
validation_indices: NDArray[np.int64] = indices[train_end:validation_end]
test_indices: NDArray[np.int64] = indices[validation_end:]

problem: Problem = OrdinaryLeastSquares.create(X=X[train_indices], y=y[train_indices])
strengths: FloatArray = np.concatenate(([0.0], np.logspace(-4, 1, 30)))
ols: SolveResult = problem.solve()

if not ols.converged:
    raise RuntimeError("OLS did not converge.")

# Test data is used only for final evaluation, never for choosing lambda.
X_test: FloatArray = X[test_indices, None]
y_test: FloatArray = y[test_indices]
ols_test_mse: float = float(np.mean((X_test @ ols.beta - y_test) ** 2))
print(f"OLS: beta={ols.beta}, test MSE={ols_test_mse:.6f}")

penalty_type: PenaltyType

for penalty_type in (PenaltyType.Ridge, PenaltyType.LASSO):
    selection: SelectionResult = select_strength(
        problem,
        X[validation_indices],
        y[validation_indices],
        penalty_type=penalty_type,
        strengths=strengths,
    )

    beta: FloatArray = selection.fit.beta
    validation_mse: float = float(selection.validation_errors[selection.best_index])
    test_mse: float = float(np.mean((X_test @ beta - y_test) ** 2))

    print(
        f"{penalty_type.name}: lambda={selection.strength:.6g}, beta={beta}, "
        f"validation MSE={validation_mse:.6f}, test MSE={test_mse:.6f}"
    )
