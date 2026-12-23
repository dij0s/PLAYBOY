"""Select regularization strength using a held-out validation set."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ._typing import FloatArray
from .loss import _data
from .penalty import Penalty, PenaltyType
from .problem import Problem
from .solvers import SolveResult


@dataclass(frozen=True)
class SelectionResult:
    """Validation search results, in candidate order.

    Attributes
    ----------
    strengths : ndarray, shape (n_candidates,)
        Regularization strengths searched.
    validation_errors : ndarray, shape (n_candidates,)
        Unpenalized validation MSE for each training fit.
    fits : tuple of SolveResult
        Fits computed exclusively from training data.
    best_index : int
        Index of the smallest validation error; ties prefer the first candidate.
    """

    strengths: FloatArray
    validation_errors: FloatArray
    fits: tuple[SolveResult, ...]
    best_index: int

    @property
    def strength(self) -> float:
        """Selected regularization strength."""
        return float(self.strengths[self.best_index])

    @property
    def fit(self) -> SolveResult:
        """Selected training fit, without refitting on validation data."""
        return self.fits[self.best_index]


def select_strength(
    training: Problem,
    X_validation: ArrayLike,
    y_validation: ArrayLike,
    *,
    penalty_type: PenaltyType,
    strengths: Sequence[float] | FloatArray,
    eta: float | None = None,
    epsi: float = 1.e-6,
    max_steps: int = 1000,
) -> SelectionResult:
    """Fit beta on training data and choose lambda by validation MSE.

    Parameters
    ----------
    training : Problem
        Unpenalized training problem. The instance is left unchanged.
    X_validation : array_like, shape (n_validation, p)
        Held-out features with the same columns as training data.
    y_validation : array_like, shape (n_validation,)
        Held-out responses.
    penalty_type : PenaltyType
        Ridge or LASSO.
    strengths : sequence of float
        Nonempty grid of finite, nonnegative candidate weights.
    eta : float, optional
        Solver step size; automatic by default.
    epsi : float, optional
        Solver stationarity tolerance.
    max_steps : int, optional
        Maximum updates for each training fit.

    Returns
    -------
    SelectionResult
        Candidate scores, training fits and the selected candidate.

    Raises
    ------
    ValueError
        If data, penalty family or candidate weights are invalid.
    RuntimeError
        If any training fit fails to converge. Increase the iteration budget
        or adjust the step size before comparing candidate scores.

    Notes
    -----
    Validation scores contain no penalty term. No test data is accepted or
    used by this routine. A boundary optimum suggests expanding the grid.
    """
    if not isinstance(training, Problem):
        raise TypeError("training must be a Problem instance.")

    if training.penalties:
        raise ValueError("Supply an unpenalized training problem.")

    penalty_type = PenaltyType(penalty_type)

    if penalty_type not in (PenaltyType.Ridge, PenaltyType.LASSO):
        raise ValueError("Selection supports Ridge and LASSO penalties.")

    if np.iscomplexobj(strengths):
        raise ValueError("strengths must be real.")

    candidates: FloatArray = np.asarray(strengths, dtype=float)

    if (
        candidates.ndim != 1
        or candidates.size == 0
        or not np.all(np.isfinite(candidates))
        or np.any(candidates < 0)
    ):
        raise ValueError("strengths must be a nonempty vector of finite nonnegative values.")

    X_val: FloatArray
    y_val: FloatArray
    X_val, y_val = _data(X_validation, y_validation)

    if X_val.shape[1] != training.X.shape[1]:
        raise ValueError("Training and validation must have the same feature count.")

    fits: list[SolveResult] = []
    errors: list[float] = []
    strength: np.float64

    for strength in candidates:
        penalty: Penalty = Penalty(penalty_type, float(strength))
        problem: Problem = training.penalize(penalty)
        fit: SolveResult = problem.solve(eta=eta, epsi=epsi, max_steps=max_steps)

        if not fit.converged:
            raise RuntimeError(f"Training fit did not converge for lambda={strength}.")

        residual: FloatArray = X_val @ fit.beta - y_val
        error: float = float(np.mean(residual**2))

        if not np.isfinite(error):
            raise ArithmeticError("Validation MSE is not finite.")

        fits.append(fit)
        errors.append(error)

    validation_errors: FloatArray = np.asarray(errors, dtype=float)
    best_index: int = int(np.argmin(validation_errors))

    return SelectionResult(
        strengths=candidates.copy(),
        validation_errors=validation_errors,
        fits=tuple(fits),
        best_index=best_index,
    )
