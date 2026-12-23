"""Gradient and proximal gradient descent, implemented with NumPy."""

from collections.abc import Sequence
from dataclasses import dataclass
import warnings

import numpy as np
from numpy.typing import ArrayLike

from ._typing import FloatArray

from .loss import _coefficients, _data
from .penalty import Penalty, PenaltyType, soft_thresholding


@dataclass(frozen=True)
class SolveResult:
    """Solver output.

    Attributes
    ----------
    beta : ndarray, shape (p,)
        Last finite coefficient vector.
    converged : bool
        Whether the stationarity criterion was met.
    n_steps : int
        Number of completed updates.
    loss_history : ndarray
        Full objective values, including the initial point.
    message : str
        Reason for termination.
    eta : float
        Step size used by the solver.
    """

    beta: FloatArray
    converged: bool
    n_steps: int
    loss_history: FloatArray
    message: str
    eta: float


def _solve(
    X: ArrayLike,
    y: ArrayLike,
    beta_0: ArrayLike | None,
    eta: float | None,
    epsi: float,
    max_steps: int,
    penalties: Sequence[Penalty] | None,
    proximal: bool,
) -> SolveResult:
    X, y = _data(X, y)
    beta: FloatArray

    if beta_0 is None:
        beta = np.zeros(X.shape[1], dtype=float)
    else:
        beta = _coefficients(beta_0, X.shape[1]).copy()

    penalties = tuple(penalties or ())

    if not all(isinstance(p, Penalty) for p in penalties):
        raise TypeError("penalties must contain Penalty instances.")

    smooth: list[Penalty] = [
        penalty
        for penalty in penalties
        if penalty.type != PenaltyType.LASSO and penalty.strength > 0
    ]
    lasso: float = sum(p.strength for p in penalties if p.type == PenaltyType.LASSO)

    if lasso and not proximal:
        raise ValueError("Use proximal_gradient for Lasso penalties.")

    if any(p.type == PenaltyType.Custom and p.gradient is None for p in smooth):
        raise ValueError("Custom penalties require a gradient callback to solve.")

    if not np.isscalar(epsi) or not np.isfinite(epsi) or epsi <= 0:
        raise ValueError("epsi must be finite and strictly positive.")

    if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer.")

    if eta is None:
        if any(p.type == PenaltyType.Custom for p in smooth):
            raise ValueError("Supply eta explicitly for custom penalties.")

        # The smooth gradient has Lipschitz constant ||X||₂²/n + 2 lambda_ridge.
        L: float = float(np.linalg.norm(X, ord=2) ** 2 / y.size)
        L += 2 * sum(p.strength for p in smooth)
        eta = 1 / L if L > 0 else 1.0

    if not np.isscalar(eta) or not np.isfinite(eta) or eta <= 0:
        raise ValueError("eta must be finite and strictly positive.")

    def objective(b: FloatArray) -> float:
        residual: FloatArray = X @ b - y

        return float(residual @ residual / (2 * y.size) + sum(p(b) for p in penalties))

    history: list[float] = [objective(beta)]

    if not np.isfinite(history[0]):
        raise ValueError("The initial objective must be finite.")

    converged: bool = False
    message: str = "Maximum number of iterations reached."

    step: int
    penalty: Penalty

    for step in range(max_steps):
        with np.errstate(over="ignore", invalid="ignore"):
            gradient: FloatArray = X.T @ (X @ beta - y) / y.size

            for penalty in smooth:
                gradient += penalty.derivative(beta)

            candidate: FloatArray = beta - eta * gradient

            if not np.all(np.isfinite(candidate)):
                message = "Nonfinite iterate; returning the last finite iterate."
                break

            if lasso:
                candidate = soft_thresholding(candidate, eta * lasso)

            value: float = objective(candidate)

        if not np.isfinite(value):
            message = "Nonfinite objective; returning the last finite iterate."
            break

        # The proximal gradient mapping equals the gradient for smooth objectives.
        # Scaling by eta avoids false convergence solely because eta is tiny.
        mapping_norm: float = float(np.linalg.norm((beta - candidate) / eta))
        beta = candidate
        history.append(value)

        if mapping_norm <= epsi:
            converged = True
            message = "Gradient mapping norm reached the tolerance."
            break

    if not converged:
        warnings.warn(message, RuntimeWarning, stacklevel=3)

    return SolveResult(
        beta=beta,
        converged=converged,
        n_steps=len(history) - 1,
        loss_history=np.asarray(history, dtype=float),
        message=message,
        eta=float(eta),
    )


def gradient_descent(
    X: ArrayLike,
    y: ArrayLike,
    beta_0: ArrayLike | None = None,
    eta: float | None = None,
    epsi: float = 1.e-6,
    max_steps: int = 1000,
    *,
    penalties: Sequence[Penalty] | None = None,
) -> SolveResult:
    """Minimize differentiable penalized least squares by gradient descent.

    Parameters
    ----------
    X : array_like, shape (n, p) or (n,)
        Design matrix.
    y : array_like, shape (n,)
        Response vector.
    beta_0 : array_like, shape (p,), optional
        Initial coefficients; defaults to zeros.
    eta : float, optional
        Positive step size. Defaults to the reciprocal Lipschitz constant
        for built-in penalties. Custom penalties require an explicit value.
    epsi : float, optional
        Absolute tolerance on the gradient mapping norm (default 1e-6).
    max_steps : int, optional
        Maximum number of updates (default 1000).
    penalties : sequence of Penalty, optional
        Additive differentiable penalties.

    Returns
    -------
    SolveResult
        Coefficients, convergence status and objective history.

    Warns
    -----
    RuntimeWarning
        If the iteration limit is reached or an iterate becomes nonfinite.

    Notes
    -----
    For convex built-in objectives, eta <= 1/L is a safe choice.
    Convergence of arbitrary custom penalties depends on their properties
    and the supplied step size.
    """

    return _solve(X, y, beta_0, eta, epsi, max_steps, penalties, False)


def proximal_gradient(
    X: ArrayLike,
    y: ArrayLike,
    beta_0: ArrayLike | None = None,
    eta: float | None = None,
    epsi: float = 1.e-6,
    max_steps: int = 1000,
    *,
    penalties: Sequence[Penalty] | None = None,
) -> SolveResult:
    """Minimize penalized least squares using iterative soft-thresholding.

    Parameters
    ----------
    X : array_like, shape (n, p) or (n,)
        Design matrix.
    y : array_like, shape (n,)
        Response vector.
    beta_0 : array_like, shape (p,), optional
        Initial coefficients; defaults to zeros.
    eta : float, optional
        Step size for the smooth part; automatic for built-in penalties.
    epsi : float, optional
        Absolute tolerance on the proximal gradient mapping norm.
    max_steps : int, optional
        Maximum number of updates.
    penalties : sequence of Penalty, optional
        Lasso and optional additive differentiable penalties.

    Returns
    -------
    SolveResult
        Last finite coefficients, convergence status and objective history.

    Warns
    -----
    RuntimeWarning
        On nonfinite iterates or exhaustion of the iteration budget.

    Notes
    -----
    Applies S_(eta * lambda_lasso) after each smooth gradient step.
    Multiple Lasso weights add; Ridge contributes to the smooth gradient.
    With no Lasso penalty, this is ordinary gradient descent.
    """

    return _solve(X, y, beta_0, eta, epsi, max_steps, penalties, True)
