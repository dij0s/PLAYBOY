"""A lightweight, chainable interface to penalized least squares."""

from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from ._typing import FloatArray

from .loss import _coefficients, _data, least_squares_loss
from .penalty import Penalty, PenaltyType
from .solvers import SolveResult, gradient_descent, proximal_gradient


@dataclass(kw_only=True)
class Problem:
    """Least-squares data and additive penalties.

    Parameters
    ----------
    X : array_like, shape (n, p) or (n,)
        Design matrix, copied on construction.
    y : array_like, shape (n,)
        Response vector, copied on construction.
    penalties : list of Penalty, optional
        Penalties applied to every coefficient, including constant columns.

    Notes
    -----
    No intercept or standardization is added automatically. Supply a column
    of ones for an intercept, or transform the data explicitly before fitting.
    The loss is ||X beta - y||² / (2n).
    """

    X: FloatArray
    y: FloatArray
    penalties: list[Penalty] = field(default_factory=list)

    def __post_init__(self) -> None:
        X: FloatArray
        y: FloatArray
        X, y = _data(self.X, self.y)
        self.X, self.y = X.copy(), y.copy()
        self.penalties = list(self.penalties or ())

        if not all(isinstance(p, Penalty) for p in self.penalties):
            raise TypeError("penalties must contain Penalty instances.")

    def __repr__(self) -> str:
        penalties: list[tuple[str, str]] = [(p.type.name, f"λ={p.strength}") for p in self.penalties]

        return f"{type(self).__name__} problem, X {self.X.shape}, y {self.y.shape}, penalties {penalties}"

    @classmethod
    def create(cls, X: ArrayLike, y: ArrayLike) -> Self:
        """Instantiate a problem without changing the data scale.

        Parameters
        ----------
        X : array_like, shape (n, p) or (n,)
            Design matrix.
        y : array_like, shape (n,)
            Response vector.

        Returns
        -------
        Problem
            Validated instance of the calling class.
        """

        design: FloatArray
        response: FloatArray
        design, response = _data(X, y)

        return cls(X=design, y=response)

    def penalize(self, penalty: Penalty) -> Self:
        """Return a new problem with an additional penalty.

        Parameters
        ----------
        penalty : Penalty
            Weighted penalty to append.

        Returns
        -------
        Problem
            New instance with the existing and additional penalties.
        """

        if not isinstance(penalty, Penalty):
            raise TypeError("penalty must be a Penalty instance.")

        return type(self)(X=self.X, y=self.y, penalties=[*self.penalties, penalty])

    def objective(self, beta: ArrayLike) -> float:
        """Evaluate the least-squares loss plus all weighted penalties."""
        beta = _coefficients(beta, self.X.shape[1])

        return least_squares_loss(self.X, self.y, beta) + sum(p(beta) for p in self.penalties)

    def solve(
        self,
        beta_0: ArrayLike | None = None,
        *,
        eta: float | None = None,
        epsi: float = 1.e-6,
        max_steps: int = 1000,
        method: str = "auto",
    ) -> SolveResult:
        """Estimate coefficients with a selected iterative method.

        Parameters
        ----------
        beta_0 : array_like, shape (p,), optional
            Initial point; defaults to zero.
        eta : float, optional
            Step size; chosen automatically for built-in penalties.
        epsi : float, optional
            Absolute gradient mapping tolerance.
        max_steps : int, optional
            Maximum number of updates.
        method : {'auto', 'gradient_descent', 'proximal_gradient'}, optional
            Automatic selection uses proximal gradient for active Lasso terms
            and gradient descent otherwise.

        Returns
        -------
        SolveResult
            Estimated coefficients and convergence information.
        """

        if method == "auto":
            method = "proximal_gradient" if any(
                p.type == PenaltyType.LASSO and p.strength > 0 for p in self.penalties
            ) else "gradient_descent"

        solvers: dict[str, Callable[..., SolveResult]] = {"gradient_descent": gradient_descent, "proximal_gradient": proximal_gradient}

        if method not in solvers:
            raise ValueError(f"Unknown solver method: {method!r}.")

        return solvers[method](
            self.X,
            self.y,
            beta_0,
            eta,
            epsi,
            max_steps,
            penalties=self.penalties,
        )

    def analytical_solution(self) -> FloatArray:
        """Return an OLS or Ridge reference solution using stable least squares.

        Returns
        -------
        ndarray, shape (p,)
            Minimum-norm coefficients, including for rank-deficient designs.

        Raises
        ------
        ValueError
            If an active penalty is neither Ridge nor absent.
        """

        if any(p.strength > 0 and p.type != PenaltyType.Ridge for p in self.penalties):
            raise ValueError("An analytical solution is available only for OLS and Ridge.")

        ridge: float = sum(p.strength for p in self.penalties)

        if ridge == 0:
            return np.linalg.lstsq(self.X, self.y, rcond=None)[0]

        # Augmenting X avoids explicitly forming the normal equations.
        p: int = self.X.shape[1]
        X: FloatArray = np.vstack((self.X, np.sqrt(2 * len(self.y) * ridge) * np.eye(p)))
        y: FloatArray = np.concatenate((self.y, np.zeros(p)))

        return np.linalg.lstsq(X, y, rcond=None)[0]


class OrdinaryLeastSquares(Problem):
    """Least-squares problem; .penalize(...) also permits Ridge and Lasso."""
