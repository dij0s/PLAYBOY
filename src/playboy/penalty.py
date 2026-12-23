"""Ridge, Lasso and user-defined differentiable penalties."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum, auto

import numpy as np
from numpy.typing import ArrayLike

from ._typing import FloatArray

from .loss import _coefficients, _vector


class PenaltyType(StrEnum):
    """Ridge shrinks smoothly; Lasso can set coefficients exactly to zero."""

    Ridge = auto()
    LASSO = auto()
    Custom = auto()

    def evaluate(self, beta: FloatArray) -> float:
        """Evaluate the unweighted penalty.

        Parameters
        ----------
        beta : array_like, shape (p,)
            Coefficient vector.

        Returns
        -------
        float
            Squared Euclidean norm (Ridge) or absolute norm (Lasso).
        """
        beta = _vector(beta, "beta")

        if self == PenaltyType.Ridge:
            return float(beta @ beta)

        if self == PenaltyType.LASSO:
            return float(np.abs(beta).sum())

        raise NotImplementedError("Custom penalties require a callable term.")


@dataclass(frozen=True)
class Penalty:
    """A weighted penalty, with optional custom value and gradient callbacks.

    Parameters
    ----------
    type : PenaltyType
        Penalty family.
    strength : float
        Finite, nonnegative regularization weight.
    term : callable, optional
        Unweighted custom penalty value.
    gradient : callable, optional
        Unweighted custom gradient, required when solving a custom penalty.

    Notes
    -----
    Ridge uses strength * ||beta||², with gradient 2 * strength * beta.
    Lasso uses strength * ||beta||₁ and is handled by soft-thresholding.
    Custom penalties used by the solvers must be differentiable.
    """

    type: PenaltyType
    strength: float
    term: Callable[[FloatArray], float] | None = None
    gradient: Callable[[FloatArray], FloatArray] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "type", PenaltyType(self.type))

        if not np.isscalar(self.strength) or not np.isfinite(self.strength) or self.strength < 0:
            raise ValueError("Penalty strength must be finite and nonnegative.")

        if self.type == PenaltyType.Custom and not callable(self.term):
            raise ValueError("Missing callable custom penalty term.")

        if self.gradient is not None and not callable(self.gradient):
            raise TypeError("gradient must be callable.")

    def __call__(self, beta: FloatArray) -> float:
        """Evaluate the weighted penalty at a finite coefficient vector."""
        beta = _vector(beta, "beta")

        if self.strength == 0:
            return 0.0

        value: float

        if self.type == PenaltyType.Custom:
            if self.term is None:
                raise ValueError("Missing custom penalty term.")

            value = self.term(beta)
        else:
            value = self.type.evaluate(beta)


        if np.ndim(value) != 0 or not np.isfinite(value):
            raise ValueError("The penalty must return a finite scalar.")

        return float(self.strength * value)

    def derivative(self, beta: FloatArray) -> FloatArray:
        """Evaluate the weighted gradient of a differentiable penalty."""
        beta = _vector(beta, "beta")

        if self.strength == 0:
            return np.zeros_like(beta)

        if self.type == PenaltyType.Ridge:
            return 2 * self.strength * beta

        if self.type == PenaltyType.Custom and self.gradient is not None:
            return self.strength * _coefficients(self.gradient(beta), beta.size)

        raise ValueError("This penalty has no gradient; Lasso requires a proximal solver.")


def soft_thresholding(z: ArrayLike, tau: float) -> FloatArray:
    """Apply sign(z) * max(abs(z) - tau, 0) componentwise.

    Parameters
    ----------
    z : array_like
        Finite scalar or array.
    tau : float
        Finite, nonnegative threshold.

    Returns
    -------
    ndarray or numpy scalar
        Thresholded input, preserving its shape.
    """

    if not np.isscalar(tau) or not np.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative.")

    if np.iscomplexobj(z):
        raise ValueError("z must be real.")

    z = np.asarray(z, dtype=float)

    if not np.all(np.isfinite(z)):
        raise ValueError("z must be finite.")

    return np.asarray(np.sign(z) * np.maximum(np.abs(z) - tau, 0), dtype=float)
