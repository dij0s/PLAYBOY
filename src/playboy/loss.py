"""Least-squares loss and shared input validation."""

import numpy as np
from numpy.typing import ArrayLike

from ._typing import FloatArray


def _vector(value: ArrayLike, name: str) -> FloatArray:
    """Convert a finite, real vector to floating point."""

    if np.iscomplexobj(value):
        raise ValueError(f"{name} must be real.")

    value = np.asarray(value, dtype=float)

    if value.ndim != 1 or not value.size or not np.all(np.isfinite(value)):
        raise ValueError(f"{name} must be a nonempty, finite vector.")

    return value


def _data(X: ArrayLike, y: ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Validate data, treating a one-dimensional X as a single feature."""

    if np.iscomplexobj(X):
        raise ValueError("X must be real.")

    X = np.asarray(X, dtype=float)

    if X.ndim == 1:
        X = X[:, None]
    y = _vector(y, "y")

    if (X.ndim != 2 or 0 in X.shape or X.shape[0] != y.size
            or not np.all(np.isfinite(X))):
        raise ValueError("X must be finite with shape (len(y), p), p >= 1.")

    return X, y


def _coefficients(beta: ArrayLike, p: int) -> FloatArray:
    """Validate the coefficient vector against the number of features."""
    beta = _vector(beta, "beta")

    if beta.size != p:
        raise ValueError(f"beta must have shape ({p},).")

    return beta


def least_squares_loss(X: ArrayLike, y: ArrayLike, beta: ArrayLike) -> float:
    """Evaluate the loss ||X beta - y||² / (2n).

    Parameters
    ----------
    X : array_like, shape (n, p) or (n,)
        Design matrix. A vector represents one feature.
    y : array_like, shape (n,)
        Response vector.
    beta : array_like, shape (p,)
        Coefficient vector.

    Returns
    -------
    float
        Half the mean squared residual.
    """
    X, y = _data(X, y)
    beta = _coefficients(beta, X.shape[1])
    residual: FloatArray = X @ beta - y

    return float(residual @ residual / (2 * y.size))


def least_squares_gradient(X: ArrayLike, y: ArrayLike, beta: ArrayLike) -> FloatArray:
    """Evaluate X.T @ (X beta - y) / n.

    Parameters
    ----------
    X : array_like, shape (n, p) or (n,)
        Design matrix.
    y : array_like, shape (n,)
        Response vector.
    beta : array_like, shape (p,)
        Coefficient vector.

    Returns
    -------
    ndarray, shape (p,)
        Gradient of the unpenalized loss.
    """
    X, y = _data(X, y)
    beta = _coefficients(beta, X.shape[1])

    return X.T @ (X @ beta - y) / y.size
