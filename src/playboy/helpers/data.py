"""Generate scalar regression data."""

import numpy as np

from .._typing import FloatArray


def generate_data(n: int, alpha: float, sigma: float,
                  x_min: float = -5, x_max: float = 5,
                  *, seed: int | None = None) -> tuple[FloatArray, FloatArray]:
    """Generate y = alpha * X + Gaussian noise, without an intercept.

    Parameters
    ----------
    n : int
        Positive number of observations.
    alpha : float
        Finite regression slope.
    sigma : float
        Finite, nonnegative noise standard deviation.
    x_min, x_max : float, optional
        Finite bounds of the uniform feature distribution, with x_min < x_max.
    seed : int, optional
        Seed for a local NumPy random generator.

    Returns
    -------
    y : ndarray, shape (n,)
        Response vector.
    X : ndarray, shape (n,)
        Feature vector, preserving the lab's (y, X) return convention.
    """

    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer.")

    name: str
    value: float

    for name, value in (("alpha", alpha), ("sigma", sigma),
                        ("x_min", x_min), ("x_max", x_max)):
        if not np.isscalar(value) or not np.isfinite(value):
            raise ValueError(f"{name} must be a finite scalar.")

    if sigma < 0:
        raise ValueError("sigma must be nonnegative.")

    if x_min >= x_max:
        raise ValueError("x_min must be smaller than x_max.")

    rng: np.random.Generator = np.random.default_rng(seed)
    X: FloatArray = rng.uniform(x_min, x_max, n)
    y: FloatArray = alpha * X + rng.normal(0, sigma, n)

    return y, X
