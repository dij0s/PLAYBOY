"""Generate data."""

import numpy as np


def generate_data(
    n: int,
    alpha: float,
    sigma: float,
    x_min: float = -5,
    x_max: float = 5
) -> tuple[np.ndarray, np.ndarray]:  # pyright: ignore[reportUnknownMemberType]
    X: np.ndarray = np.random.uniform(x_min, x_max, n)
    y: np.ndarray = alpha * X + np.random.normal(0, sigma, n)
    return y, X
