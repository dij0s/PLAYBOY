"""Penalized least-squares objectives and NumPy solvers."""

from .selection import SelectionResult, select_strength
from .loss import least_squares_gradient, least_squares_loss
from .penalty import Penalty, PenaltyType, soft_thresholding
from .problem import OrdinaryLeastSquares, Problem
from .solvers import SolveResult, gradient_descent, proximal_gradient

__all__ = [
    "SelectionResult", "select_strength", "Problem", "OrdinaryLeastSquares", "Penalty", "PenaltyType", "SolveResult",
    "least_squares_loss", "least_squares_gradient", "soft_thresholding",
    "gradient_descent", "proximal_gradient",
]
