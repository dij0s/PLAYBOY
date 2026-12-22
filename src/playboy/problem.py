"""An optimization problem definition."""

from abc import abstractmethod
from dataclasses import dataclass
from typing import override

import numpy as np

from .penalty import Penalty


@dataclass(kw_only=True)
class Problem:
    X: np.ndarray  # pyright: ignore[reportUnknownMemberType]
    y: np.ndarray  # pyright: ignore[reportUnknownMemberType]

    penalties: list[Penalty] | None = None

    @override
    def __repr__(self) -> str:
        penalties: str = (
            f"penalties {[p.name for p in self.penalties]}"
            if self.penalties
            else "no penalties"
        )
        return (
            f"{type(self).__name__} problem, "
            f"X {self.X.shape}, "  # pyright: ignore[reportUnknownMemberType]
            f"y {self.y.shape}, "  # pyright: ignore[reportUnknownMemberType]
            f"{penalties}"
        )

    @classmethod
    def create(cls, X: np.ndarray, y: np.ndarray) -> Problem:  # pyright: ignore[reportUnknownMemberType, reportUnknownParameterType]
        # TODO: standardize data, blablabla
        return cls(X=X, y=y)  # pyright: ignore[reportUnknownArgumentType]

    def add(self, penalty: Penalty) -> Problem:
        return type(self)(
            X=self.X,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            y=self.y,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
            penalties=(self.penalties or []) + [penalty])

    @abstractmethod
    def solve(self) -> np.ndarray:  # pyright: ignore[reportUnknownMemberType, reportInvalidAbstractMethod, reportUnknownParameterType]
        pass

class OrdinaryLeastSquares(Problem):
    X: np.ndarray  # pyright: ignore[reportUnknownMemberType]
    y: np.ndarray  # pyright: ignore[reportUnknownMemberType]

    penalties: list[Penalty] | None = None

    @override
    def solve(self) -> np.ndarray:  # pyright: ignore[reportUnknownMemberType, reportUnknownParameterType]
        print("Solving OLS problem.")
