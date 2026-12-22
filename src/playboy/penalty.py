"""An optimization problem penalty."""

from enum import StrEnum, auto


class Penalty(StrEnum):
    Ridge = auto()
    LASSO = auto()
