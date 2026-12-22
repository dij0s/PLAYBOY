from playboy.helpers.data import generate_data  # pyright: ignore[reportUnknownVariableType]
from playboy.penalty import Penalty
from playboy.problem import OrdinaryLeastSquares, Problem

# instantiate problem
# from generated data
y, X = generate_data(  # pyright: ignore[reportUnknownVariableType]
    n=50,
    alpha=2.0,
    sigma=1.0,
)
problem: Problem = (
    OrdinaryLeastSquares  # pyright: ignore[reportUnknownMemberType]
        .create(X=X, y=y)  # pyright: ignore[reportUnknownArgumentType]
        .add(Penalty.Ridge)
)
