"""Generate reproducible regularization figures: uv run python scripts/plots.py."""

from pathlib import Path
from matplotlib.figure import Figure

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from playboy import PenaltyType, Problem, SelectionResult, select_strength
from playboy._typing import FloatArray
from playboy.plotting import STYLE, plot_paths, plot_support, plot_validation, save_figure


def main() -> None:
    """Simulate sparse regression, select penalties, and save figures and data."""
    output: Path = Path(__file__).resolve().parents[1] / "output" / "plots"
    rng: np.random.Generator = np.random.default_rng(2026)
    n: int = 360
    p: int = 25
    beta_true: FloatArray = np.zeros(p)
    beta_true[:5] = [3.0, -2.0, 1.5, -1.0, 2.0]
    X: FloatArray = rng.normal(size=(n, p))
    y: FloatArray = X @ beta_true + rng.normal(scale=2.0, size=n)
    order: NDArray[np.int64] = rng.permutation(n)
    train: NDArray[np.int64] = order[:180]
    validation: NDArray[np.int64] = order[180:270]
    test: NDArray[np.int64] = order[270:]

    # Fit preprocessing exclusively on training data; reuse it unchanged elsewhere.
    mean: FloatArray = X[train].mean(axis=0)
    scale: FloatArray = X[train].std(axis=0)
    response_mean: float = float(y[train].mean())
    X_scaled: FloatArray = (X - mean) / scale
    y_centered: FloatArray = y - response_mean
    problem: Problem = Problem.create(X_scaled[train], y_centered[train])
    lambda_max: float = float(np.max(np.abs(problem.X.T @ problem.y)) / train.size)
    strengths: FloatArray = np.concatenate(([0.0], np.geomspace(1e-4, 1.1 * lambda_max, 140)))
    selections: dict[str, SelectionResult] = {}
    name: str
    family: PenaltyType

    for name, family in (("Ridge", PenaltyType.Ridge), ("Lasso", PenaltyType.LASSO)):
        selections[name] = select_strength(
            problem, X_scaled[validation], y_centered[validation],
            penalty_type=family, strengths=strengths, epsi=1e-8, max_steps=5000,
        )

    output.mkdir(parents=True, exist_ok=True)

    figure: Figure

    with plt.rc_context(STYLE):
        for name in selections:
            figure = plot_paths(selections[name], beta_true * scale,
                                title=f"{name} coefficient paths")
            save_figure(figure, output, f"{name.lower()}_paths")
            plt.close(figure)

        figure = plot_validation(selections, problem.X, problem.y)
        save_figure(figure, output, "validation_error")
        plt.close(figure)

        figure = plot_support(selections["Lasso"], beta_true)
        save_figure(figure, output, "lasso_support")
        plt.close(figure)

    # Store numerical values alongside figures for later analysis.
    selection: SelectionResult

    for name, selection in selections.items():
        coefficients: FloatArray = np.stack([fit.beta for fit in selection.fits])
        table: FloatArray = np.column_stack((strengths, selection.validation_errors, coefficients))
        np.savetxt(output / f"{name.lower()}_path.csv", table, delimiter=",",
                   header="lambda,validation_mse," + ",".join(f"beta_{j+1}" for j in range(p)),
                   comments="")
        test_mse: float = float(np.mean((X_scaled[test] @ selection.fit.beta - y_centered[test]) ** 2))
        print(f"{name}: selected lambda={selection.strength:.5g}, test MSE={test_mse:.4f}")

    print(f"Figures saved to {output}")


if __name__ == "__main__":
    main()
