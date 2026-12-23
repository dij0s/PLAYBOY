"""Clean Matplotlib figures for regularization experiments."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from numpy.typing import NDArray
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from ._typing import FloatArray
from .selection import SelectionResult


COLORS: tuple[str, ...] = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#8C651A")
STYLE: dict[str, object] = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "normal",
    "axes.titlepad": 14,
    "axes.labelsize": 11,
    "axes.labelpad": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#B0B6BD",
    "axes.labelcolor": "#303841",
    "text.color": "#303841",
    "xtick.color": "#59636E",
    "ytick.color": "#59636E",
    "grid.color": "#E5E9ED",
    "grid.linewidth": 0.7,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
}


def save_figure(figure: Figure, directory: Path, name: str) -> None:
    """Save a figure as a 220 dpi PNG and a vector PDF.

    Parameters
    ----------
    figure : Figure
        Completed Matplotlib figure.
    directory : Path
        Output directory, created if needed.
    name : str
        Filename stem without an extension.
    """
    directory.mkdir(parents=True, exist_ok=True)

    extension: str

    for extension in ("png", "pdf"):
        figure.savefig(directory / f"{name}.{extension}", dpi=220, bbox_inches="tight")


def _regularization_axis(ax: Axes, strengths: FloatArray) -> None:
    """Use a logarithmic axis with an explicit zero-strength baseline."""
    positive: FloatArray = strengths[strengths > 0]

    if positive.size == 0:
        raise ValueError("Plotting paths requires at least one positive strength.")

    ax.set_xscale("symlog", linthresh=float(positive.min()), linscale=0.5)
    ax.set_xlim(0, float(strengths.max()))
    ax.set_xlabel("Regularization strength λ")
    ax.grid(axis="y")
    ax.set_axisbelow(True)


def plot_paths(
    selection: SelectionResult,
    beta_true: FloatArray,
    *,
    title: str,
) -> Figure:
    """Plot training coefficient paths and mark the validation-selected weight.

    Parameters
    ----------
    selection : SelectionResult
        Ordered regularization search results.
    beta_true : ndarray, shape (p,)
        Known simulation coefficients; zero entries identify noise features.
    title : str
        Figure title.

    Returns
    -------
    Figure
        Coefficient paths with an inset view around zero.
    """
    paths: FloatArray = np.stack([fit.beta for fit in selection.fits])

    if beta_true.shape != (paths.shape[1],):
        raise ValueError("beta_true must match the fitted feature count.")

    figure: Figure
    ax: Axes
    figure, ax = plt.subplots(figsize=(10, 5.8), layout="constrained")
    inset: Axes = ax.inset_axes([0.06, 0.08, 0.38, 0.27])
    index: int
    active_count: int = 0

    for index in range(paths.shape[1]):
        active: bool = bool(beta_true[index] != 0)
        color: str = COLORS[active_count % len(COLORS)] if active else "#B4BBC3"
        label: str | None = None

        if active:
            label = f"β{index + 1}  ·  true value {beta_true[index]:.2f}"
            active_count += 1
        elif index == int(np.flatnonzero(beta_true == 0)[0]):
            label = "Noise features · true value 0"

        ax.plot(selection.strengths, paths[:, index], color=color,
                linewidth=2 if active else 0.9, alpha=1 if active else 0.65,
                label=label, zorder=3 if active else 2)
        inset.plot(selection.strengths, paths[:, index], color=color,
                   linewidth=1 if active else 0.7, alpha=0.8)

    ax.axhline(0, color="#77818C", linewidth=0.8)
    ax.axvline(selection.strength, color="#303841", linestyle="--", linewidth=1.2,
               label=f"Validation choice · λ = {selection.strength:.3g}")
    _regularization_axis(ax, selection.strengths)
    _regularization_axis(inset, selection.strengths)
    inset.set_xlabel("")
    inset.set_ylim(-0.18, 0.18)
    inset.set_title("Near zero", fontsize=9, pad=5, loc="left")
    inset.tick_params(labelsize=7)
    inset.set_facecolor("#FAFBFC")
    ax.set(title=title, ylabel="Estimated coefficient")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)

    return figure


def plot_validation(
    selections: dict[str, SelectionResult],
    training_X: FloatArray,
    training_y: FloatArray,
) -> Figure:
    """Compare training and validation MSE for Ridge and Lasso.

    Parameters
    ----------
    selections : dict of str to SelectionResult
        Method names and their search results.
    training_X, training_y : ndarray
        Training design and response used to compute unpenalized training MSE.

    Returns
    -------
    Figure
        One panel per method, with selected minima and OLS baselines.
    """
    figure: Figure = plt.figure(figsize=(11.5, 4.8), layout="constrained")
    index: int
    name: str
    selection: SelectionResult

    for index, (name, selection) in enumerate(selections.items()):
        ax: Axes = figure.add_subplot(1, len(selections), index + 1)
        train_errors: FloatArray = np.asarray([
            np.mean((training_X @ fit.beta - training_y) ** 2)
            for fit in selection.fits
        ])
        best_error: float = float(selection.validation_errors[selection.best_index])

        ax.plot(selection.strengths, selection.validation_errors,
                color=COLORS[0], label="Validation")
        ax.plot(selection.strengths, train_errors, color=COLORS[1], label="Training")
        ax.axhline(selection.validation_errors[0], color="#8B949E",
                   linestyle=":", linewidth=1.2, label="OLS validation baseline")
        ax.axvline(selection.strength, color="#303841", linestyle="--", linewidth=1)
        ax.scatter([selection.strength], [best_error], color=COLORS[0],
                   edgecolor="white", linewidth=1.5, s=65, zorder=5)
        ax.text(0.04, 0.96, f"Selected λ = {selection.strength:.3g}\nValidation MSE = {best_error:.3f}",
                transform=ax.transAxes, va="top", fontsize=9)
        _regularization_axis(ax, selection.strengths)
        ax.set(title=name, ylabel="Mean squared error")
        ax.legend(loc="center left")

    return figure


def plot_support(selection: SelectionResult, beta_true: FloatArray) -> Figure:
    """Plot Lasso support recovery for known simulation coefficients.

    Parameters
    ----------
    selection : SelectionResult
        Lasso fits over an ordered strength grid.
    beta_true : ndarray, shape (p,)
        Ground-truth coefficients for the simulation.

    Returns
    -------
    Figure
        Counts of retained signal and noise features; exact zeros define support.
    """
    paths: FloatArray = np.stack([fit.beta for fit in selection.fits])
    signal: NDArray[np.bool_] = beta_true != 0
    figure: Figure
    ax: Axes
    figure, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    ax.step(selection.strengths, np.count_nonzero(paths[:, signal], axis=1),
            where="post", color=COLORS[0], label=f"Signal retained · {signal.sum()} possible")
    ax.step(selection.strengths, np.count_nonzero(paths[:, ~signal], axis=1),
            where="post", color=COLORS[1], label=f"Noise retained · {(~signal).sum()} possible")
    ax.axvline(selection.strength, color="#303841", linestyle="--", linewidth=1.2,
               label=f"Validation choice · λ = {selection.strength:.3g}")
    _regularization_axis(ax, selection.strengths)
    ax.set(title="Lasso selects features as well as coefficients", ylabel="Number of nonzero coefficients")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(bottom=-0.3)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0)

    return figure
