# playboy

A small NumPy implementation of penalized least squares for Optimization I.
The objective is `||X @ beta - y||² / (2n) + sum(penalties)`.

```python
from playboy import OrdinaryLeastSquares, Penalty, PenaltyType

problem = OrdinaryLeastSquares.create(X=X_train, y=y_train)
ols = problem.solve()
ridge = problem.penalize(Penalty(PenaltyType.Ridge, 0.1)).solve()
lasso = problem.penalize(Penalty(PenaltyType.LASSO, 0.1)).solve()

beta = lasso.beta
predictions = X_test @ beta
print(lasso.converged, lasso.n_steps, lasso.message)
```

`solve(beta_0=None, eta=None, epsi=1e-6, max_steps=1000)` uses gradient
descent for OLS/Ridge and proximal gradient for Lasso. The default initial
point is zero and the default step size is the reciprocal Lipschitz constant
of the smooth gradient. Supply `eta` to explore other step sizes. The stopping
criterion is an absolute gradient mapping norm, which reduces to the gradient
norm for smooth objectives. Reaching the iteration limit issues a warning
and returns a result with `converged=False`.

`loss_history` records the full penalized objective, including the initial point.
`problem.objective(beta)` evaluates that objective;
`problem.analytical_solution()` supplies an OLS or Ridge reference using
NumPy least squares. The numerical iteration itself is implemented in this package.
Standalone loss, gradient, soft-thresholding and solver functions are also
exported from `playboy`.

Ridge uses `strength * sum(beta**2)` and smoothly shrinks coefficients.
Lasso uses `strength * sum(abs(beta))` and can produce exact zeros through
soft-thresholding. Calling `.penalize(...)` returns a new problem and adds to
existing penalties, allowing Ridge and Lasso together. Custom differentiable
penalties require a value callback `term`, a `gradient` callback, and an
explicit solver step size.

Data must be finite and real. A one-dimensional design is treated as one
feature. No scaling, centering or intercept is added automatically; all
supplied coefficients are penalized. Apply any preprocessing explicitly,
using statistics fitted on the training set only.

Use `uv run python scripts/main.py` to try the scalar regression example.

## Selecting lambda

`select_strength` fits each candidate on training data and selects the one
with the lowest **unpenalized validation MSE**:

```python
from playboy import PenaltyType, Problem, select_strength

training = Problem.create(X_train, y_train)
selection = select_strength(
    training,
    X_validation,
    y_validation,
    penalty_type=PenaltyType.Ridge,
    strengths=[0.0, 0.001, 0.01, 0.1, 1.0],
)
print(selection.strength, selection.fit.beta)
```

Candidate strengths are still specified explicitly: validation selects among
them rather than solving for an unrestricted lambda. Include zero as an
unpenalized baseline and expand the grid if the optimum lies at its edge.
For a small, well-specified scalar regression problem, selecting zero or a
very small penalty is entirely reasonable. A manually chosen lambda also
remains useful for studying shrinkage and coefficient paths.

The selected coefficients remain fitted on training data only, matching the
project guidelines. Validation data chooses lambda; the test set estimates
final prediction error. Do not adjust the grid after inspecting test scores.
Cross-validation on training data is another way to choose lambda.

`scripts/main.py` demonstrates a reproducible, disjoint 60/20/20 split of
independent simulated observations, with separate selection for Ridge and
Lasso. Provided train/validation/test CSV files should retain their existing
split. Random splitting is appropriate for the independent observations in
this example; time-ordered or grouped observations require a suitable split.

## Plots

Run `uv run python scripts/plots.py` to generate Ridge and Lasso coefficient
paths, validation error curves, and Lasso support recovery. Figures and path
CSV files are saved in `output/plots/`; its README describes the reproducible
simulation, preprocessing and axis conventions. PNG files are suitable for
preview, and PDF files preserve vector quality for a report or presentation.

## Tests

Run `uv run --locked --group test pytest -v` locally. GitHub Actions runs the
same command on pushes and pull requests. pytest and scikit-learn are in the
`test` dependency group.

The closed-form tests use the mean fit from the lecture notes, the orthonormal
Lasso example from Series 2, the three Ridge updates from TD5, and the total
variation design from Series 6. The total variation test uses a two-plateau
signal with a hand-computable optimum.

Let RSS denote `sum((y - X @ beta)**2)` and `n` the number of training samples.

| Estimator | scikit-learn objective | Matching setting |
| --- | --- | --- |
| [LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html) | RSS | Scaling by `1/(2*n)` leaves the minimizer unchanged |
| [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) | RSS + `alpha * sum(beta**2)` | `alpha = 2*n*lambda` |
| [Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html) | RSS / `(2*n)` + `alpha * sum(abs(beta))` | `alpha = lambda` |

The reference fits use `fit_intercept=False`, matching the solver's explicit
design matrix convention.
