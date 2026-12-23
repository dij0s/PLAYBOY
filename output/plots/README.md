# Regularization figures

Regenerate from the project root with:

```sh
uv run python scripts/plots.py
```

All figures are exported as 220 dpi PNG previews and vector PDFs, using
Matplotlib's plain DejaVu Sans font. CSV files contain the numerical paths.

- `lasso_paths`: coefficient shrinkage and exact zeros, with a near-zero inset.
- `ridge_paths`: smooth coefficient shrinkage on the same dataset and grid.
- `validation_error`: unpenalized training and validation MSE, selected weights,
  and the OLS validation baseline.
- `lasso_support`: counts of retained signal and noise features. Support uses
  exact nonzero coefficients from soft-thresholding; the steps connect the
  sampled grid values, rather than locating exact transition points.

Simulation: seed 2026; 360 independent observations; 25 independent Gaussian
features; five true coefficients [3, -2, 1.5, -1, 2]; noise standard deviation 2.
The shuffled split contains 180 training, 90 validation and 90 test samples.
This illustrative split is independent of the scalar example in `main.py`.

Features are centered and scaled with training statistics, and responses are
centered with the training mean. The plots show coefficients in standardized
feature units, so the corresponding true slopes equal the original slopes
multiplied by the training feature standard deviations. The intercept is
handled by centering and is not penalized.

Each method searches zero plus 140 logarithmically spaced positive weights.
The upper endpoint is 1.1 times the training Lasso zero-solution threshold,
`max(abs(X.T @ y)) / n`. Ridge uses that same grid for comparison. Zero is
shown using a short linear segment before the logarithmic region; it is not
replaced by an arbitrary positive number.

All fits must converge at gradient mapping tolerance 1e-8. Validation alone
selects lambda; test data is used only for the final scores printed by the
script. These are simulated illustrations, not results on the course datasets.
