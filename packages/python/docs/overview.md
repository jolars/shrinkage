# Shrinkage for Python

Shrinkage fits regression models with penalties that shrink coefficients, select
features, or encourage structure. It supports linear and logistic regression
with NumPy arrays, with the numerical work handled by Rust. Start with `Lasso`
for linear regression with feature selection, or combine losses, penalties, and
solvers to build other models.

See the [Python API reference](https://shrinkage.cc/packages/python/) for
classes and methods, and the [documentation](https://shrinkage.cc/) for model
guides and examples.

## Installation

Install [shrinkage](https://pypi.org/project/shrinkage/) from PyPI:

```sh
pip install shrinkage
```

Python 3.11 or newer is required. NumPy 2.0 or newer is installed automatically.
Wheels are available for Linux and Windows x86-64 and for macOS Intel and Apple
Silicon.

## Usage

Fit a lasso model and predict from a matrix whose rows are observations and
columns are features:

```python
import numpy as np
from shrinkage import Lasso

X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 1.0], [3.0, 2.0]])
y = np.array([1.0, 3.0, 5.0, 7.0])

fit = Lasso(0.1).fit(X, y)

print(fit.coefficients)
print(fit.intercept)
print(fit.predict(X))
```

By default, `Lasso` standardizes features and fits an intercept without
penalizing it. Returned coefficients and the intercept use the original input
scale. Check `fit.termination` to see whether the solver converged or reached
its iteration limit.

## Composable regression

Use `PenalizedRegressor` to configure the penalty and solver before passing
training data to `fit(X, y)`.

```python
from shrinkage import ClusteredLasso, PenalizedRegressor, ProximalGradient

model = PenalizedRegressor(
    penalty=ClusteredLasso(l1=0.1, fusion=0.05),
    solver=ProximalGradient(),
)
model.fit(X, y)
print(model.coef_)
print(model.predict(X))
```

The default solver is `HybridCoordinateDescent()`. Check `model.termination_`
for the convergence status.

If you use scikit-learn, you can fit preprocessing and tune penalty parameters
together.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

pipeline = Pipeline(
    [
        ("scale", StandardScaler()),
        ("model", PenalizedRegressor(penalty=model.penalty, normalization="none")),
    ]
)
search = GridSearchCV(pipeline, {"model__penalty__fusion": [0.01, 0.1]}, cv=2)
search.fit(X, y)
```

The scaler learns its parameters within each training fold. Structured penalties
refer to the columns that reach the estimator after preprocessing. If a
transformer selects or reorders features, define graph edges, groups, or chain
weights for the transformed columns.

## Other models

Combine a loss, a penalty, and a solver for other models. For example, clustered
lasso encourages coefficients to be equal as well as shrinking them toward zero:

```python
from shrinkage import ClusteredLasso, Gaussian, HybridCoordinateDescent, Problem

problem = Problem(X, Gaussian(y), ClusteredLasso(l1=0.1, fusion=0.05))
fit = problem.fit_with(HybridCoordinateDescent())
predictions = fit.predict(X)
```

For logistic regression, use `Binomial(y)` with responses of zero or one.
Binomial predictions are logits; convert them to probabilities with
`np.exp(-np.logaddexp(0, -fit.predict(X)))`.

Other structured penalties include `ChainFusedLasso`, which encourages
neighboring coefficients to be equal, and `Slope`, which penalizes coefficients
by their rank in magnitude. Both work with Gaussian and binomial models. See the
[model guides](https://shrinkage.cc/modeling/) for choosing a penalty.

For single Gaussian fits, use `GraphFusedLasso` to shrink differences between
pairs of coefficients, `HypergraphTotalVariation` to penalize the coefficient
range within each hyperedge, or `GroupLinf` to penalize the largest coefficient
magnitude in each group. Supply zero-based column indices and optional weights.
Groups can overlap. This example penalizes the difference between the two
coefficients for `X` on the original scale.

```python
from shrinkage import GraphFusedLasso

penalty = GraphFusedLasso(l1=0.1, fusion=0.05, edges=[(0, 1)], weights=[2.0])
fit = Problem(X, Gaussian(y), penalty, normalization="none").fit_with(
    HybridCoordinateDescent()
)
```

`ProximalGradient` also supports these single fits. Inspect `fit.duality_gap`
for the gap when a dual certificate is available.

To stop on the duality gap, pass a stopping criterion to either solver.

```python
from shrinkage import StoppingCriterion

solver = HybridCoordinateDescent(stopping=StoppingCriterion.duality_gap(1e-6))
fit = problem.fit_with(solver)
```

The threshold is `absolute + relative * null_loss`. The null loss is the
averaged loss at zero coefficients with the intercept optimized when enabled.
With zero null loss, the threshold equals `absolute`, which defaults to zero.
The gap uses the full penalty and original loss, including for logistic IRLS.
Check `fit.termination` to see whether the gap met `fit.stopping_threshold`. A
feasible certificate can remain loose for a penalty with unpenalized directions,
such as pure total variation.

## Regularization paths

Fit a range of penalty strengths with `ClusteredLasso`, `ChainFusedLasso`, or
`Slope` to explore how the coefficients change:

```python
from shrinkage import PathOptions

path = problem.fit_regularization_path_with(
    HybridCoordinateDescent(),
    PathOptions(nlambda=20),
)
print(path.lambdas)
print(path.coefficients)
```

Paths reuse previous fits to reduce computation. Each row of `path.coefficients`
corresponds to one penalty strength. You can also supply an explicit sequence of
penalties with `problem.fit_path_with(...)`.

## Cross-validation

Select a penalty strength from held-out scores and use the selected full-data
fit for prediction. Install `shrinkage[plot]` to draw the validation curve.

```python
from shrinkage import CrossValidation

cv = problem.cross_validate_regularization_path_with(
    HybridCoordinateDescent(),
    PathOptions(nlambda=20),
    cv=CrossValidation(n_folds=5, seed=7, selection_rule="one_standard_error"),
)
predictions = cv.fit.predict(X)
ax = cv.plot()
```

The plot shows mean scores with one-standard-error bars and marks both selection
rules. Automatic paths share relative strengths across folds, with each fold
estimating its own starting strength from its training rows. Use
`cross_validate_path_with` for explicit candidates and supply them in order of
preference for simpler fits. Each plotted candidate index corresponds to the
complete penalty in `cv.refit_path.penalties`.

## Training and prediction input

Use a two-dimensional design `X` with shape `(n_samples, n_features)` and a
one-dimensional NumPy response `y` with shape `(n_samples,)`. The native fitting
methods require finite, aligned, native-endian `float64` data.
`PenalizedRegressor` converts dense numeric array-like input to this dtype.

Pass a SciPy CSC or CSR matrix or array for sparse designs. Convert other SciPy
formats with `X.tocsc()` and call `sum_duplicates()` and `sort_indices()` if
needed. Indices must be sorted and unique within each column of a CSC design or
row of a CSR design. Index and pointer arrays must use aligned, native-endian
`int32` or `int64` storage.

`Lasso`, `PenalizedRegressor`, and `Problem` accept sparse designs for fitting
and prediction. `Problem` also accepts them for explicit paths, automatic paths,
and native cross-validation with the same loss, penalty, and solver combinations
as dense designs. Preprocessing and fold selection preserve sparse storage.
SciPy is only needed to supply SciPy inputs.

The native API copies input buffers into Rust-owned storage when fitting or
predicting. Keep the buffers unchanged until the call returns. A CSC snapshot
copies the stored values, row indices, and column pointers. Rust converts a
checked CSR snapshot to CSC before using it.

## Citation

If you use Shrinkage in your research, please cite the release you used. Select
that release in the [Zenodo archive](https://doi.org/10.5281/zenodo.23613100)
and export its citation.

## Contributing

See the [contribution
guide](https://github.com/jolars/shrinkage/blob/main/CONTRIBUTING.md) for setup
and checks.

## License

Shrinkage is licensed under the [MIT
license](https://github.com/jolars/shrinkage/blob/main/LICENSE).
