# Shrinkage for Python <img src="https://raw.githubusercontent.com/jolars/shrinkage/refs/heads/main/assets/logo.png" align="right" width="160" alt="A shrink ray reducing beta coefficients" />

[![CI](https://github.com/jolars/shrinkage/actions/workflows/ci.yml/badge.svg)](https://github.com/jolars/shrinkage/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/shrinkage.svg)](https://pypi.org/project/shrinkage/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.23613100-blue)](https://doi.org/10.5281/zenodo.23613100)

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

Cross-validation fits folds concurrently, and large designs use parallel feature
normalization. Set `n_threads` on `Lasso`, `PenalizedRegressor`, or a solver
configuration to set the budget. For example, `Lasso(0.1, n_threads=1)` fits
serially. With `n_threads=None`, Shrinkage reads `SHRINKAGE_NUM_THREADS` if set
and otherwise uses half the available CPUs, rounded down, with a minimum of one
and a maximum of eight. CPU availability and a positive `OMP_THREAD_LIMIT` cap
explicit requests and apply before the default is calculated. Set `n_threads=1`
when running many fits in parallel workers to avoid competing for the same CPUs.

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

For Gaussian models, `GraphFusedLasso` penalizes differences between pairs of
coefficients, `HypergraphTotalVariation` penalizes the range within each
hyperedge, and `GroupLinf` penalizes the largest coefficient magnitude in each
group, including overlapping groups. Use either `HybridCoordinateDescent` or
`ProximalGradient` with `Problem.fit_with`. Supply zero-based feature indices
and optional weights for edges, hyperedges, or groups. Use
`normalization="none"` to apply the penalty to original-scale coefficients.

## Regularization paths

Every Python penalty supports explicit and automatic paths for its supported
losses. Use `Problem` with either `HybridCoordinateDescent` or
`ProximalGradient`.

  | Penalty                                                    | Path losses           |
  | ---------------------------------------------------------- | --------------------- |
  | `ClusteredLasso`, `ChainFusedLasso`, `Slope`               | Gaussian and binomial |
  | `GraphFusedLasso`, `HypergraphTotalVariation`, `GroupLinf` | Gaussian              |

Generate a decreasing path from a penalty and the fitted null model:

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
corresponds to one fitted model. Automatic structured paths scale the penalty
strengths and keep the graph, hyperedges, or groups and their weights fixed.
Supply `PathOptions(lambda_start=...)` when the null gradient has a component in
an unpenalized direction and there is no finite strength for the all-zero
solution.

Use an explicit path when you already have a grid of L1 and fusion strengths.
The same grid works with `Gaussian` or `Binomial` and with either
`HybridCoordinateDescent` or `ProximalGradient`.

```python
from shrinkage import StoppingCriterion, WorkingSetPolicy

penalties = [
    ClusteredLasso(l1=0.1, fusion=0.05),
    ClusteredLasso(l1=0.05, fusion=0.02),
    ClusteredLasso(l1=0.025, fusion=0.02),
]
solver = HybridCoordinateDescent(
    stopping=StoppingCriterion.duality_gap(1e-6),
    working_set_policy=WorkingSetPolicy.ever_active(),
)
path = problem.fit_path_with(solver, penalties)
for penalty, fit in zip(path.penalties, path.fits, strict=True):
    print(penalty, fit.termination, fit.duality_gap, fit.stopping_threshold)
```

The solver fits the sequence in the supplied order and starts each point from
the previous fit, including points that reached their iteration limit. The
duality-gap threshold is the requested relative tolerance times the loss at zero
coefficients with the intercept optimized when fitted. Inspect each point's
`screening_diagnostics` and `working_set_diagnostics` for the work performed
under that penalty.

For the dedicated Gaussian `Lasso` solver, call
`Lasso(0.1).fit_path(X, y, [0.2, 0.1, 0.05])` or
`Lasso(0.1).fit_regularization_path(X, y, PathOptions(nlambda=20))`. The fitted
strengths are in `path.lambdas`, and `path.fits` gives one `LassoFit` per
strength. `PenalizedRegressor` offers the same path method names for structured
Gaussian models, with `fit_path` taking a sequence of complete penalties.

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
complete penalty in `cv.refit_path.penalties`. On `Lasso` and
`PenalizedRegressor`, call `cross_validate_path(X, y, candidates, cv=...)` or
`cross_validate_regularization_path(X, y, options, cv=...)`. The returned
`cv.fit` is the selected full-data fit.

## Training and prediction input

Use a two-dimensional design `X` with shape `(n_samples, n_features)` and a
one-dimensional NumPy response `y` with shape `(n_samples,)`. In-memory fitting
requires finite, aligned, native-endian `float64` data. `PenalizedRegressor`
converts dense numeric array-like input to this dtype.

You can pass dense arrays in either C or Fortran order. Fitting automatically
packs columns together for coordinate descent and for proximal gradient with
screening or working sets. When both are disabled and observations outnumber
features, proximal gradient keeps C-contiguous inputs in row order.

Pass a SciPy CSC or CSR matrix or array for sparse designs. Convert other SciPy
formats with `X.tocsc()` and call `sum_duplicates()` and `sort_indices()` if
needed. Indices must be sorted and unique within each column of a CSC design or
row of a CSR design. Index and pointer arrays must use aligned, native-endian
`int32` or `int64` storage.

`Lasso`, `PenalizedRegressor`, and `Problem` accept sparse designs for fitting
and prediction. The same sparse formats work for explicit paths, automatic
paths, and native cross-validation. Preprocessing and fold selection preserve
sparse storage. SciPy is only needed to supply SciPy inputs.

The native API copies in-memory input buffers into Rust-owned storage when
fitting or predicting. Keep the buffers unchanged until the call returns. A CSC
snapshot copies the stored values, row indices, and column pointers. For CSR
input, Rust reads the buffers in chunks and writes directly into CSC storage.

### File-backed NumPy arrays

Open a packed file with `numpy.memmap` or map a `.npy` file with `numpy.load`.
Use `Problem` with `ProximalGradient` for single fits, explicit and automatic
paths, and cross-validation. For mapped input, `PenalizedRegressor` selects this
solver by default.

```python
import numpy as np
from shrinkage import ClusteredLasso, Gaussian, Problem, ProximalGradient

X = np.load("design.npy", mmap_mode="r")
y = np.load("response.npy")
problem = Problem(X, Gaussian(y), ClusteredLasso(0.03, 0.02))
fit = problem.fit_with(ProximalGradient())
prediction = fit.predict(X)
cv = problem.cross_validate_regularization_path_with(ProximalGradient())
```

Use a two-dimensional mapping in C or Fortran order with `float32`, `float64`,
or signed or unsigned 8-, 16-, 32-, or 64-bit integers. Shrinkage converts each
block to `float64` in place. It treats all integers as data and rejects any
64-bit value that cannot be represented exactly as a double. Both byte orders
and nonzero file offsets are supported. Shrinkage reopens the file by name.
Flush pending writes and keep the file and mapping unchanged until the call
returns. Views, including slices and transposes, and copy-on-write mappings are
unsupported.

Cross-validation runs up to `n_threads` folds concurrently. Each path and the
final refit run serially. The file buffer uses at most 256 KiB. Each parallel
fold has its own file buffer and up to 256 KiB of row-selection scratch space.
Use `n_threads=1` to minimize memory use. Each fold estimates preprocessing and
automatic penalty strengths from its training rows. Observation vectors, row
indices and fitted paths stay in memory. Coordinate descent requires in-memory
training data. Prediction accepts a mapping with any fitted model or path and
reads the file once per point.

## Citation

If you use Shrinkage in your research, please cite the release you used. Select
that release in the [Zenodo archive](https://doi.org/10.5281/zenodo.23613100)
and export its citation.

## Contributing

To build the buffered branch before the next LazyMatrix release, check out the
`buffered-matrix` branch of LazyMatrix beside Shrinkage. Add the following
top-level setting to `.cargo/config.toml` in the Shrinkage repository root and
run `devenv shell -- task python:check` there. Keep this override local.

```toml
paths = ["../lazymatrix"]
```

See the [contribution
guide](https://github.com/jolars/shrinkage/blob/main/CONTRIBUTING.md) for setup
and checks.

## License

Shrinkage is licensed under the [MIT
license](https://github.com/jolars/shrinkage/blob/main/LICENSE).
