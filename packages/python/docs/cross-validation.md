# Cross-validation

Cross-validation compares penalty strengths by fitting on training folds and
measuring prediction error on the held-out observations. Shrinkage then refits
the path on all observations. Use `result.fit` for the model selected by
cross-validation and `result.fit.predict(X_new)` for new predictions.

## Select a penalty strength

This example uses 10 shuffled folds to tune a Gaussian lasso. By default,
`Lasso` fits an intercept and standardizes features. Each training fold
estimates those preprocessing quantities from its own observations. Install
`shrinkage[plot]` to draw the validation curve.

```python
import numpy as np
from shrinkage import CrossValidation, Lasso, PathOptions

rng = np.random.default_rng(71)
X = rng.normal(size=(120, 8))
y = 0.3 + X[:, 0] - 0.5 * X[:, 2] + rng.normal(size=len(X))

model = Lasso(1.0)
result = model.cross_validate_regularization_path(
    X,
    y,
    PathOptions(nlambda=30),
    cv=CrossValidation(n_folds=10, seed=71, selection_rule="one_standard_error"),
)

print(result.penalty)
print(result.fit.predict(X[:3]))
result.plot()
```

The default selection rule, `"minimum_error"`, picks the first candidate with
the lowest mean validation loss. The `"one_standard_error"` rule picks the first
candidate within one standard error of that minimum. On an automatic path, this
gives preference to stronger penalties. Each fold computes its own starting
strength from its training observations. The folds share the same relative
strengths, and the full-data refit uses the corresponding strength on its own
path.

Use `Lasso.cross_validate_path` to test the same explicit strengths on every
fold. Supply them in preference order, typically from strongest to weakest. For
a `Problem`, use `cross_validate_regularization_path_with` or
`cross_validate_path_with` with a compatible solver. Explicit candidates can be
complete penalties, which lets you vary more than one penalty parameter. Pass
`CrossValidation(fold_ids=...)` when you already have consecutive zero-based
fold labels.

`result.fold_scores` contains one row per fold and one column per candidate.
`result.plot()` shows their means with one-standard-error bars and marks both
selection rules. `result.refit_path` contains one full-data fit for each
candidate. The default score is mean squared error for Gaussian models and log
loss for binomial models.

## 10-fold lasso benchmark

Each cell gives the median time in milliseconds and the interquartile range
across seven calls. Speedup divides the one-worker median by the eight-worker
median.

<!-- benchmark-results:start -->

  | Dataset  | Package      | 1 worker (ms)              | 8 workers (ms)             | Speedup |
  | -------- | ------------ | -------------------------: | -------------------------: | ------: |
  | BRCA1    | Shrinkage    | 4805.18 [4799.40, 4808.40] | 3369.23 [3363.30, 3380.57] |   1.43x |
  | BRCA1    | scikit-learn | 7980.09 [7774.29, 8024.90] | 4881.23 [4866.47, 4893.64] |   1.63x |
  | BRCA1    | Celer        | 2296.15 [2276.83, 2311.28] | 2552.72 [2540.52, 2555.59] |   0.90x |
  | AqSolDB  | Shrinkage    |       84.38 [84.31, 84.73] |       28.09 [27.74, 28.77] |   3.00x |
  | AqSolDB  | scikit-learn |       36.56 [36.43, 36.78] |       49.01 [48.78, 49.94] |   0.75x |
  | AqSolDB  | Celer        |              Target missed |              Target missed |       — |
  | Rhee2006 | Shrinkage    |    368.55 [368.12, 371.73] |    113.79 [112.25, 114.12] |   3.24x |
  | Rhee2006 | scikit-learn |       96.96 [96.23, 98.97] |       47.35 [46.56, 58.27] |   2.05x |
  | Rhee2006 | Celer        |    331.87 [331.73, 332.98] |    382.31 [378.59, 382.79] |   0.87x |

<!-- benchmark-results:end -->

[Download the measurements and run metadata](figures/cross-validation.json).

### What the benchmark measures

The timer covers the native Python call, including input handling, training
paths, validation scores, selection, and full-data refitting. Shrinkage returns
the ten training paths and refits the entire grid. scikit-learn and Celer return
the validation scores and refit the selected alpha. The times measure the work
each public API performs.

The comparison uses BRCA1, AqSolDB, and Rhee2006 from the [lasso
benchmark](benchmarks.md). Every method receives the same Fortran-contiguous
`float64` design and response, ten shuffled folds, and 50 log-spaced alphas. The
grid starts at the full-data zero-model threshold `max(abs(X.T @ y)) / n` and
goes down to 10% on BRCA1 and 1% on the other datasets. The benchmark centers
the response and standardizes the features once before timing. Fitting uses a
fixed zero intercept and no additional normalization.

The target is a duality gap of at most `1e-6` times the null-model loss
`||y||² / (2n)` on the rows used to fit each model. An independent NumPy
calculation checks all 50 fits in each of the ten folds and every returned
full-data fit. The runner tightens solver tolerances as needed before collecting
times. Dataset preparation, one warm-up per case, and accuracy checks are
outside the timer. BLAS uses one thread in both worker configurations.
