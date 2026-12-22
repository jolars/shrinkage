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
across three repetitions. Each repetition contributes the first CV call that
reaches the common accuracy target. A timing appears when all three repetitions
reach the target. Speedup divides the one-worker median by the eight-worker
median.

<!-- benchmark-results:start -->

  | Dataset  | Package      | 1 worker (ms)              | 8 workers (ms)             | Speedup |
  | -------- | ------------ | -------------------------: | -------------------------: | ------: |
  | BRCA1    | Shrinkage    | 4883.26 [4826.41, 4895.85] | 3352.04 [3341.66, 3365.57] |   1.46x |
  | BRCA1    | scikit-learn | 6554.27 [6534.45, 6563.29] | 4819.86 [4808.00, 4825.51] |   1.36x |
  | BRCA1    | Celer        | 2300.53 [2299.44, 2312.70] | 2619.03 [2595.40, 2629.33] |   0.88x |
  | AqSolDB  | Shrinkage    |       88.17 [87.79, 88.26] |       42.76 [42.25, 43.53] |   2.06x |
  | AqSolDB  | scikit-learn |       37.12 [36.99, 37.35] |       48.87 [48.86, 49.05] |   0.76x |
  | AqSolDB  | Celer        |              Target missed |              Target missed |       — |
  | Rhee2006 | Shrinkage    |    353.84 [353.50, 354.26] |    113.12 [113.05, 113.52] |   3.13x |
  | Rhee2006 | scikit-learn |       97.19 [97.09, 98.60] |       58.96 [58.51, 59.12] |   1.65x |
  | Rhee2006 | Celer        |    340.87 [337.55, 344.69] |    391.65 [386.90, 392.24] |   0.87x |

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

Metewand runs a fresh CV call at each tolerance in a decreasing sequence. A
separate evaluator recomputes held-out scores and checks the coefficients from
that call. The accuracy target is a duality gap of at most `1e-6` times the
null-model loss `||y||² / (2n)` on the rows used to fit each model. All 500
training-fold fits and every full-data fit must meet that target.

Data and grid preparation, warm-up, result serialization, and independent
evaluation run outside the implementation timer. BLAS uses one thread at both
worker counts. The downloadable results retain individual runs at every
attempted tolerance and show whether each repetition reached the accuracy
target, exhausted the tolerance sequence, or reached the one-minute profile
budget.
