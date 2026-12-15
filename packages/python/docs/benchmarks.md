# Lasso benchmark

This comparison measures how quickly Shrinkage, scikit-learn, skglm, and Celer
reduce the lasso duality gap on four regression datasets from Datamonger.

Each marker shows the median fit time and relative duality gap of five fits at
the same iteration limit. Horizontal error bars span the middle half of the fit
times. The plots share a logarithmic gap scale, and the dashed line marks the
common accuracy target.

## Convergence by dataset

### BRCA1

::: {.component name="lasso-benchmark" props='{"dataset":"brca1"}'}

[Download the curve data](figures/lasso-curves.json) for the BRCA1 comparison.

:::

### Koussounadis2014

::: {.component name="lasso-benchmark" props='{"dataset":"koussounadis2014"}'}

[Download the curve data](figures/lasso-curves.json) for the Koussounadis2014
comparison.

:::

### AqSolDB

::: {.component name="lasso-benchmark" props='{"dataset":"aqsoldb"}'}

[Download the curve data](figures/lasso-curves.json) for the AqSolDB comparison.

:::

### Rhee2006

::: {.component name="lasso-benchmark" props='{"dataset":"rhee2006"}'}

[Download the curve data](figures/lasso-curves.json) for the Rhee2006
comparison.

:::

## Datasets and objective

  | Dataset                                                     | Observations | Features |
  | ----------------------------------------------------------- | -----------: | -------: |
  | [BRCA1](https://doi.org/10.5281/zenodo.23418110)            |          536 |   17,322 |
  | [Koussounadis2014](https://doi.org/10.5281/zenodo.23468640) |          101 |   34,694 |
  | [AqSolDB](https://doi.org/10.7910/DVN/OVHAW8)               |        9,982 |       17 |
  | [Rhee2006](https://doi.org/10.5281/zenodo.23398467)         |          842 |      361 |

The benchmark uses version 1 of each dataset from Datamonger registry 1.14.0. It
uses the registered regression task's response and feature columns, which
exclude identifiers and other metadata. Before fitting, it centers the response
and standardizes each nonconstant feature by its population standard deviation.
All methods receive the same dense, Fortran-contiguous `float64` design.

Each method minimizes the same objective with the intercept disabled.

$$
  \frac{1}{2n}\lVert y - X\beta\rVert_2^2 + \alpha\lVert\beta\rVert_1,
  \qquad
  \alpha = 0.1\,\frac{\lVert X^T y\rVert_\infty}{n}.
$$

An independent NumPy evaluator recomputes the objective, a feasible dual bound,
and the KKT violation from the returned coefficients. The common target is a
duality gap of at most `1e-8` times the null-model loss `||y||² / (2n)`. The
measurement stops when the fit meets that target or the profile exhausts its
budget. Celer uses `tol=0` so its positive outer gap tolerance does not end the
profile early. Its working-set subproblems retain their adaptive inner
tolerance.

## Timing

Each fit starts from zero coefficients. Metewand doubles the iteration limit
from 1 up to 16,384. Shrinkage's budget counts coordinate sweeps over its active
working set. scikit-learn's counts full coordinate sweeps with cyclic selection.
skglm and Celer count working-set subproblems and may use up to 50,000 inner
sweeps per subproblem. See the [scikit-learn
API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html),
[skglm API](https://contrib.scikit-learn.org/skglm/generated/skglm.Lasso.html),
and [Celer API](https://mathurinm.github.io/celer/generated/celer.Lasso.html).

Fit times cover model construction, input validation and any copies made by the
solver, and numerical fitting. Dataset preparation, reading the shared arrays,
imports, coefficient serialization, and accuracy checks occur outside the fit
timer. All methods use one thread. Worker reuse and a discarded warm-up place
skglm's Numba compilation outside the measured fits.

Metewand censors profiles after 11 times the fastest verified pilot on the same
dataset, up to one minute. The limit applies to cumulative executor wall time
across fits in each repetition. The plots show each fit's time. All five
scikit-learn profiles on BRCA1 reached the time limit. The other 75 profiles
reached the gap target.

The [curve data](figures/lasso-curves.json) contains the plotted summary values.
The [retained Metewand export](figures/lasso.json) records individual timings
and accuracy metrics, effective settings, dataset hashes, and software versions.
Documentation builds use the saved results. To reproduce the comparison from the
repository root, run:

```sh
devenv shell -- task python:bench
```
