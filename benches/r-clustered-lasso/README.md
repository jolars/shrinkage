# Gaussian clustered lasso in R

Run the benchmark from the repository root with R 4.4 or later. These commands
install the packages in a project-local R library. `task r:install` builds
Shrinkage with the published Rust core in its R package lockfile.

```sh
mkdir -p .build/r-clustered-lasso/library
export R_LIBS_USER="$PWD/.build/r-clustered-lasso/library"
devenv shell -- Rscript -e 'install.packages("genlasso", repos = "https://cloud.r-project.org")'
devenv shell -- task r:install
devenv shell -- task r:bench:clustered -- .build/r-clustered-lasso/results.csv
```

The benchmark uses two seeded, dense, full-column-rank Gaussian designs with 256
rows and 12 predictors, and 512 rows and 24 predictors. The centered responses
come from coefficients with repeating positive, zero, and negative levels and
additive Gaussian noise. Both packages fit without an intercept or
standardization and run on one thread. The objective is

$$
  \frac{\lVert y - X\beta\rVert_2^2}{2n} + \lambda_1 \sum_{j=1}^p |\beta_j|
  + \lambda_2 \sum_{i<j} |\beta_i - \beta_j|.
$$

Shrinkage uses hybrid coordinate descent with `l1 = 0.15` and
`fusion = 0.45 / p`. For genlasso, the solver uses a summed squared loss, so the
benchmark requests `lambda = n * fusion` and `gamma = l1 / fusion`. It passes a
sparse complete graph incidence matrix to `genlasso::fusedlasso()`, with one row
for each unordered pair of predictors. The two designs have 66 and 276 edges,
respectively. [genlasso
reference](https://search.r-project.org/CRAN/refmans/genlasso/html/fusedlasso.html)

Each package warms up once before five timed fits per design, with the order
alternating between repetitions. The timer includes solver setup, including
construction of the incidence matrix and the exact genlasso path through the
requested lambda. Data generation, path coverage checks, coefficient extraction,
and accuracy checks happen outside the timer.

The benchmark recomputes the primal objective from the signed coefficients. It
scales the residuals to obtain a dual bound. For any subset of `k` predictors,
the absolute sum of their inner products with the scaled residuals, divided by
`n`, must stay within `l1 * k + fusion * k * (p - k)`. The capacity depends only
on the subset size, so checking the `k` largest and `k` smallest inner products
covers all subsets of that size. The relative duality gap divides the difference
between the primal objective and dual bound by the objective at zero
coefficients. Every fit must reach a relative gap of at most `1e-6`.

The CSV records the R and package versions, elapsed times in seconds, accuracy
metrics, and the number of computed genlasso path knots.
