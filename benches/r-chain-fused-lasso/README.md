# Gaussian chain fused lasso in R

Run the benchmark from the repository root with R 4.4 or later. These commands
install the packages in a project-local R library. `task r:install` builds
Shrinkage with the published Rust core in its R package lockfile.

```sh
mkdir -p .build/r-chain-fused-lasso/library
export R_LIBS_USER="$PWD/.build/r-chain-fused-lasso/library"
devenv shell -- Rscript -e 'install.packages(c("genlasso", "penalized"), repos = "https://cloud.r-project.org")'
devenv shell -- task r:install
devenv shell -- task r:bench:chain -- .build/r-chain-fused-lasso/results.csv
```

The benchmark uses a seeded, dense 1,024 by 64 design with full column rank,
correlated neighboring predictors, and a centered Gaussian response generated
from piecewise constant coefficients. All fits use one thread, unit edge
weights, and no intercept. They receive the same input columns with solver
standardization disabled. The objective is

$$
  \frac{\lVert y - X\beta\rVert_2^2}{2n} + \lambda_1 \sum_{j=1}^p |\beta_j|
  + \lambda_2 \sum_{j=1}^{p-1} |\beta_{j+1} - \beta_j|.
$$

Shrinkage uses hybrid coordinate descent with `l1 = 0.15` and `fusion = 0.35`.
For genlasso, the solver uses a summed squared loss, so the benchmark requests
`lambda = n * fusion` and `gamma = l1 / fusion`. It builds the exact path
through the requested lambda and checks coverage before extracting the
coefficients there. [genlasso
reference](https://search.r-project.org/CRAN/refmans/genlasso/html/fusedlasso.html)

The single-fit candidate uses `penalized::penalized(fusedl = TRUE)` with
`lambda1 = n * l1` and `lambda2 = n * fusion`. It receives the same inputs and
must meet the same accuracy target. [penalized
reference](https://search.r-project.org/CRAN/refmans/penalized/html/penalized.html)

Each solver warms up once before five timed fits in alternating order. The timer
includes the fit call, solver setup, and genlasso path construction. Data
generation, coefficient extraction, and accuracy checks happen outside the
timer.

The benchmark recomputes the primal objective from each returned coefficient
vector. It obtains a dual bound by scaling the residuals so that the absolute
sum of their normalized predictor correlations over each contiguous interval
falls within the penalty on that interval's indicator vector. This constraint
allows `l1` per predictor in the interval and `fusion` per boundary edge. The
interval bounds ensure dual feasibility because positive and negative
coefficient level sets decompose into contiguous intervals. The relative duality
gap divides the difference between the primal objective and dual bound by the
objective at zero coefficients. Every fit must reach a relative gap of at most
`1e-6`.

The CSV records the R and package versions, elapsed times in seconds, accuracy
metrics, and the number of computed genlasso path knots.
