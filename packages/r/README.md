<!-- Generated from README.qmd with task r:readme. -->

# Shrinkage

Fit regularized models with `shrinkage()`. Choose a loss and a penalty to fit
one model, a regularization path, or a cross-validated path. The package accepts
dense numeric matrices and sparse matrices in column-compressed (`dgCMatrix`) or
row-compressed (`dgRMatrix`) form from Matrix. It also reads file-backed numeric
and byte-encoded matrices in blocks.

## Installation

Install from GitHub with [pak](https://pak.r-lib.org/).

```r
pak::pak("jolars/shrinkage/packages/r")
```

Source builds require R 4.4 or later, a C build toolchain, and Rust and Cargo
1.84 or later. Cargo downloads locked dependencies. On Windows, install Rtools
and run `rustup target add x86_64-pc-windows-gnu`.

For a local build with the `buffered-matrix` branch of LazyMatrix, set
`SHRINKAGE_LAZYMATRIX` to its absolute checkout path. From the Shrinkage
repository root with the two checkouts side by side, run

```sh
SHRINKAGE_LAZYMATRIX="$(cd ../lazymatrix && pwd)" R CMD INSTALL packages/r
```

## Usage

`shrinkage(x, y)` fits an automatic Gaussian L1 path. Supply a complete penalty
to fit at one strength.

```r
library(shrinkage)

x <- cbind(weight = mtcars$wt, power = mtcars$hp)
fit <- shrinkage(x, mtcars$mpg, penalty = penalty_l1(0.5))
coef(fit)
predict(fit, x)
```

### File-backed designs

For Gaussian or binomial logit models, pass a `bigstatsr::FBM` or a complete
`bigmemory::big.matrix` backed by one file. Shrinkage reads floating-point and
integer data in blocks and computes in double precision. For a raw file, supply
the dimensions and storage type with `file_matrix()`. Use `type = "integer"` for
R integers written by `writeBin()` or `type = "int32"` when every signed 32-bit
value is data. Missing values and integers that cannot be represented exactly as
doubles raise an error.

```r
path <- tempfile()
writeBin(as.double(x), path)
design <- file_matrix(path, nrow(x), ncol(x))
fit <- shrinkage(design, mtcars$mpg, penalty = penalty_ridge(0.1))
predict(fit, design)
cv <- shrinkage(
  design,
  mtcars$mpg,
  penalty = path_auto(nlambda = 5),
  cv = cv_options(nfolds = 3),
  solver = "coordinate_descent"
)
unlink(path)
```

For `bigstatsr::FBM.code256`, pass the object directly to `shrinkage()` and
`predict()`. Shrinkage decodes one block at a time using the object’s current
lookup table. Only codes that occur in the matrix need finite values. Two
objects can share a backing file and use different tables.

The default solver uses proximal gradient. Cross-validation can fit up to
`n_threads` folds at once. Each fold estimates preprocessing and automatic
penalty strengths from its training rows. Proximal gradient runs each path and
the final refit serially. Use `n_threads = 1` to minimize memory use.

The file buffer uses at most 256 KiB. Each parallel fold has its own file buffer
and up to 256 KiB of row-selection scratch space. Observation vectors, row
indices and fitted paths stay in memory.

For Gaussian lasso models, use `solver = "coordinate_descent"` to update
selected columns between full optimality checks. Each active fit keeps one
scratch column of doubles in memory. Shrinkage also caches active columns on
demand, dividing a 128 MiB budget among concurrent folds. Set `cache_bytes = 0`
to disable the cache. Prefer column-major files for contiguous reads. During the
full-data refit, workers can scan separate groups of columns for optimality
checks. Each worker uses up to 256 KiB of additional buffer space. Coordinate
updates remain serial.

### Other losses and paths

Choose another loss and penalty to fit a different model.

```r
logistic <- shrinkage(
  x,
  mtcars$am,
  loss = loss_binomial(),
  penalty = penalty_clustered_lasso(l1 = 0.1, fusion = 0.05)
)
predict(logistic, x, type = "response")
```

Use `path_auto()` to vary a scalar strength while preserving the penalty shape.
Use `path_explicit()` to supply complete penalties, for example to vary the two
elastic-net strengths independently.

```r
cv <- shrinkage(
  x,
  mtcars$mpg,
  penalty = path_auto(penalty_elastic_net(l1 = 1, l2 = 0.5), nlambda = 20),
  cv = cv_options(nfolds = 5, seed = 42)
)
cv$path$penalties[[cv$selected_index]]
predict(cv, x)
```

Models fit an unpenalized intercept and standardize predictors by default.
Coefficients and predictions use the original scale. See `?shrinkage` for
supported losses, solvers, and return values.

## Benchmarks

The [Benchmarks
vignette](https://shrinkage.cc/packages/r/vignettes/benchmarks.html) compares
Shrinkage and glmnet at one regularization strength. In R, open it with
`vignette("benchmarks", package = "shrinkage")`.

The SLOPE benchmark compares Shrinkage and the SLOPE R package on three real
datasets. Open it with `vignette("slope-benchmark", package = "shrinkage")`.
