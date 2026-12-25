#' Fit a regularized model
#'
#' @param x Finite numeric matrix or a sparse `dgCMatrix` or `dgRMatrix`
#'   from Matrix, or a file-backed design (see [file_matrix()]). Rows are
#'   observations and columns are features.
#' @param y Finite numeric response vector with one value per observation.
#'   Binomial responses must be in `[0, 1]`. For multivariate Gaussian loss,
#'   supply a numeric matrix with one response per column.
#' @param loss A loss specification. See [loss_gaussian()].
#' @param penalty A complete penalty or a path specification. See [penalty_l1()]
#'   and [path_auto()].
#' @param cv Optional cross-validation specification from [cv_options()].
#' @param solver A solver name. The default chooses a compatible solver for the
#'   loss, penalty, and fitting operation.
#' @param intercept Fit an unpenalized intercept.
#' @param normalization Training-column normalization. By default, scale by
#'   population standard deviations and center when fitting an intercept.
#' @param tolerance Positive convergence tolerance. The default and criterion
#'   depend on the solver.
#' @param max_iterations Positive iteration limit.
#' @param n_threads Maximum number of fitting threads. Use 1 for serial fitting.
#'   A positive integer overrides `SHRINKAGE_NUM_THREADS`. With neither set,
#'   the default uses half the available CPUs, rounded down, with a minimum
#'   of one and a maximum of eight. CPU availability, a positive
#'   `OMP_THREAD_LIMIT`, and R package check limits apply before the default
#'   is calculated and also cap explicit requests.
#' @param cache_bytes Maximum bytes of raw column data to cache for file-backed
#'   Gaussian lasso coordinate descent. The default is 128 MiB, divided among
#'   concurrent folds. The final fit on all observations can use the entire
#'   budget. Use zero to disable caching. Other solvers ignore it.
#' @return
#' A `shrinkage_fit` for one penalty, a `shrinkage_path` for a path
#' specification, or a `shrinkage_cv` when requesting cross-validation.
#' @details
#' Penalties apply to the coefficients on the normalized scale. Returned
#' coefficients and predictions use the original scale. `predict()` uses the
#' linear predictor by default. Use `type = "response"` for binomial
#' probabilities.
#'
#' File-backed Gaussian and binomial logit models support single fits,
#' paths and cross-validation. Both `"auto"` and `"proximal_gradient"`
#' select buffered proximal gradient for these inputs. Cross-validation runs
#' up to `n_threads` folds concurrently. Proximal gradient runs each path and
#' the final refit serially. For Gaussian models with L1 penalties, set
#' `solver = "coordinate_descent"` to update selected columns between full
#' optimality checks. Each active fit uses one scratch column in addition to
#' the cache. Column-major files allow contiguous reads. During the full-data
#' refit, workers can scan separate groups of columns for optimality checks.
#' Coordinate updates remain serial.
#'
#' Paths retain the complete penalties in fitting order. A `lambda` vector is
#' available for automatic paths and when every explicit point has a scalar L1
#' or ridge strength. Explicit paths can mix different penalty types with
#' proximal gradient. Group, scaled, and masked penalties require explicit
#' candidates for paths.
#'
#' The probit link uses IRLS with L1, ridge, or elastic net. Multivariate
#' Gaussian uses proximal gradient and applies the penalty by feature vector
#' within each response by default. Use [penalty_axis()] to choose another axis.
#' These two losses support single fits and paths. For multivariate fits,
#' `coef()` and `predict()` return matrices with one column per response. A path
#' adds a third dimension for its points.
#'
#' Cross-validation supports Gaussian and binomial logit losses.
#' Cross-validation returns the selected full-data fit through `coef()` and
#' `predict()`. It also retains the full-data path and held-out scores.
#' @examples
#' x <- cbind(weight = mtcars$wt, power = mtcars$hp)
#' fit <- shrinkage(x, mtcars$mpg, penalty = penalty_l1(0.5))
#' coef(fit)
#' logistic <- shrinkage(x, mtcars$am, loss_binomial(), penalty_ridge(0.1))
#' predict(logistic, x[1:3, , drop = FALSE], type = "response")
#' @export
shrinkage <- function(
  x,
  y,
  loss = loss_gaussian(),
  penalty = path_auto(),
  cv = NULL,
  solver = c(
    "auto",
    "coordinate_descent",
    "irls",
    "hybrid_coordinate_descent",
    "proximal_gradient"
  ),
  intercept = TRUE,
  normalization = c(
    "auto",
    "none",
    "standardize",
    "center",
    "min_max",
    "max_abs",
    "l1",
    "l2"
  ),
  tolerance = NULL,
  max_iterations = 10000L,
  n_threads = NULL,
  cache_bytes = 128 * 1024^2
) {
  matrix <- design(x)
  rows <- matrix$dim[1L]
  if (!inherits(loss, "shrinkage_loss")) {
    stop("loss must be a loss specification", call. = FALSE)
  }
  multivariate <- identical(loss$name, "multivariate_gaussian")
  if (multivariate) {
    if (
      !is.matrix(y) || !numeric_values(y) || nrow(y) != rows || !length(y)
    ) {
      stop(
        "y must be a finite response matrix with one row per observation",
        call. = FALSE
      )
    }
  } else if (
    !numeric_values(y) || !is.null(dim(y)) || length(y) != rows || !length(y)
  ) {
    stop(
      "y must be a finite vector with one value per observation",
      call. = FALSE
    )
  }
  if (!is.null(tolerance)) {
    tolerance <- strengths(tolerance, "tolerance", TRUE)
    if (tolerance == 0) stop("tolerance must be positive", call. = FALSE)
  }
  if (!inherits(penalty, "shrinkage_path_spec")) {
    check_penalty(penalty)
    penalty <- list(name = "single", penalties = list(penalty))
  }
  if (!is.null(cv)) {
    if (!inherits(cv, "shrinkage_cv_options")) {
      stop("cv must be a cross-validation specification", call. = FALSE)
    }
    if (!is.null(cv$foldid) && length(cv$foldid) != rows) {
      stop("foldid must contain one fold ID per observation", call. = FALSE)
    }
    if (is.null(cv$foldid) && is.null(cv$nfolds)) {
      cv$nfolds <- min(10L, rows)
    }
    if (identical(penalty$name, "single")) penalty$name <- "explicit"
  }
  options <- list(
    solver = match.arg(solver),
    normalization = match.arg(normalization),
    intercept = flag(intercept, "intercept"),
    tolerance = tolerance,
    max_iterations = count(max_iterations, "max_iterations"),
    n_threads = thread_budget(n_threads),
    cache_bytes = count(cache_bytes, "cache_bytes", 0L),
    nresponses = if (multivariate) ncol(y) else 1L
  )
  result <- shrinkage_fit_native(
    matrix,
    as.double(y),
    loss,
    penalty,
    options,
    cv
  )

  if (!is.null(cv)) {
    result$path <- as_path(result$path, colnames(x), loss, colnames(y))
    result$lambda <- result$path$lambda
    result$fold_scores <- do.call(rbind, result$fold_scores)
    if (!is.null(result$fold_lambdas)) {
      result$fold_lambdas <- do.call(rbind, result$fold_lambdas)
    }
    return(structure(result, class = "shrinkage_cv"))
  }
  if (identical(penalty$name, "single")) {
    as_fit(result, colnames(x), loss, colnames(y))
  } else {
    as_path(result, colnames(x), loss, colnames(y))
  }
}
