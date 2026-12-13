datasets <- list(
  year = list(
    ref = "datamonger:bertinmahieux2011@1",
    split = "train",
    response = "year",
    fraction = 0.01,
    shrinkage_tol = 1e-6
  ),
  trim32 = list(
    ref = "datamonger:scheetz2006@1",
    response = "y",
    fraction = 0.02,
    shrinkage_tol = 1e-7
  ),
  e2006 = list(
    ref = "libsvm:e2006-tfidf@1",
    split = "train",
    fraction = 0.35,
    shrinkage_tol = 2e-7
  )
)

registry <- function() {
  datamonger::registry_selector(
    release = "1.12.0",
    index_sha256 = "fdfc328626032b818ae51d7aaaeaa8e45f1c46a6172bbe086aedf8f97697bfaf",
    index_url = "https://github.com/jolars/datamonger/releases/download/registry-v1.12.0/index.json"
  )
}

slope_dual_norm <- function(x, theta, weights) {
  correlations <- abs(as.numeric(crossprod(x, theta))) / nrow(x)
  max(cumsum(sort(correlations, decreasing = TRUE)) / cumsum(weights))
}

prepare <- function(data, spec) {
  if (!is.null(spec$split)) {
    data <- data[[spec$split]]
  }
  if (is.data.frame(data)) {
    x <- scale(as.matrix(data[
      setdiff(names(data), c(spec$response, "sample_id"))
    ]))
    y <- data[[spec$response]]
  } else {
    x <- methods::as(data$features, "CsparseMatrix")
    y <- data$response
    rms <- sqrt(Matrix::colSums(x^2) / nrow(x))
    keep <- rms > 0
    x <- x[, keep] %*% Matrix::Diagonal(x = 1 / rms[keep])
  }
  y <- drop(scale(as.numeric(y)))
  ranks <- seq_len(ncol(x))
  profile <- stats::qnorm(1 - 0.1 * ranks / (2 * length(ranks)))
  alpha_max <- slope_dual_norm(x, y, profile)
  list(
    x = x,
    y = y,
    weights = spec$fraction * alpha_max * profile,
    alpha_max = alpha_max
  )
}

accuracy <- function(x, y, coefficients, weights) {
  beta <- coefficients[-1L]
  residual <- y - coefficients[1L] - as.numeric(x %*% beta)
  primal <- mean(residual^2) / 2 +
    sum(weights * sort(abs(beta), decreasing = TRUE))
  theta <- residual - mean(residual)
  theta <- theta / max(1, slope_dual_norm(x, theta, weights))
  dual <- mean(y * theta - theta^2 / 2)
  c(objective = primal, relative_gap = (primal - dual) / (mean(y^2) / 2))
}

fitters <- function(x, y, weights, shrinkage_tol, slope_tol) {
  list(
    Shrinkage = function() {
      shrinkage::shrinkage(
        x,
        y,
        penalty = shrinkage::penalty_slope(weights),
        solver = "hybrid_coordinate_descent",
        intercept = TRUE,
        normalization = "none",
        tolerance = shrinkage_tol
      )
    },
    SLOPE = function() {
      SLOPE::SLOPE(
        x,
        y,
        lambda = weights,
        alpha = 1,
        alpha_scale = "absolute",
        solver = "hybrid",
        intercept = TRUE,
        center = "none",
        scale = "none",
        cd_type = "cyclical",
        gamma = 1,
        tol = slope_tol,
        threads = 1
      )
    }
  )
}

measure <- function(fit, problem) {
  gc()
  start <- proc.time()[["elapsed"]]
  result <- fit()
  seconds <- proc.time()[["elapsed"]] - start
  coefficients <- as.numeric(stats::coef(result))
  stopifnot(length(coefficients) == ncol(problem$x) + 1L)
  metrics <- accuracy(problem$x, problem$y, coefficients, problem$weights)
  stopifnot(all(is.finite(metrics)), metrics[["relative_gap"]] >= -1e-12)
  c(seconds = seconds, metrics)
}

main <- function(args) {
  if (!length(args)) {
    stop(
      "Usage: Rscript benches/r-slope/run.R OUTPUT.csv [year|trim32|e2006 ...]"
    )
  }
  selected <- if (length(args) == 1L) names(datasets) else args[-1L]
  if (anyDuplicated(selected) || !all(selected %in% names(datasets))) {
    stop("Select distinct datasets from year, trim32, and e2006.")
  }
  stopifnot(packageVersion("SLOPE") >= "2.2.0")
  loadNamespace("shrinkage")
  selector <- registry()
  versions <- c(
    Shrinkage = as.character(packageVersion("shrinkage")),
    SLOPE = as.character(packageVersion("SLOPE"))
  )
  target <- 1e-6
  slope_tol <- 5e-7
  repetitions <- 5L
  rows <- list()
  for (dataset in selected) {
    spec <- datasets[[dataset]]
    message("Preparing ", spec$ref)
    fetched <- datamonger::fetch_data(
      spec$ref,
      registry = selector,
      return_info = TRUE,
      cache_dir = file.path(dirname(args[[1L]]), "datamonger-cache")
    )
    problem <- prepare(fetched$data, spec)
    digest <- fetched$info$canonical_digest
    rm(fetched)
    fits <- fitters(
      problem$x,
      problem$y,
      problem$weights,
      spec$shrinkage_tol,
      slope_tol
    )
    tolerances <- c(Shrinkage = spec$shrinkage_tol, SLOPE = slope_tol)
    layout <- if (is.matrix(problem$x)) "dense" else "sparse CSC"
    for (repetition in 0:repetitions) {
      methods <- names(fits)
      if (repetition %% 2L == 0L) {
        methods <- rev(methods)
      }
      for (method in methods) {
        metrics <- measure(fits[[method]], problem)
        message(sprintf(
          "%s %s repetition %d: %.3f s, relative gap %.3g",
          dataset,
          method,
          repetition,
          metrics[["seconds"]],
          metrics[["relative_gap"]]
        ))
        if (repetition == 0L) {
          next
        }
        rows[[length(rows) + 1L]] <- data.frame(
          dataset = dataset,
          ref = spec$ref,
          registry = selector$release,
          digest = digest,
          n = nrow(problem$x),
          p = ncol(problem$x),
          layout = layout,
          fraction = spec$fraction,
          alpha_max = problem$alpha_max,
          method = method,
          version = versions[[method]],
          tolerance = tolerances[[method]],
          repetition = repetition,
          seconds = metrics[["seconds"]],
          objective = metrics[["objective"]],
          relative_gap = metrics[["relative_gap"]],
          target = target,
          reached = metrics[["relative_gap"]] <= target
        )
      }
    }
  }
  results <- do.call(rbind, rows)
  utils::write.csv(results, args[[1L]], row.names = FALSE)
  if (!all(results$reached)) {
    stop("Some fits missed the shared accuracy target. See ", args[[1L]])
  }
}

if (sys.nframe() == 0L) {
  main(commandArgs(TRUE))
}
