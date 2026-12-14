fit_shrinkage <- function(x, y, penalty) {
  shrinkage::shrinkage(
    x,
    y,
    penalty = penalty,
    solver = "hybrid_coordinate_descent",
    intercept = FALSE,
    normalization = "none",
    tolerance = 1e-8
  )
}

coefficients_at_target <- function(method, fit, lambda) {
  switch(
    method,
    shrinkage = {
      coefficients <- stats::coef(fit)
      stopifnot(coefficients[[1L]] == 0)
      coefficients[-1L]
    },
    genlasso = {
      knots <- fit$lambda
      if (
        !length(knots) || !all(is.finite(knots)) ||
          (!isTRUE(fit$completepath) && lambda < min(knots))
      ) {
        stop("The genlasso path does not cover lambda = ", lambda, ".")
      }
      stats::coef(fit, lambda = lambda)$beta
    },
    penalized = penalized::coefficients(fit, which = "all")
  )
}

fused_lasso_accuracy <- function(problem, beta, fusion_value, dual_norm) {
  x <- problem$x
  y <- problem$y
  l1 <- problem$l1
  fusion <- problem$fusion
  stopifnot(length(beta) == ncol(x), all(is.finite(beta)))
  residual <- y - drop(x %*% beta)
  primal <- mean(residual^2) / 2 +
    l1 * sum(abs(beta)) + fusion * fusion_value(beta)

  correlations <- drop(crossprod(x, residual)) / nrow(x)
  theta <- residual / max(1, dual_norm(correlations, l1, fusion))
  dual <- mean(y * theta - theta^2 / 2)
  relative_gap <- (primal - dual) / (mean(y^2) / 2)
  c(objective = primal, dual = dual, relative_gap = relative_gap)
}

measure_fused_lasso <- function(problem, fitters, fusion_value, dual_norm) {
  x <- problem$x
  y <- problem$y
  l1 <- problem$l1
  fusion <- problem$fusion
  fits <- fitters(x, y, l1, fusion)
  packages <- names(fits)
  versions <- vapply(packages, function(pkg) {
    loadNamespace(pkg)
    as.character(utils::packageVersion(pkg))
  }, character(1L))

  n <- nrow(x)
  p <- ncol(x)
  message(sprintf("%d observations, %d predictors", n, p))
  lambda <- n * fusion
  target <- 1e-6
  repetitions <- 5L
  rows <- list()
  for (repetition in 0:repetitions) {
    methods <- if (repetition %% 2L == 0L) packages else rev(packages)
    for (method in methods) {
      fit <- fits[[method]]
      gc()
      start <- Sys.time()
      result <- fit()
      seconds <- as.numeric(difftime(Sys.time(), start, units = "secs"))

      beta <- as.numeric(coefficients_at_target(method, result, lambda))
      metrics <- fused_lasso_accuracy(problem, beta, fusion_value, dual_norm)
      gap <- metrics[["relative_gap"]]
      stopifnot(all(is.finite(metrics)), gap >= -1e-12)
      reached <- gap <= target
      if (repetition == 0L) {
        message(sprintf("%s warm-up relative gap %.3g", method, gap))
        if (!reached) {
          stop(method, " missed the shared accuracy target on its warm-up.")
        }
        next
      }
      message(sprintf(
        "%s repetition %d: %.4f s, relative gap %.3g",
        method, repetition, seconds, gap
      ))
      rows[[length(rows) + 1L]] <- data.frame(
        method = method,
        version = versions[[method]],
        r_version = as.character(getRversion()),
        n = n,
        p = p,
        seed = problem$seed,
        l1 = l1,
        fusion = fusion,
        repetition = repetition,
        seconds = seconds,
        objective = metrics[["objective"]],
        dual = metrics[["dual"]],
        relative_gap = gap,
        target = target,
        reached = reached,
        path_knots = if (method == "genlasso") length(result$lambda) else NA
      )
    }
  }
  do.call(rbind, rows)
}

run_fused_lasso <- function(
  args,
  task,
  problems,
  fitters,
  fusion_value,
  dual_norm
) {
  if (length(args) != 1L || !nzchar(args[[1L]])) {
    stop("Usage: task ", task, " -- OUTPUT.csv")
  }
  results <- do.call(rbind, lapply(
    problems, measure_fused_lasso,
    fitters = fitters, fusion_value = fusion_value, dual_norm = dual_norm
  ))
  utils::write.csv(results, args[[1L]], row.names = FALSE)
  if (!all(results$reached)) {
    stop("Some fits missed the shared accuracy target. See ", args[[1L]], ".")
  }
}
