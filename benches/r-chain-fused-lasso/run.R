make_problem <- function() {
  seed <- 42L
  set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion")
  n <- 1024L
  beta <- rep(c(2, 0, -1.5, 0, 1, -2, 0.5, 0), each = 8L)
  p <- length(beta)
  noise <- matrix(rnorm(n * p), nrow = n)
  x <- noise
  x[, -1L] <- noise[, -1L] + 0.4 * noise[, -p]
  x <- sweep(x, 2L, seq(0.75, 1.25, length.out = p), "*")
  stopifnot(qr(x)$rank == p)
  y <- drop(x %*% beta) + rnorm(n)
  list(x = x, y = y - mean(y), l1 = 0.15, fusion = 0.35, seed = seed)
}

fitters <- function(x, y, l1, fusion) {
  n <- nrow(x)
  list(
    shrinkage = function() {
      shrinkage::shrinkage(
        x,
        y,
        penalty = shrinkage::penalty_chain_fused_lasso(l1, fusion),
        solver = "hybrid_coordinate_descent",
        intercept = FALSE,
        normalization = "none",
        tolerance = 1e-8
      )
    },
    genlasso = function() {
      genlasso::fusedlasso1d(
        y,
        X = x,
        gamma = l1 / fusion,
        approx = FALSE,
        minlam = n * fusion
      )
    },
    penalized = function() {
      penalized::penalized(
        y,
        penalized = x,
        unpenalized = ~0,
        lambda1 = n * l1,
        lambda2 = n * fusion,
        fusedl = TRUE,
        model = "linear",
        standardize = FALSE,
        epsilon = 1e-8,
        maxiter = 10000L,
        trace = FALSE
      )
    }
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

chain_dual_norm <- function(correlations, l1, fusion) {
  # An interval can absorb l1 per coefficient and fusion per boundary edge.
  prefix <- c(0, cumsum(correlations))
  p <- length(correlations)
  largest <- 0
  for (right in seq_len(p)) {
    left <- seq_len(right)
    interval_sums <- prefix[[right + 1L]] - prefix[left]
    boundary_edges <- (left > 1L) + (right < p)
    capacity <- l1 * (right - left + 1L) + fusion * boundary_edges
    largest <- max(largest, abs(interval_sums) / capacity)
  }
  largest
}

accuracy <- function(x, y, beta, l1, fusion) {
  stopifnot(length(beta) == ncol(x), all(is.finite(beta)))
  residual <- y - drop(x %*% beta)
  primal <- mean(residual^2) / 2 +
    l1 * sum(abs(beta)) + fusion * sum(abs(diff(beta)))

  correlations <- drop(crossprod(x, residual)) / nrow(x)
  theta <- residual / max(1, chain_dual_norm(correlations, l1, fusion))
  dual <- mean(y * theta - theta^2 / 2)
  relative_gap <- (primal - dual) / (mean(y^2) / 2)
  c(objective = primal, dual = dual, relative_gap = relative_gap)
}

main <- function(args) {
  if (length(args) != 1L || !nzchar(args[[1L]])) {
    stop("Usage: task r:bench:chain -- OUTPUT.csv")
  }
  problem <- make_problem()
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
      metrics <- accuracy(x, y, beta, l1, fusion)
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
  results <- do.call(rbind, rows)
  utils::write.csv(results, args[[1L]], row.names = FALSE)
  if (!all(results$reached)) {
    stop("Some fits missed the shared accuracy target. See ", args[[1L]], ".")
  }
}

if (sys.nframe() == 0L) {
  main(commandArgs(TRUE))
}
