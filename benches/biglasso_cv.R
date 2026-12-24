# Compare the two public CV calls on the same file and explicit L1 path.
library(shrinkage)
library(biglasso)
source("benches/common/cv_quality.R")

# Profile only the public call after warmup. Keep diagnostics off TSV stdout.
profile_fit <- function(method, fit, directory) {
  path <- file.path(directory, paste0(method, ".prof"))
  invisible(io())
  a <- io()
  overhead <- io()["calls"] - a["calls"]
  invisible(.C("ProfilerStart", c(charToRaw(path), as.raw(0))))
  on.exit(.C("ProfilerStop"))
  before <- io()
  start <- proc.time()
  result <- fit(method)
  elapsed <- proc.time() - start
  delta <- io() - before
  message(sprintf(
    "%s user=%.3f system=%.3f elapsed=%.3f calls=%.0f bytes=%.0f disk=%.0f",
    method, elapsed[1], elapsed[2], elapsed[3], delta["calls"] - overhead,
    delta["bytes"] - before["length"], delta["disk"]
  ))
  result
}

compare <- function(n, p, family, rounds, solver = "proximal_gradient", signals = NULL, threads = 1L) {
  stopifnot(threads >= 1L, n %% 5 == 0, n >= 10, p >= 3, rounds >= 1,
            family %in% c("gaussian", "binomial"))
  directory <- Sys.getenv("BIGLASSO_CV_PROFILE_DIR")
  if (nzchar(directory)) {
    stopifnot(rounds == 1, dir.exists(directory))
    source("benches/common/io.R")
    dyn.load(Sys.getenv("PROFILER_LIB"))
  }
  set.seed(42)
  x <- matrix(rnorm(n * p), n)
  if (is.null(signals)) {
    eta <- x[, 1] - 0.8 * x[, 2] + 0.5 * x[, 3]
  } else {
    stopifnot(family == "gaussian", signals >= 1, signals <= p)
    # Draw the entire permutation and sign vector to keep noise and folds
    # identical across signal counts at a given shape.
    support <- sample.int(p)[seq_len(signals)]
    beta <- numeric(p)
    amplitude <- sqrt(1.89 / signals)
    beta[support] <- sample(c(-1, 1), p, replace = TRUE)[support] * amplitude
    eta <- drop(x %*% beta)
  }
  gaussian <- family == "gaussian"
  y <- if (gaussian) eta + rnorm(n) else rbinom(n, 1, plogis(eta))
  ids <- sample(rep_len(1:5, n))
  cv <- cv_options(foldid = ids, metric = if (gaussian) "mse" else "deviance")
  loss <- if (gaussian) loss_gaussian() else loss_binomial()
  lambda <- (if (gaussian) 0.8 else 0.12) * 10^seq(0, -1, length.out = 8)
  if (!is.null(signals)) {
    lambda <- amplitude * exp(seq(log(0.8), log(0.04), length.out = 8))
  }
  path <- path_explicit(lapply(lambda, penalty_l1))
  file <- bigmemory::filebacked.big.matrix(
    n, p, type = "double", backingpath = tempdir(), backingfile = "design.bin",
    descriptorfile = "design.desc"
  )
  file[,] <- x
  bigmemory::flush(file)

  fit <- function(method) {
    if (method == "biglasso") {
      cv.biglasso(file, y, family = family, lambda = lambda, cv.ind = ids,
                  nfolds = 5, ncores = threads, screen = "SSR", eps = 1e-12)
    } else {
      shrinkage(file, y, loss, path, cv, solver = solver,
                tolerance = 1e-6, n_threads = threads)
    }
  }

  check <- function(a, b) {
    stopifnot(all(a$foldid == b$cv.ind), length(b$lambda) == length(lambda),
              max(abs(b$lambda - lambda)) < 1e-12)
    ca <- coef(a$path)
    cb <- as.matrix(b$fit$beta)
    qa <- path_quality(ca, lambda, x, y, family)
    qb <- path_quality(cb, lambda, x, y, family)
    errors <- c(max(abs(a$mean_scores - b$cve)), max(abs(ca - cb)),
                max(abs(qa["objective", ] - qb["objective", ])),
                max(qa["kkt", ]), max(qb["kkt", ]),
                max(qa["gap", ]), max(qb["gap", ]))
    if (!is.null(signals)) {
      errors <- c(errors, signals, sum(ca[-1, b$min] != 0), sum(cb[-1, b$min] != 0),
                  sum(ca[-1, length(lambda)] != 0), sum(cb[-1, length(lambda)] != 0))
    }
    stopifnot(a$selected_index == b$min, errors[1] < 1e-5, errors[2] < 1e-4,
              errors[3] < 1e-8, max(errors[4:5]) < 2e-6)
    errors
  }

  methods <- c("shrinkage", "biglasso")
  warm <- lapply(methods, fit)
  reference <- check(warm[[1]], warm[[2]])
  for (i in seq_len(rounds)) {
    results <- list()
    times <- numeric()
    for (method in if (i %% 2) methods else rev(methods)) {
      gc()
      start <- proc.time()
      results[[method]] <- if (nzchar(directory)) {
        profile_fit(method, fit, directory)
      } else {
        fit(method)
      }
      times[method] <- (proc.time() - start)[[3]]
    }
    # Avoid repeated dense quality scans for identical solver outputs.
    if (!is.null(signals)) {
      a <- results$shrinkage
      b <- results$biglasso
      stopifnot(identical(a$fold_scores, warm[[1]]$fold_scores),
                identical(a$fold_lambdas, warm[[1]]$fold_lambdas),
                identical(a$mean_scores, warm[[1]]$mean_scores),
                identical(a$selected_index, warm[[1]]$selected_index),
                identical(coef(a$path), coef(warm[[1]]$path)),
                identical(b$cve, warm[[2]]$cve), identical(b$min, warm[[2]]$min),
                identical(as.matrix(b$fit$beta), as.matrix(warm[[2]]$fit$beta)))
      errors <- reference
    } else {
      errors <- check(results$shrinkage, results$biglasso)
    }
    cat(n, p, family, i, times[methods], results$biglasso$min, errors, sep = "\t")
    cat("\n")
  }
}

args <- commandArgs(TRUE)
compare(as.integer(args[1]), as.integer(args[2]), args[3], as.integer(args[4]),
        if (length(args) >= 5) args[5] else "proximal_gradient",
        if (length(args) >= 6) as.integer(args[6]) else NULL,
        if (length(args) >= 7) as.integer(args[7]) else 1L)
