# End-to-end R benchmark. See benchmarking.md for arguments and output fields.
library(shrinkage)

# Linux process counters include the read of /proc/self/io itself.
io <- function() {
  # A raw connection avoids R probing and reopening the file as text.
  con <- file("/proc/self/io", "rb", raw = TRUE)
  on.exit(close(con))
  data <- readBin(con, "raw", 1024L)
  lines <- strsplit(rawToChar(data), "\n", fixed = TRUE)[[1]]
  field <- function(name) as.numeric(sub(".*: ", "", grep(name, lines, value = TRUE)))
  c(bytes = field("^rchar:"), calls = field("^syscr:"),
    disk = field("^read_bytes:"), length = length(data))
}

check_refit <- function(result, x, y, family) {
  # Recompute the objective and L1 optimality residual on the training scale.
  z <- sweep(x, 2, colMeans(x))
  scales <- sqrt(colMeans(z^2))
  z <- sweep(z, 2, scales, "/")
  errors <- vapply(result$path$fits, function(fit) {
    beta <- fit$coefficients * scales
    eta <- drop(x %*% fit$coefficients) + fit$intercept
    if (family == "gaussian") {
      residual <- eta - y
      loss <- mean(residual^2) / 2
    } else {
      residual <- plogis(eta) - y
      loss <- mean(pmax(eta, 0) - y * eta + log1p(exp(-abs(eta))))
    }
    gradient <- drop(crossprod(z, residual)) / length(y)
    violation <- ifelse(beta == 0, pmax(abs(gradient) - fit$lambda, 0),
                        abs(gradient + fit$lambda * sign(beta)))
    objective <- loss + fit$lambda * sum(abs(beta))
    # Balance the intercept constraint by shrinking the larger sign group.
    # This also keeps binomial dual probabilities in [0, 1].
    positive <- pmax(residual, 0)
    negative <- pmax(-residual, 0)
    mass <- min(sum(positive), sum(negative))
    u <- if (mass > 0) {
      positive * (mass / sum(positive)) - negative * (mass / sum(negative))
    } else {
      numeric(length(y))
    }
    norm <- max(abs(crossprod(z, u))) / length(y)
    if (norm > fit$lambda) u <- u * (fit$lambda / norm)
    dual <- if (family == "gaussian") {
      -mean(u * y + u^2 / 2)
    } else {
      prob <- y + u
      stopifnot(all(prob >= 0 & prob <= 1))
      inside <- prob > 0 & prob < 1
      q <- prob[inside]
      -sum(q * log(q) + (1 - q) * log1p(-q)) / length(y)
    }
    gap <- objective - dual
    stopifnot(abs(mean(u)) < 1e-12, gap >= -1e-10)
    c(abs(objective - fit$diagnostics$objective), max(abs(mean(residual)), violation), gap)
  }, numeric(3))
  maxima <- apply(errors, 1, max)
  stopifnot(maxima[1] < 1e-9, maxima[2] < 2e-6)
  maxima
}

run <- function(n, p, family, rounds, only) {
  stopifnot(n >= 5, p >= 3, family %in% c("gaussian", "binomial"), rounds >= 0,
            only %in% c("all", "column", "row", "dense"))
  set.seed(42)
  x <- matrix(rnorm(n * p), n)
  eta <- x[, 1] - 0.8 * x[, 2] + 0.5 * x[, 3]
  y <- if (family == "gaussian") eta + rnorm(n) else rbinom(n, 1, plogis(eta))
  loss <- if (family == "gaussian") loss_gaussian() else loss_binomial()
  cv <- cv_options(foldid = sample(rep_len(1:5, n)))
  penalty <- path_auto(nlambda = 8, lambda_min_ratio = 0.1)
  files <- c(tempfile(), tempfile())
  on.exit(unlink(files))
  writeBin(as.double(x), files[1])
  writeBin(as.double(t(x)), files[2])
  inputs <- list(dense = x, column = file_matrix(files[1], n, p),
                 row = file_matrix(files[2], n, p, "row-major"))
  fit <- function(kind) {
    shrinkage(inputs[[kind]], y, loss, penalty, cv,
              solver = "proximal_gradient", tolerance = 1e-6, n_threads = 1L)
  }
  kinds <- if (only == "all") names(inputs) else only
  baseline <- fit(kinds[1])
  verify <- function(result) {
    delta <- max(abs(result$fold_scores - baseline$fold_scores))
    stopifnot(delta < 1e-7, result$selected_index == baseline$selected_index,
              max(abs(coef(result$path) - coef(baseline$path))) < 1e-6,
              max(abs(result$fold_lambdas - baseline$fold_lambdas)) < 1e-8)
    delta
  }
  for (kind in kinds[-1]) verify(fit(kind))
  if (rounds == 0L) {
    # Correct for the counter read using consecutive snapshots. The bytes
    # adjustment belongs to the first snapshot, whose length varies.
    invisible(io())
    a <- io()
    b <- io()
    overhead <- b["calls"] - a["calls"]
    for (kind in kinds) {
      gc()
      before <- io()
      result <- fit(kind)
      after <- io()
      bytes <- after["bytes"] - before["bytes"] - before["length"]
      calls <- after["calls"] - before["calls"] - overhead
      delta <- verify(result)
      quality <- check_refit(result, x, y, family)
      cat(n, p, family, kind, calls, bytes, after["disk"] - before["disk"],
          delta, quality[1], quality[2], quality[3], sep = "\t")
      cat("\n")
    }
    return(invisible(NULL))
  }
  for (i in seq_len(rounds)) {
    order <- (seq_along(kinds) + i - 2L) %% length(kinds) + 1L
    for (kind in kinds[order]) {
      gc()
      start <- proc.time()
      result <- fit(kind)
      time <- proc.time() - start
      delta <- verify(result)
      iterations <- sum(vapply(result$path$fits, function(f) f$diagnostics$iterations, 0))
      cat(n, p, family, kind, i, time[[3]], time[[1]], time[[2]], delta,
          result$selected_index, iterations, sep = "\t")
      cat("\n")
    }
  }
}
args <- commandArgs(TRUE)
if (length(args) != 5L) stop("expected rows, columns, family, rounds and layout")
run(as.integer(args[1]), as.integer(args[2]), args[3], as.integer(args[4]), args[5])
