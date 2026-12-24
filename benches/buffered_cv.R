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

source("benches/common/cv_quality.R")

check_refit <- function(result, x, y, family) {
  path <- result$path
  quality <- path_quality(coef(path), path$lambda, x, y, family)
  objectives <- vapply(path$fits, function(f) f$diagnostics$objective, 0)
  error <- max(abs(quality["objective", ] - objectives))
  kkt <- max(quality["kkt", ])
  stopifnot(error < 1e-9, kkt < 2e-6)
  c(error, kkt, max(quality["gap", ]))
}

run <- function(n, p, family, rounds, only, solver) {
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
              solver = solver, tolerance = 1e-6, n_threads = 1L)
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
if (!length(args) %in% 5:6) stop("expected rows, columns, family, rounds, layout and optional solver")
run(as.integer(args[1]), as.integer(args[2]), args[3], as.integer(args[4]), args[5],
    if (length(args) == 6L) args[6] else "proximal_gradient")
