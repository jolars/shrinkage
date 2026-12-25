# Linux. Run through buffered_cache.sh so every fit gets a fresh RSS high-water mark.
args <- commandArgs(TRUE)
directory <- args[1]
n <- as.integer(args[2])
p <- as.integer(args[3])
signals <- as.integer(args[4])
design <- file.path(directory, "design.bin")
fixture <- file.path(directory, "fixture.rds")
reference <- file.path(directory, "reference.rds")

if (length(args) == 4L) {
  # Match the Gaussian signal design in biglasso_cv.R. Keep generation
  # outside the measured process so the dense matrix cannot affect peak RSS.
  set.seed(42)
  x <- matrix(rnorm(n * p), n)
  support <- sample.int(p)[seq_len(signals)]
  beta <- numeric(p)
  amplitude <- sqrt(1.89 / signals)
  beta[support] <- sample(c(-1, 1), p, replace = TRUE)[support] * amplitude
  y <- drop(x %*% beta) + rnorm(n)
  ids <- sample(rep_len(1:5, n))
  lambda <- amplitude * exp(seq(log(0.8), log(0.04), length.out = 8))
  writeBin(as.double(x), design)
  saveRDS(list(y = y, ids = ids, lambda = lambda), fixture)
  quit()
}

library(shrinkage)
source("benches/common/io.R")
threads <- as.integer(args[5])
round_id <- as.integer(args[6])
mib <- as.integer(args[7])
data <- readRDS(fixture)
x <- file_matrix(design, n, p)
cv <- cv_options(foldid = data$ids, metric = "mse")
path <- path_explicit(lapply(data$lambda, penalty_l1))
stopifnot(shrinkage:::thread_budget(threads) == threads)
invisible(gc())
before <- io()
start <- proc.time()
fit <- shrinkage(x, data$y, loss_gaussian(), path, cv,
                 solver = "coordinate_descent", tolerance = 1e-6,
                 n_threads = threads, cache_bytes = mib * 1024^2)
elapsed <- (proc.time() - start)[["elapsed"]]
delta <- io() - before
status <- readLines("/proc/self/status")
peak <- as.numeric(strsplit(grep("^VmHWM:", status, value = TRUE), "[[:space:]]+")[[1]][2])
result <- serialize(list(fit$fold_scores, fit$fold_lambdas, fit$mean_scores,
                         fit$selected_index, coef(fit$path)), NULL)
if (round_id == 1L && mib == 0L && threads == 1L) {
  saveRDS(result, reference)
} else {
  stopifnot(identical(result, readRDS(reference)))
}
slopes <- sum(coef(fit$path)[-1, fit$selected_index] != 0)
cat(n, p, signals, threads, round_id, mib, elapsed, peak, delta["bytes"] - before["length"],
    delta["disk"], fit$selected_index, slopes, sep = "\t")
cat("\n")
