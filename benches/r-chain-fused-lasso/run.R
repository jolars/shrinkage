source("benches/common/fused_lasso.R")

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
      fit_shrinkage(x, y, shrinkage::penalty_chain_fused_lasso(l1, fusion))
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

if (sys.nframe() == 0L) {
  run_fused_lasso(
    commandArgs(TRUE), "r:bench:chain", list(make_problem()), fitters,
    function(beta) sum(abs(diff(beta))), chain_dual_norm
  )
}
