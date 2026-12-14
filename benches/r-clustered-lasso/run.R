source("benches/common/fused_lasso.R")

make_clustered_problem <- function(n, p) {
  seed <- 42L
  set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion")
  beta <- rep(c(1.5, 0, -1.5, 0.6), length.out = p)
  x <- matrix(rnorm(n * p), nrow = n)
  x <- sweep(x, 2L, seq(0.75, 1.25, length.out = p), "*")
  stopifnot(qr(x)$rank == p)
  y <- drop(x %*% beta) + rnorm(n)
  list(x = x, y = y - mean(y), l1 = 0.15, fusion = 0.45 / p, seed = seed)
}

complete_graph_incidence <- function(p) {
  pairs <- utils::combn(p, 2L)
  edges <- ncol(pairs)
  Matrix::sparseMatrix(
    i = rep(seq_len(edges), each = 2L),
    j = as.vector(pairs),
    x = rep(c(-1, 1), edges),
    dims = c(edges, p)
  )
}

clustered_fitters <- function(x, y, l1, fusion) {
  list(
    shrinkage = function() {
      fit_shrinkage(x, y, shrinkage::penalty_clustered_lasso(l1, fusion))
    },
    genlasso = function() {
      genlasso::fusedlasso(
        y,
        X = x,
        D = complete_graph_incidence(ncol(x)),
        gamma = l1 / fusion,
        approx = FALSE,
        minlam = nrow(x) * fusion
      )
    }
  )
}

clustered_dual_norm <- function(correlations, l1, fusion) {
  # Each subset of k vertices has k * (p - k) edges crossing its boundary.
  p <- length(correlations)
  k <- seq_len(p)
  capacity <- l1 * k + fusion * k * (p - k)
  ordered <- sort(correlations, decreasing = TRUE)
  max(cumsum(ordered) / capacity, cumsum(-rev(ordered)) / capacity)
}

if (sys.nframe() == 0L) {
  run_fused_lasso(
    commandArgs(TRUE), "r:bench:clustered",
    list(make_clustered_problem(256L, 12L), make_clustered_problem(512L, 24L)),
    clustered_fitters,
    function(beta) sum(stats::dist(beta, method = "manhattan")),
    clustered_dual_norm
  )
}
