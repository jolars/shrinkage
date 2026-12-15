thread_budget <- function(requested) {
  cores <- parallel::detectCores()
  if (is.na(cores)) cores <- 1L
  checking <- nzchar(Sys.getenv("_R_CHECK_LIMIT_CORES_"))
  omp <- suppressWarnings(as.integer(Sys.getenv("OMP_THREAD_LIMIT")))
  limit <- if (checking) 2L else .Machine$integer.max
  if (!is.na(omp) && omp > 0L) limit <- min(limit, omp)
  if (is.null(requested)) {
    requested <- max(1L, min(8L, min(cores, limit) %/% 2L))
  }
  min(count(requested, "n_threads"), limit)
}
