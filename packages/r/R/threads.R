thread_budget <- function(requested) {
  if (!is.null(requested)) requested <- count(requested, "n_threads")
  checking <- nzchar(Sys.getenv("_R_CHECK_LIMIT_CORES_"))
  shrinkage_thread_budget_native(requested, checking)
}

.onUnload <- function(libpath) {
  shrinkage_clear_pool_native()
}
