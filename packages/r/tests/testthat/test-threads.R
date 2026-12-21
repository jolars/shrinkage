test_that("R check limits apply to explicit and automatic thread requests", {
  withr::local_envvar(c(
    `_R_CHECK_LIMIT_CORES_` = "true", OMP_THREAD_LIMIT = "", SHRINKAGE_NUM_THREADS = NA
  ))
  expect_identical(thread_budget(NULL), 1L)
  expect_lte(thread_budget(16L), 2L)
  withr::local_envvar(c(`_R_CHECK_LIMIT_CORES_` = "", OMP_THREAD_LIMIT = "1"))
  expect_identical(thread_budget(16L), 1L)
  expect_error(thread_budget(0L), "n_threads")
})

test_that("parallel folds preserve proximal CV results and penalty records", {
  x <- as.matrix(mtcars[c("wt", "hp", "disp")])
  y <- mtcars$mpg
  cv <- cv_options(nfolds = 3, seed = 12)
  penalty <- penalty_masked(penalty_l1(0.1), c(TRUE, FALSE, FALSE))
  serial <- shrinkage(x, y, penalty = penalty, cv = cv, n_threads = 1L)
  threaded <- shrinkage(x, y, penalty = penalty, cv = cv, n_threads = 2L)
  expect_identical(serial, threaded)
  expect_identical(threaded$path$penalties[[1L]], penalty)
})

test_that("threaded proximal paths agree with serial paths", {
  withr::local_seed(42)
  x <- matrix(rnorm(4096 * 128), nrow = 4096)
  y <- x[, 1] + rnorm(nrow(x), sd = 0.1)
  penalty <- path_explicit(list(penalty_ridge(0.1), penalty_ridge(0.05)))
  serial <- shrinkage(
    x, y, penalty = penalty, solver = "proximal_gradient", n_threads = 1L
  )
  threaded <- shrinkage(
    x, y, penalty = penalty, solver = "proximal_gradient", n_threads = 2L
  )
  expect_equal(coef(threaded), coef(serial), tolerance = 1e-8)
  expect_identical(threaded$penalties, serial$penalties)
})

test_that("long Gaussian lasso paths and CV agree across thread budgets", {
  withr::local_seed(42)
  x <- matrix(rnorm(512 * 256), nrow = 512)
  y <- x[, 1] - x[, 5] + rnorm(nrow(x), sd = 0.1)
  penalty <- path_auto(nlambda = 64L, lambda_min_ratio = 0.1, early_stopping = FALSE)
  serial <- shrinkage(x, y, penalty = penalty, tolerance = 1e-8, n_threads = 1L)
  parallel <- shrinkage(x, y, penalty = penalty, tolerance = 1e-8, n_threads = 4L)
  expect_length(parallel$fits, 64L)
  expect_equal(coef(parallel), coef(serial), tolerance = 1e-6)

  cv <- cv_options(nfolds = 2L, seed = 17L)
  serial <- shrinkage(x, y, penalty = penalty, cv = cv, tolerance = 1e-8, n_threads = 1L)
  parallel <- shrinkage(x, y, penalty = penalty, cv = cv, tolerance = 1e-8, n_threads = 4L)
  expect_equal(parallel$fold_scores, serial$fold_scores, tolerance = 1e-6)
  expect_equal(coef(parallel$path), coef(serial$path), tolerance = 1e-6)
})

test_that("parallel IRLS column summaries preserve a logistic ridge fit", {
  withr::local_seed(42)
  x <- matrix(rnorm(2048 * 128), nrow = 2048)
  y <- rbinom(nrow(x), 1, plogis(x[, 1] + x[, 2]))
  fit <- function(threads) {
    shrinkage(
      x,
      y,
      loss_binomial(),
      penalty_ridge(0.1),
      solver = "irls",
      tolerance = 1e-8,
      n_threads = threads
    )
  }
  serial <- fit(1L)
  parallel <- fit(2L)
  expect_identical(serial$diagnostics$termination, "converged")
  expect_identical(parallel$diagnostics$termination, "converged")
  expect_equal(coef(parallel), coef(serial), tolerance = 1e-8)
  expect_equal(parallel$diagnostics$objective, serial$diagnostics$objective, tolerance = 1e-10)
  expect_equal(parallel$diagnostics$stopping_value, serial$diagnostics$stopping_value, tolerance = 1e-8)
})

test_that("thread budgets honor the environment and explicit overrides", {
  withr::local_envvar(c(
    SHRINKAGE_NUM_THREADS = "1", OMP_THREAD_LIMIT = "", `_R_CHECK_LIMIT_CORES_` = ""
  ))
  expect_identical(thread_budget(NULL), 1L)
  withr::local_envvar(c(SHRINKAGE_NUM_THREADS = "0"))
  expect_error(thread_budget(NULL), "SHRINKAGE_NUM_THREADS")
  expect_identical(thread_budget(1L), 1L)
  withr::local_envvar(c(SHRINKAGE_NUM_THREADS = "16", OMP_THREAD_LIMIT = "1"))
  expect_identical(thread_budget(NULL), 1L)
  expect_identical(thread_budget(16L), 1L)
})
