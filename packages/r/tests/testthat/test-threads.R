test_that("R check limits apply to explicit and automatic thread requests", {
  withr::local_envvar(c(`_R_CHECK_LIMIT_CORES_` = "true", OMP_THREAD_LIMIT = ""))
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
