test_that("dense preparation preserves double matrices and converts integers", {
  x <- cbind(a = c(1, 0, 3), b = c(0, 4, 5))
  expect_identical(design(x)$values, x)
  integer_x <- matrix(as.integer(x), nrow(x))
  expect_type(design(integer_x)$values, "double")
  fit <- shrinkage(x, 1:3, penalty = penalty_l1(0.1))
  expect_equal(predict(fit, integer_x), predict(fit, x))
  for (bad in c(NA_real_, NaN, Inf, -Inf)) {
    invalid <- replace(x, 3, bad)
    expect_error(shrinkage(invalid, 1:3), "finite")
    expect_error(predict(fit, invalid), "finite")
  }
})

test_that("row-compressed input matches CSC for fits, paths and folds", {
  x <- cbind(a = c(1, 0, 3, 0, 5, 0), b = 0, c = c(0, 0, 2, 1, 0, 3))
  y <- c(2, 1, 4, 3, 5, 0)
  csc <- Matrix::Matrix(x, sparse = TRUE)
  csr <- methods::as(csc, "RsparseMatrix")
  expect_s4_class(csr, "dgRMatrix")
  penalties <- path_explicit(list(penalty_l1(0.2), penalty_l1(0.1)))
  cv <- cv_options(foldid = rep(1:3, 2))
  for (solver in c("coordinate_descent", "irls", "proximal_gradient")) {
    fit <- shrinkage(csr, y, penalty = penalty_l1(0.1), solver = solver)
    reference <- shrinkage(csc, y, penalty = penalty_l1(0.1), solver = solver)
    expect_equal(coef(fit), coef(reference))
    expect_equal(predict(fit, csr), predict(reference, x))
  }
  path <- shrinkage(csr, y, penalty = penalties)
  expect_equal(predict(path, csr), predict(path, csc))
  expect_equal(
    shrinkage(csr, y, penalty = penalties, cv = cv)$fold_scores,
    shrinkage(csc, y, penalty = penalties, cv = cv)$fold_scores
  )
  bad <- csr
  bad@j[1L] <- ncol(x)
  expect_error(shrinkage(bad, y), "invalid class")
  bad <- csr
  bad@x[1L] <- Inf
  expect_error(predict(path, bad), "finite")
})
