check_buffered <- function(file, x) {
  expect_null(design(file)$values)
  for (loss in list(loss_gaussian(), loss_binomial())) {
    y <- if (loss$name == "gaussian") 1 + x[, 1] - x[, 2] else as.double(x[, 1] > 4)
    penalty <- penalty_elastic_net(0.01, 0.1)
    reference <- shrinkage(x, y, loss, penalty, solver = "proximal_gradient")
    fit <- shrinkage(file, y, loss, penalty)
    expect_identical(fit$solver, "proximal_gradient")
    expect_equal(unname(coef(fit)), unname(coef(reference)), tolerance = 1e-6)
    expect_equal(fit$preprocessing, reference$preprocessing, tolerance = 1e-8)
    expect_equal(predict(fit, file), predict(fit, x), tolerance = 1e-8)
    expect_equal(
      predict(reference, file, type = "response"),
      predict(reference, x, type = "response"), tolerance = 1e-8
    )
  }
}

test_that("packed files support fitting and prediction in either layout", {
  x <- matrix(as.double((1:33 * 7) %% 13), 11)
  path <- withr::local_tempfile()
  for (layout in c("column-major", "row-major")) {
    values <- if (layout == "column-major") x else t(x)
    writeBin(c(42, as.double(values)), path, endian = "big")
    input <- file_matrix(path, 11, 3, layout, endian = "big", offset = 8)
    expect_identical(dim(input), c(11L, 3L))
    check_buffered(input, x)
  }
})

test_that("file-backed requests reject incompatible operations and invalid data", {
  path <- withr::local_tempfile()
  x <- matrix(as.double(1:33), 11)
  writeBin(as.double(x), path)
  file <- file_matrix(path, 11, 3)
  p <- penalty_ridge(0.1)
  expect_error(shrinkage(file, 1:11), "single penalty")
  expect_error(shrinkage(file, 1:11, penalty = p, cv = cv_options(nfolds = 2)), "cross-validation")
  expect_error(shrinkage(file, 1:11, penalty = p, solver = "irls"), "proximal_gradient")
  expect_error(shrinkage(file, 1:11, loss_binomial("probit"), p), "logit")
  fit <- shrinkage(file, 1:11, penalty = p)
  expect_error(predict(fit, file_matrix(path, 11, 2)), "same number of columns")
  writeBin(replace(as.double(x), 19, NA_real_), path)
  expect_error(shrinkage(file, 1:11, penalty = p), "finite")
  expect_error(predict(fit, file), "nonfinite")
  writeBin(1, path)
  expect_error(shrinkage(file, 1:11, penalty = p), "shorter")
  expect_error(predict(fit, file), "shorter")
})

test_that("bigmemory uses complete single-file floating-point matrices", {
  skip_if_not_installed("bigmemory")
  x <- matrix(as.double((1:33 * 7) %% 13), 11)
  bm <- bigmemory::filebacked.big.matrix(
    11, 3, backingpath = withr::local_tempdir(), backingfile = "x.bin",
    descriptorfile = "x.desc", type = "double"
  )
  bm[,] <- x
  bigmemory::flush(bm)
  check_buffered(bm, x)
  expect_error(design(bigmemory::sub.big.matrix(bm, 2, 10, 1, 2)), "complete")
  expect_error(design(bigmemory::big.matrix(3, 2)), "file-backed")
  separated <- bigmemory::filebacked.big.matrix(
    11, 3, backingpath = withr::local_tempdir(), backingfile = "sep.bin",
    descriptorfile = "sep.desc", type = "double", separated = TRUE
  )
  expect_error(design(separated), "one file")
  single <- bigmemory::filebacked.big.matrix(
    11, 3, backingpath = withr::local_tempdir(), backingfile = "float.bin",
    descriptorfile = "float.desc", type = "float"
  )
  suppressWarnings(single[,] <- x)
  bigmemory::flush(single)
  check_buffered(single, x)
  suppressWarnings(single[1, 1] <- 2^-126)
  bigmemory::flush(single)
  expect_error(shrinkage(single, 1:11, penalty = penalty_ridge(0.1)), "finite")
})

test_that("bigstatsr supports double and float FBMs without materialization", {
  skip_if_not_installed("bigstatsr")
  x <- matrix(as.double((1:33 * 7) %% 13), 11)
  fbm <- bigstatsr::FBM(11, 3, init = x)
  check_buffered(fbm, x)
  single <- bigstatsr::FBM(11, 3, type = "float", init = x)
  check_buffered(single, x)
  single[1, 1] <- NA_real_
  expect_error(shrinkage(single, 1:11, penalty = penalty_ridge(0.1)), "finite")
  expect_error(design(bigstatsr::FBM(11, 3, type = "integer")), "double")
  encoded <- bigstatsr::FBM.code256(11, 3, code = as.double(0:255))
  expect_error(design(encoded), "double")
})

test_that("a column larger than the block buffer retains all rows", {
  n <- 32771L
  x <- cbind(seq_len(n) %% 7, seq_len(n) %% 11)
  path <- withr::local_tempfile()
  writeBin(as.double(x), path)
  input <- file_matrix(path, n, 2)
  y <- 2 * x[, 1] + x[, 2]
  p <- penalty_ridge(0.1)
  fit <- shrinkage(input, y, penalty = p, intercept = FALSE)
  reference <- shrinkage(x, y, penalty = p, intercept = FALSE,
                         solver = "proximal_gradient")
  expect_equal(unname(coef(fit)), unname(coef(reference)), tolerance = 1e-6)
  expect_equal(predict(fit, input), predict(fit, x), tolerance = 1e-8)
})

test_that("raw file descriptors validate dimensions and offsets", {
  path <- withr::local_tempfile()
  writeBin(1, path)
  expect_error(file_matrix(path, 1.5, 1), "nrow")
  expect_error(file_matrix(path, 1, -1), "ncol")
  for (offset in c(-1, NA_real_, Inf, 0.25, 2^53)) {
    expect_error(file_matrix(path, 1, 1, offset = offset), "offset")
  }
})

test_that("a path fitted in memory predicts each point from a file", {
  x <- matrix(as.double((1:33 * 7) %% 13), 11)
  path <- withr::local_tempfile()
  writeBin(as.double(x), path)
  input <- file_matrix(path, 11, 3)
  penalties <- path_explicit(list(penalty_l1(0.1), penalty_l1(0.2)))
  fit <- shrinkage(x, 1:11, penalty = penalties)
  expect_equal(predict(fit, input), predict(fit, x), tolerance = 1e-8)
})

test_that("single precision files preserve their stored values in double arithmetic", {
  x <- matrix((1:33 * 7) %% 13 / 3, 11)
  x[1, 1] <- 2^-126
  path <- withr::local_tempfile()
  writeBin(as.double(x), path, size = 4, endian = "big")
  stored <- matrix(readBin(path, "double", 33, size = 4, endian = "big"), 11)
  check_buffered(file_matrix(path, 11, 3, endian = "big", type = "float"), stored)
})
