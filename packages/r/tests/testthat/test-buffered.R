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

test_that("FBM.code256 uses the current lookup table for fitting and prediction", {
  skip_if_not_installed("bigstatsr")
  codes <- matrix(c(0, 1, 127, 128, 254, 255)[(1:33 * 7 %% 13) %% 6 + 1], 11)
  table <- rep(NA_real_, 256)
  table[c(1, 2, 128, 129, 255, 256)] <- c(-2.5, 0, 0, 4.25, 9.5, 1.125)
  table[3] <- Inf
  x <- bigstatsr::FBM.code256(11, 3, code = table, init = codes)
  expect_equal(x[], matrix(table[codes + 1], 11))
  check_buffered(x, x[])
  fit <- shrinkage(x, 1:11, penalty = penalty_ridge(0.1))
  other <- x$copy(code = rev(as.double(0:255)))
  expect_equal(predict(fit, other), predict(fit, other[]), tolerance = 1e-8)
  for (missing in c(NA_real_, NaN, Inf, -Inf)) {
    invalid <- x$copy(code = replace(table, 256, missing))
    expect_error(shrinkage(invalid, 1:11, penalty = penalty_ridge(0.1)), "finite")
    expect_error(predict(fit, invalid), "nonfinite")
  }
})

test_that("FBM.code256 decodes the final partial block of a long column", {
  skip_if_not_installed("bigstatsr")
  n <- 32771L
  codes <- cbind(seq_len(n) %% 256, (seq_len(n) %% 7) * 40)
  table <- sin(0:255)
  x <- bigstatsr::FBM.code256(n, 2, code = table, init = codes)
  dense <- x[]
  y <- dense[, 1] + 2 * dense[, 2]
  p <- penalty_ridge(0.1)
  fit <- shrinkage(x, y, penalty = p)
  reference <- shrinkage(dense, y, penalty = p, solver = "proximal_gradient")
  expect_equal(unname(coef(fit)), unname(coef(reference)), tolerance = 1e-8)
  expect_equal(predict(fit, x), predict(reference, dense), tolerance = 1e-8)
  folds <- cv_options(foldid = seq_len(n) %% 3L + 1L)
  cv <- shrinkage(x, y, penalty = p, cv = folds)
  oracle <- shrinkage(dense, y, penalty = p, cv = folds, solver = "proximal_gradient")
  expect_equal(cv$fold_scores, oracle$fold_scores, tolerance = 1e-7)
})

test_that("integer files preserve raw values and recognize R integer NA", {
  x <- matrix((1:33 * 7) %% 13 - 2, 11)
  path <- withr::local_tempfile()
  writeBin(as.integer(x), path, size = 2, endian = "big")
  check_buffered(file_matrix(path, 11, 3, endian = "big", type = "int16"), x)
  writeBin(replace(as.integer(x), 19, NA_integer_), path)
  input <- file_matrix(path, 11, 3, type = "integer")
  fit <- shrinkage(x, 1:11, penalty = penalty_ridge(0.1))
  expect_error(shrinkage(input, 1:11, penalty = penalty_ridge(0.1)), "finite")
  expect_error(predict(fit, input), "nonfinite")
  x[19] <- -2^31
  expect_equal(predict(fit, file_matrix(path, 11, 3, type = "int32")), predict(fit, x))
})

test_that("bigmemory integer files respect signed missing values", {
  skip_if_not_installed("bigmemory")
  for (kind in c("char", "short", "integer", "raw")) {
    bm <- bigmemory::filebacked.big.matrix(
      11, 3, backingpath = withr::local_tempdir(), backingfile = "x.bin",
      descriptorfile = "x.desc", type = kind
    )
    x <- matrix((1:33 * 7) %% 13, 11)
    if (kind == "raw") x[1] <- 255 else x[1] <- -5
    suppressWarnings(bm[,] <- if (kind == "raw") as.raw(x) else as.integer(x))
    bigmemory::flush(bm)
    check_buffered(bm, x)
    if (kind != "raw") {
      suppressWarnings(bm[1, 1] <- NA_integer_)
      bigmemory::flush(bm)
      expect_error(shrinkage(bm, 1:11, penalty = penalty_ridge(0.1)), "finite")
    }
  }
})

test_that("ordinary integer FBMs keep unsigned endpoints and reject signed NA", {
  skip_if_not_installed("bigstatsr")
  for (kind in c("integer", "raw", "unsigned char", "unsigned short")) {
    x <- matrix((1:33 * 7) %% 13, 11)
    x[1] <- switch(kind, integer = -5, "unsigned short" = 65535, 255)
    fbm <- bigstatsr::FBM(11, 3, type = kind, init = x)
    check_buffered(fbm, x)
    if (kind == "integer") {
      fbm[1, 1] <- NA_integer_
      expect_error(shrinkage(fbm, 1:11, penalty = penalty_ridge(0.1)), "finite")
    }
  }
})

test_that("file-backed paths and cross-validation match fold-specific dense fits", {
  x <- matrix((1:123 * 7) %% 17, 41)
  y <- x[, 1] - 0.4 * x[, 2] + sin(1:41)
  file <- withr::local_tempfile()
  writeBin(as.integer(x), file)
  input <- file_matrix(file, 41, 3, type = "integer")
  folds <- cv_options(foldid = (1:41) %% 3 + 1L)
  for (p in list(path_explicit(list(penalty_l1(0.3), penalty_l1(0.1))),
                 path_auto(nlambda = 5, lambda_min_ratio = 0.1))) {
    dense <- shrinkage(x, y, penalty = p, cv = folds, solver = "proximal_gradient")
    fit <- shrinkage(input, y, penalty = p, cv = folds)
    expect_equal(fit$fold_scores, dense$fold_scores, tolerance = 1e-6)
    expect_equal(fit$selected_index, dense$selected_index)
    expect_equal(predict(fit, input), predict(dense, x), tolerance = 1e-6)
    path <- shrinkage(input, y, penalty = p)
    reference <- shrinkage(x, y, penalty = p, solver = "proximal_gradient")
    expect_equal(predict(path, input), predict(reference, x), tolerance = 1e-6)
  }
})

test_that("file-backed Gaussian coordinate descent handles single fits, paths and folds", {
  x <- matrix((1:123 * 7) %% 17, 41)
  y <- x[, 1] - 0.4 * x[, 2] + sin(1:41)
  file <- withr::local_tempfile()
  writeBin(as.integer(x), file)
  input <- file_matrix(file, 41, 3, type = "integer")
  fit <- function(x, penalty, cv = NULL) {
    shrinkage(x, y, penalty = penalty, cv = cv, solver = "coordinate_descent",
              tolerance = 1e-8)
  }
  single <- fit(input, penalty_l1(0.1))
  expect_identical(single$solver, "coordinate_descent")
  expect_equal(coef(single), coef(fit(x, penalty_l1(0.1))), tolerance = 1e-7)
  expect_lte(single$diagnostics$kkt_violation, 1e-8)
  folds <- cv_options(foldid = (1:41) %% 3 + 1L)
  for (p in list(path_explicit(list(penalty_l1(0.3), penalty_l1(0.1))),
                 path_auto(nlambda = 5, lambda_min_ratio = 0.1))) {
    expect_equal(coef(fit(input, p)), coef(fit(x, p)), tolerance = 1e-7)
    a <- fit(input, p, folds)
    b <- fit(x, p, folds)
    expect_equal(a$fold_scores, b$fold_scores, tolerance = 1e-7)
    expect_equal(a$fold_lambdas, b$fold_lambdas, tolerance = 1e-7)
    expect_equal(predict(a, input), predict(b, x), tolerance = 1e-7)
  }
  expect_error(fit(input, path_explicit(list(penalty_l1(1), penalty_ridge(0.1)))),
               "Gaussian loss and L1")
  expect_error(shrinkage(input, as.double(y > 0), loss_binomial(), penalty_l1(0.1),
                         solver = "coordinate_descent"), "Gaussian loss and L1")
})

test_that("file-backed folds preserve results across thread budgets", {
  x <- as.matrix(mtcars[c("wt", "hp", "disp")])
  file <- withr::local_tempfile()
  writeBin(as.double(x), file)
  input <- file_matrix(file, nrow(x), ncol(x))
  folds <- cv_options(nfolds = 3, seed = 12)
  for (solver in c("coordinate_descent", "proximal_gradient")) {
    for (p in list(path_explicit(list(penalty_l1(0.3), penalty_l1(0.1))),
                   path_auto(nlambda = 5, lambda_min_ratio = 0.1))) {
      fit <- function(n, bytes = 128 * 1024^2) {
        shrinkage(input, mtcars$mpg, penalty = p, cv = folds, solver = solver,
                  n_threads = n, cache_bytes = bytes)
      }
      expect_thread_agreement <- function(threaded, serial) {
        if (p$name == "auto") {
          # On Windows the log-spaced grid can differ by one ulp between
          # threads. Small duality gaps magnify the relative difference.
          expect_equal(threaded$relative_strengths, serial$relative_strengths,
                       tolerance = 4 * .Machine$double.eps)
          expect_equal(coef(threaded$path), coef(serial$path), tolerance = 1e-12)
          expect_equal(threaded$fold_scores, serial$fold_scores, tolerance = 1e-12)
          expect_equal(threaded, serial, tolerance = 1e-8)
        } else {
          expect_identical(threaded, serial)
        }
      }
      expect_thread_agreement(fit(2L), fit(1L))
      expect_identical(fit(1L, 0), fit(1L))
      if (solver == "coordinate_descent") {
        # One full column fits during refitting, but no training column
        # fits in half that budget while two folds run concurrently.
        expect_thread_agreement(fit(2L, 8 * nrow(x)), fit(1L, 0))
      }
      expect_error(fit(1L, -1), "cache_bytes")
    }
  }
})

test_that("file predictions accumulate from each intercept", {
  path <- withr::local_tempfile()
  writeBin(c(2^53, 2^53, 1, -1), path)
  file <- file_matrix(path, 2, 2)
  coefficients <- cbind(c(-2^53, 1, 1), c(2^53, -1, 2))
  expect_equal(predict_columns(file, coefficients), cbind(c(1, -1), c(2, -2)))
})
