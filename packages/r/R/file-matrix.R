#' Describe a file of packed doubles
#'
#' @param path Path to a binary file of consecutive 64-bit floating-point values.
#' @param nrow,ncol Numbers of observations and features.
#' @param layout Storage order. R writes matrices in column-major order.
#' @param endian Byte order of the stored values. Defaults to the host byte order.
#' @param offset Number of header bytes before the first value.
#' @return A file descriptor for [shrinkage()] and `predict()`.
#' @details
#' For a single Gaussian or binomial logit fit, supply a complete penalty.
#' The solver reads one block at a time with a buffer of at most 256 KiB.
#' Observation and coefficient vectors remain in memory. Keep the file unchanged
#' throughout fitting and prediction. A descriptor contains a path and metadata,
#' so it does not keep the file open.
#'
#' You can also pass a double `bigstatsr::FBM` or a complete double
#' `bigmemory::big.matrix` backed by one file directly. Flush pending writes
#' before fitting. Submatrices and separated columns are unsupported.
#' @examples
#' path <- tempfile()
#' x <- as.matrix(mtcars[c("wt", "hp")])
#' writeBin(as.double(x), path)
#' design <- file_matrix(path, nrow(x), ncol(x))
#' dim(design)
#' fit <- shrinkage(design, mtcars$mpg, penalty = penalty_ridge(0.1))
#' predict(fit, design)
#' unlink(path)
#' @export
file_matrix <- function(
  path, nrow, ncol,
  layout = c("column-major", "row-major"),
  endian = .Platform$endian,
  offset = 0
) {
  if (!is.character(path) || length(path) != 1L || is.na(path) || !nzchar(path)) {
    stop("path must be a nonempty file name", call. = FALSE)
  }
  if (!numeric_values(offset) || length(offset) != 1L ||
      offset < 0 || offset >= 2^53 || offset != floor(offset)) {
    stop("offset must be a nonnegative integer below 2^53", call. = FALSE)
  }
  structure(
    list(
      path = normalizePath(path, mustWork = TRUE),
      dim = c(count(nrow, "nrow", 0L), count(ncol, "ncol", 0L)),
      layout = match.arg(layout),
      endian = match.arg(endian, c("little", "big")),
      offset = as.double(offset)
    ),
    class = "shrinkage_file_matrix"
  )
}

#' @export
dim.shrinkage_file_matrix <- function(x) x$dim

file_design <- function(x) {
  if (inherits(x, "shrinkage_file_matrix")) return(unclass(x))
  if (inherits(x, "big.matrix")) {
    if (!requireNamespace("bigmemory", quietly = TRUE)) {
      stop("big.matrix input requires bigmemory", call. = FALSE)
    }
    info <- bigmemory::describe(x)@description
    if (!identical(info$sharedType, "FileBacked") || isTRUE(info$separated) ||
        info$nrow != info$totalRows || info$ncol != info$totalCols ||
        info$rowOffset[1L] != 0 || info$colOffset[1L] != 0 ||
        !identical(info$type, "double")) {
      stop("expected a complete file-backed double big.matrix in one file", call. = FALSE)
    }
    return(unclass(file_matrix(
      file.path(info$dirname, info$filename), info$nrow, info$ncol
    )))
  }
  if (inherits(x, "FBM") || inherits(x, "FBM.code256")) {
    if (!requireNamespace("bigstatsr", quietly = TRUE) ||
        class(x)[1L] != "FBM" || !identical(x$type_chr, "double")) {
      stop("expected a double bigstatsr FBM", call. = FALSE)
    }
    return(unclass(file_matrix(x$backingfile, x$nrow, x$ncol)))
  }
  NULL
}
