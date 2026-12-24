#' Describe a file of packed numeric values
#'
#' @param path Path to a binary file of consecutive numeric values.
#' @param nrow,ncol Numbers of observations and features.
#' @param layout Storage order. R writes matrices in column-major order.
#' @param endian Byte order of the stored values. Defaults to the host byte order.
#' @param offset Number of header bytes before the first value.
#' @param type Storage type. Use `"double"` or `"float"` for 64- or 32-bit
#'   floating-point values. Use `"integer"` for R integers written by
#'   `writeBin()`, where the minimum 32-bit integer represents `NA`.
#'   Types `"int8"` through `"int64"` and `"uint8"` through `"uint64"` treat
#'   all signed or unsigned integers as data. Values must be exactly
#'   representable in double precision.
#' @return A file descriptor for [shrinkage()] and `predict()`.
#' @details
#' Gaussian and binomial logit models support single fits, explicit and
#' automatic paths, and cross-validation. The solver reads one block at a
#' time with a buffer of at most 256 KiB. Each parallel fold has its own
#' buffer and up to 256 KiB of additional space to select rows. Observation
#' vectors, row indices and fitted paths remain in memory. Gaussian lasso
#' coordinate descent uses one scratch column per active fit and caches
#' active columns up to the `cache_bytes` limit in [shrinkage()].
#' Keep the file unchanged throughout fitting and prediction. A descriptor
#' contains a path and metadata, so it does not keep the file open.
#'
#' You can also pass a `bigstatsr::FBM` or a complete `bigmemory::big.matrix`
#' backed by one file. Both packages support floating-point and integer
#' storage. Shrinkage rejects their missing-value codes for signed integers
#' (the minimum value) and floats (`2^-126`). Raw bytes and unsigned integers
#' use their full range. Missing and nonfinite entries are unsupported. Flush pending writes
#' before fitting. Submatrices and separated columns are unsupported.
#'
#' Pass a `bigstatsr::FBM.code256` object directly to [shrinkage()] or
#' `predict()`. Each call uses the object's current 256-entry lookup table.
#' Stored byte `b` represents `x$code256[b + 1L]`. Unused entries may be
#' missing or infinite. Every value used by the matrix must be finite.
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
  offset = 0,
  type = c("double", "float", "integer", "int8", "uint8", "int16", "uint16",
           "int32", "uint32", "int64", "uint64")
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
      offset = as.double(offset),
      type = match.arg(type)
    ),
    class = "shrinkage_file_matrix"
  )
}

#' @export
dim.shrinkage_file_matrix <- function(x) x$dim

file_design <- function(x) {
  if (inherits(x, "shrinkage_file_matrix")) {
    if (is.null(x$type)) x$type <- "double"
    return(unclass(x))
  }
  if (inherits(x, "big.matrix")) {
    if (!requireNamespace("bigmemory", quietly = TRUE)) {
      stop("big.matrix input requires bigmemory", call. = FALSE)
    }
    info <- bigmemory::describe(x)@description
    if (!identical(info$sharedType, "FileBacked") || isTRUE(info$separated) ||
        info$nrow != info$totalRows || info$ncol != info$totalCols ||
        info$rowOffset[1L] != 0 || info$colOffset[1L] != 0 ||
        !info$type %in% c("double", "float", "integer", "short", "char", "raw")) {
      stop("expected a complete file-backed big.matrix in one file", call. = FALSE)
    }
    return(package_file(
      file.path(info$dirname, info$filename), info$nrow, info$ncol, info$type
    ))
  }
  if (inherits(x, "FBM") || inherits(x, "FBM.code256")) {
    if (!requireNamespace("bigstatsr", quietly = TRUE)) {
      stop("FBM input requires bigstatsr", call. = FALSE)
    }
    if (class(x)[1L] == "FBM.code256" && identical(x$type_chr, "unsigned char")) {
      code <- x$code256
      if (!is.numeric(code) || length(code) != 256L) {
        stop("expected 256 numeric values in the FBM code table", call. = FALSE)
      }
      descriptor <- unclass(file_matrix(x$backingfile, x$nrow, x$ncol))
      descriptor$type <- "code256"
      descriptor$code <- as.double(code)
      return(descriptor)
    }
    if (class(x)[1L] != "FBM" ||
        !x$type_chr %in% c("double", "float", "integer", "raw", "unsigned char", "unsigned short")) {
      stop("expected an FBM or an FBM.code256", call. = FALSE)
    }
    return(package_file(x$backingfile, x$nrow, x$ncol, x$type_chr))
  }
  NULL
}

package_file <- function(path, nrow, ncol, type) {
  descriptor <- unclass(file_matrix(path, nrow, ncol))
  descriptor$type <- switch(type,
    float = "float_na", char = "int8_na", short = "int16_na",
    raw = , "unsigned char" = "uint8", "unsigned short" = "uint16", type
  )
  descriptor
}
