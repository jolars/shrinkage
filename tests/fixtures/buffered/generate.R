# Run from the repository root with bigmemory and bigstatsr installed.
# Both packages write native-endian doubles. Keep the fixtures portable.
stopifnot(.Platform$endian == "little")
dest <- "tests/fixtures/buffered"
x <- outer(1:11, 3:5, function(i, j) (i * j) %% 13)
storage.mode(x) <- "double"

# Reopen the descriptors before checking the backing files. The descriptors
# contain local paths and are only needed while generating the fixtures.
bm <- bigmemory::filebacked.big.matrix(
  nrow(x), ncol(x), type = "double", separated = FALSE,
  backingpath = tempdir(), backingfile = "design.bin",
  descriptorfile = "design.desc"
)
bm[,] <- x
bigmemory::flush(bm)
bm <- bigmemory::attach.big.matrix(file.path(tempdir(), "design.desc"))
info <- bigmemory::describe(bm)@description
stopifnot(
  info$sharedType == "FileBacked", !info$separated, info$type == "double",
  all(info$rowOffset == c(0, nrow(x))), all(info$colOffset == c(0, ncol(x))),
  info$totalRows == nrow(x), info$totalCols == ncol(x), identical(bm[,], x)
)

fbm <- bigstatsr::FBM(nrow(x), ncol(x), type = "double", backingfile = tempfile())
fbm[,] <- x
fbm$save()
fbm <- bigstatsr::big_attach(fbm$rds)
stopifnot(fbm$type_chr == "double", identical(fbm[,], x))

copy_payload <- function(path, name) {
  stopifnot(
    file.size(path) == length(x) * 8,
    identical(readBin(path, "double", length(x)), as.vector(x)),
    file.copy(path, file.path(dest, name), overwrite = TRUE)
  )
}
copy_payload(file.path(info$dirname, info$filename), "bigmemory.bin")
copy_payload(fbm$backingfile, "bigstatsr.bk")
