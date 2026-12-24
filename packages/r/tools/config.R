cargo <- Sys.getenv("CARGO", unset = Sys.which("cargo"))
rustc <- Sys.getenv("RUSTC", unset = Sys.which("rustc"))
for (tool in c(cargo, rustc)) {
  if (!nzchar(tool)) {
    stop("Shrinkage requires Cargo and rustc >= 1.84.")
  }
  version <- system2(tool, "--version", stdout = TRUE)
  if (
    utils::compareVersion(sub("^[^ ]+ ([0-9.]+).*", "\\1", version), "1.84") < 0
  ) {
    stop("Shrinkage requires Cargo and rustc >= 1.84, found ", version)
  }
  cat(version, sep = "\n")
}
windows <- .Platform$OS.type == "windows"
template <- if (windows) "src/Makevars.win.in" else "src/Makevars.in"
text <- readLines(template)
# The buffered adapter is available in development builds of LazyMatrix.
lazy <- Sys.getenv("SHRINKAGE_LAZYMATRIX")
buffered <- ""
if (nzchar(lazy)) {
  lazy <- normalizePath(lazy, winslash = "/", mustWork = TRUE)
  if (!file.exists(file.path(lazy, "Cargo.toml"))) {
    stop("SHRINKAGE_LAZYMATRIX must point to a LazyMatrix checkout.")
  }
  dir.create("src/.cargo", showWarnings = FALSE)
  writeLines(
    paste0("paths = [", encodeString(lazy, quote = '"'), "]"),
    "src/.cargo/buffered.toml"
  )
  buffered <- "--config .cargo/buffered.toml"
}
replacements <- list(
  "@BUFFERED@" = buffered,
  "@CARGO@" = shQuote(cargo, type = "sh"),
  "@RUSTC@" = shQuote(rustc, type = "sh"),
  "@NATIVE_LIBS@" = if (grepl("darwin", R.version$os)) {
    ""
  } else {
    "-ldl -lpthread -lm"
  },
  "@TARGET_DIR@" = if (windows) {
    tempfile("sr-", tmpdir = normalizePath(dirname(tempdir()), winslash = "/"))
  } else {
    "rust/target"
  }
)
for (key in names(replacements)) {
  text <- gsub(key, replacements[[key]], text, fixed = TRUE)
}
writeLines(text, sub("\\.in$", "", template))
