# Linux process counters include the read of /proc/self/io itself.
io <- function() {
  # A raw connection avoids R probing and reopening the file as text.
  con <- file("/proc/self/io", "rb", raw = TRUE)
  on.exit(close(con))
  data <- readBin(con, "raw", 1024L)
  lines <- strsplit(rawToChar(data), "\n", fixed = TRUE)[[1]]
  field <- function(name) as.numeric(sub(".*: ", "", grep(name, lines, value = TRUE)))
  c(bytes = field("^rchar:"), calls = field("^syscr:"),
    disk = field("^read_bytes:"), length = length(data))
}
