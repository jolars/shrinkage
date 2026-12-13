# Gaussian SLOPE in R

Run the benchmark from the repository root with R 4.4 or later. The following
commands use a project-local R library and install Shrinkage with its published
Rust dependency. The runner requires SLOPE 2.2.0 or later and Datamonger for R.

```sh
mkdir -p .build/r-slope/library
export R_LIBS_USER="$PWD/.build/r-slope/library"
devenv shell -- Rscript -e 'install.packages(c("pak", "SLOPE"), repos = "https://cloud.r-project.org")'
devenv shell -- Rscript -e 'pak::pak("jolars/datamonger/packages/r")'
devenv shell -- task r:install
devenv shell -- task r:bench:slope -- .build/r-slope/results.csv
```

Use the same R library for installation and benchmarking. Datamonger caches raw
downloads in `datamonger-cache` next to the output CSV. Set `DATAMONGER_STORE`
to use an existing artifact store. The runner pins registry 1.12.0 and each
dataset version. The first run uses about 442 MiB of compressed artifacts,
including the test splits for datasets with predefined splits. The output CSV
records the checksums of the decoded datasets.

The runner warms up both packages, alternates the order of the five measured
repetitions, and evaluates each fit by recomputing its relative duality gap. It
writes the measurements and exits with an error if any fit exceeds the shared
gap target. The fractions of the null-model penalty were chosen in pilot runs to
keep fits between approximately one and 30 seconds on the benchmark machine.

To rerun one dataset, append `year`, `trim32`, or `e2006` to the command and use
a separate output CSV.

To refresh the vignette, copy the CSV from a complete three-dataset run to
`packages/r/vignettes/slope-fit-times.csv` and update the run environment in
`packages/r/vignettes/slope-benchmark.qmd`. The Quarto vignette renders that CSV
during `task r:build`.
