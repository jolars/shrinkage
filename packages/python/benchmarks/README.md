# Python benchmarks

## CSR input

Use a release build on Linux. Run each index width in a fresh process so the
peak resident set size reflects a single case.

```sh
devenv shell -- uv run --no-sync --project packages/python python packages/python/benchmarks/csr_snapshot.py 32
devenv shell -- uv run --no-sync --project packages/python python packages/python/benchmarks/csr_snapshot.py 64
```

The benchmark reports the extension path and hash, the process memory peak
before and after the first prediction, and median time over seven calls. Each
call includes input validation, CSR conversion, multiplication, and returning
predictions to Python. The benchmark checks predictions against SciPy outside
the timed section.

## Lasso convergence

The benchmark compares Shrinkage, scikit-learn, skglm, and Celer on BRCA1,
Koussounadis2014, AqSolDB, and Rhee2006. The manifest pins version 1 of each
dataset and the materializer pins Datamonger registry 1.14.0 by SHA-256.
Datamonger downloads and verifies source data on first use. The report uses a
shared download cache at `.build/datamonger-python/` so subsequent runs can
reuse the verified files. The materializer applies the registered regression
task and records the source and decoded hashes alongside the shared centered and
standardized arrays.

The devenv shell supplies the Metewand CLI. The Python `benchmark` dependency
group installs the worker SDK, Datamonger, and the optional competitors. Set
`METEWAND=/absolute/path/to/metewand` to select another compatible CLI.

From the repository root:

```sh
devenv shell -- task python:bench
```

The task rebuilds Shrinkage in release mode, runs the benchmark tests and
analytic references, measures all implementations, and exports the results. The
full run and its attempt history stay in a new directory under
`.build/python-lasso/`. The report retains the Metewand analysis export at
`docs/figures/lasso.json`. It writes median times, median relative gaps, and
interquartile timing ranges to `docs/figures/lasso-curves.json` for the
documentation plots.

Each curve uses one-thread fits from zero at iteration limits 1, 2, 4, and so on
through 16,384. The evaluator computes an independent duality gap and stops a
profile when the gap divided by the null-model loss reaches `1e-8`. Celer and
skglm count working-set subproblems, while Shrinkage and scikit-learn count
coordinate sweeps. Use the gap and fit time to compare methods.

Metewand calibrates a time budget separately for each dataset. It uses 11 times
the fastest pilot that reaches the independent gap target, with a one-minute
ceiling. The budget counts cumulative executor wall time across the fresh fits
in each repetition. The plots use individual fit times and show censoring
counts. Controls with missing repetitions due to censoring are omitted from the
curve.

Refresh or check the saved curves without taking new timings.

```sh
uv run --locked --project packages/python --group benchmark python packages/python/benchmarks/report.py
devenv shell -- task python:bench:check
```

## Clustered lasso paths

`clustered_paths.py` checks the Shrinkage Python API on the shared grids for
dense Gaussian Koussounadis2014 and sparse logistic RCV1 (the LIBSVM training
split). Use the [clustlasso-cd path
trial](https://github.com/jolars/clustlasso-cd/blob/f3bc39d/hpc/README.md#run-the-clustered-lasso-path-trial)
environment with a release build of Shrinkage installed. Add the research
checkout's `experiments` directory to `PYTHONPATH` to use its materializer and
independent dual certificate.

```sh
export PYTHONPATH="/path/to/clustlasso-cd/experiments"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1
mkdir -p .build/paths
python packages/python/benchmarks/clustered_paths.py .build/paths/koussounadis2014 \
  --materialize koussounadis2014 > .build/paths/koussounadis2014.jsonl
python packages/python/benchmarks/clustered_paths.py .build/paths/rcv1 \
  --materialize rcv1 > .build/paths/rcv1.jsonl
```

For an existing materialized dataset, pass its directory with `data.json` and
the design and response artifacts. Each solver uses the same prepared design,
free intercept, and ordered penalties at all three targets (`1e-4`, `1e-5`, and
`1e-6`). Both run with safe zero screening and ever-active working sets. For
strength $s$ and $p$ features the L1 strength is $s/2$ and the fusion strength
is $s/[2(p - 1)]$ per unordered pair. The timer covers penalty and solver setup,
the binding's input copies, and the complete warm fit. Loading, grid
preparation, and independent certification run outside the timer.

The output contains one JSON record per solver and target, with the input
checksum, exact grid, native extension checksum, and per-point status and work
counters. It reports the independent gap divided by the greater of 1 and the
primal objective, as in the research benchmark. It also reports the gap divided
by the null loss, the scale Shrinkage uses for stopping. A run exits
unsuccessfully if the benchmark certificate misses its target at any point,
after recording the point diagnostics.

## Clustered lasso convergence

Regenerate the four clustered lasso plots with a release build of Shrinkage.

```sh
devenv shell -- task python:bench:clustered
```

The runner uses Datamonger registry 1.14.0. It records the dataset versions,
artifact digests, and prepared input and native extension hashes with the plot
data.

## Lasso cross-validation

From the repository root, run the release comparison and refresh the [Python
cross-validation guide](../docs/cross-validation.md).

```sh
devenv shell -- task python:bench:cv
```

The task uses a separate Python 3.13 environment under `.build/python-cv-env`.
It installs scikit-learn 1.8.0 there because Celer 0.7.4 passes the `n_alphas`
argument that scikit-learn 1.9 removed. For reproducible parallel timing, run on
an idle machine with at least eight physical cores. On Linux, use `taskset` to
select one logical CPU per physical core.

The [Metewand manifest](../cross-validation.yaml) defines the datasets, folds,
alpha grids, solver controls, and worker budgets. For each of three repetitions,
Metewand fits fresh CV paths at progressively tighter tolerances. An independent
worker reads the actual coefficient paths, recomputes validation scores, and
checks the duality gap at every fold and full-data fit. Each repetition ends
when the largest relative gap reaches `1e-6` or the profile reaches its limit.
Warm starts still apply between alphas within an individual call. The profile
follows the structure of the [SLOPE path
benchmark](https://github.com/jolars/slope-package-paper/tree/f68beb33bdacc828b63aa77cbbd3a3f18ae50c0c/benchmarks/path).

The report uses the implementation clock. It includes the native CV call and
keeps result serialization and independent evaluation outside that clock.
Metewand also retains executor wall time and charges it against each profile's
one-minute budget. The report retains individual points, including gaps above
the target. A timing appears in the guide when all three repetitions reach the
target.

The full run and its export stay under `.build/python-cv/`. The guide links to a
summary with the individual timings, gaps, and environment information. Use
`METEWAND=/path/to/metewand` to select another compatible CLI. In the prepared
benchmark environment, run a small synthetic comparison or regenerate the guide
from a retained export.

```sh
python packages/python/benchmarks/cross_validation_report.py --experiment smoke
python packages/python/benchmarks/cross_validation_report.py --snapshot /path/to/analysis/results.json --publish
```
