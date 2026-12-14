# Python benchmarks

## Lasso convergence

This comparison plots lasso convergence for shrinkage, scikit-learn, and skglm
on one dense Gaussian problem at one regularization strength. The horizontal
axis uses linear fit time, and the logarithmic vertical axis shows the
independently computed duality gap. Metewand runs the methods, evaluates their
answers, and retains the measurements. The authored Python documentation uses a
plot generated from a JSON snapshot of the completed run.

Install the Metewand CLI separately, using a revision that supports
`export --format json --require-complete`. The `benchmark` dependency group
installs the Metewand worker package from PyPI. Both use binding API version 1.

```sh
rustup toolchain install 1.98.0 --profile minimal
rustup run 1.98.0 cargo install --locked --git https://github.com/jolars/metewand \
  metewand
```

The CLI needs its own Rust 1.98 toolchain when built from source. Keep
shrinkage's pinned toolchain for the Python extension. An existing compatible
CLI also works: set `METEWAND=/absolute/path/to/metewand` to select it.

From the shrinkage repository root:

```sh
devenv shell -- task python:bench
```

The task rebuilds shrinkage in release mode, runs worker and analytic reference
checks, measures all three implementations within the same compute reservation,
and exports the results. Each run gets a new directory under
`.build/python-lasso/`. Keep that directory for the full Metewand results,
provenance, and exports. The documentation snapshot retains the dataset seed and
hash, plus every measured convergence point, including both the fit timer and
the executor's wall timer. Metewand rejects incomplete exports before writing
the snapshot. Successful retries can supply the selected measurements; full
attempt history remains in the retained run directory. The reporting code checks
the assumptions specific to this figure: shared data, one-thread execution, fit
timers, and enough measurements for its error bars.

The manifest fixes `dataset_seed` at `7363749798296254`, the NumPy seed derived
for the original experiment. This keeps the data unchanged when Metewand's
derived run seed changes with software or runner revisions. Experiment seed 42
still controls the benchmark's execution order.

The saved `docs/figures/lasso.json` is Metewand's `results.json` analysis
export. The report copies it directly, then plots selected observations with
complete metric dictionaries. Repetition counts and observation settings come
from that export. Package versions and the native-extension hash are recorded by
the workers outside the fit timer.

The `fresh_sequence` profile runs five repetitions per method, with increasing
iteration limits from 1 through 40. Each point starts a new model from zero
coefficients. Shrinkage sweeps its current working set and checks the full
problem every ten sweeps and at the iteration limit. Its initial working-set
budget uses the number of initial KKT violations, bounded between 10 and 64.
scikit-learn counts full coordinate sweeps. skglm's `Lasso` counts working-set
subproblems, each allowing up to 50,000 inner sweeps with Anderson acceleration.
It uses `p0=10`, `ws_strategy="subdiff"`, and `tol=1e-10`; its tolerance checks
the maximum subdifferential violation. Equal iteration limits do not imply equal
work across the solvers. An independent evaluator computes both the absolute
duality gap for plotting and its ratio to the null-model loss for stopping.
Metewand stops each profile when that ratio reaches `1e-8`. Early points with
larger gaps are valid observations. The reporting tests check that these points
survive export processing and that each plotted time belongs to its own fit.

Each marker shows the median time and gap at one iteration limit. Horizontal
error bars span the middle half of five timings. Lines connect the limits in
increasing order. These are separately timed fits from zero initialization.

The figure uses Metewand's in-worker timer around model construction and
`.fit()`. This includes input validation, copies required by each API, and
numerical fitting. Array loading, imports, independent evaluation, coefficient
extraction, and result serialization happen outside that timer. Metewand also
retains its primary `execute_only` wall time, which includes result conversion
and protocol work. Worker reuse avoids repeated imports. The discarded warm-up
also compiles skglm's Numba kernels before measurements. Compilation time is
excluded from the figure. Worker statistics retain Numba and llvmlite versions.

Redraw or check the saved figure without measuring anything:

```sh
uv run --locked --project packages/python --group benchmark python packages/python/benchmarks/report.py
uv run --locked --project packages/python --group benchmark python packages/python/benchmarks/report.py --check
```

`task python:bench:check` checks the reporting code and the saved figure without
taking new measurements.

Benchmark dependencies are optional development tools. Ordinary package installs
and documentation builds do not require them, the Metewand CLI, or a benchmark
run.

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
