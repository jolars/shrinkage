# Benchmarking Shrinkage

Read the selected source and manifest before running it. Commands below run from
the repository root. Use the smallest harness that answers the question.

## Select an existing harness

  | Question                                                       | Starting point                                                                                                           |
  | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ |
  | Complete dense and CSC Gaussian lasso fits                     | `benches/lasso.rs`                                                                                                       |
  | Residual and Gram updates on tall dense Gaussian designs       | `benches/lasso_gram.rs` and `benches/hybrid_gram.rs`                                                                     |
  | Python lasso versus scikit-learn at common accuracy            | `packages/python/benchmarks.yaml`, `packages/python/benchmarks/lasso.py`, and `packages/python/benchmarks/report.py`     |
  | Working-set work and screening costs                           | `benches/working_sets.rs` and `benches/screening.rs`                                                                     |
  | Weighted coordinate IRLS versus proximal fitting               | `benches/irls.rs` and `benches/hybrid_irls.rs`                                                                           |
  | Warm paths versus independent cold fits                        | `benches/hybrid_paths.rs` and path tests                                                                                 |
  | Native products, normalized products, and vector bridge copies | `benches/proximal.rs` and `benches/proximal_buffers.rs`                                                                  |
  | Complete clustered, chain-fused, or SLOPE hybrid fits          | `benches/clustered_lasso.rs`, `benches/chain_fused_lasso.rs`, and `benches/slope_hybrid.rs`                              |
  | Proximal and hybrid fits for overlapping infinity groups       | `benches/group_linf.rs`                                                                                                  |
  | Exact and approximate TV fits on Datamonger datasets           | [Graph and hypergraph TV on real data](tv_pdhg/README.md)                                                                |
  | Proximal maps and penalty composition                          | `benches/slope.rs`, `benches/group_lasso.rs`, `benches/scaled.rs`, `benches/masked.rs`, and `benches/row_composition.rs` |
  | Fit allocations, reusable buffers, and peak live heap          | The corresponding `benches/*_heap.rs` harness                                                                            |

`Taskfile.yml` provides `bench:*` tasks, including buffer, path, and heap
checks. Not every executable in `benches/` uses Criterion. Inspect `Cargo.toml`
for required features and the source for filtering support. Do not use all
features for timing unless that exact configuration is the workload under
investigation.

For a focused lasso run:

```sh
devenv shell -- \
  cargo bench --locked --no-default-features \
  --bench lasso -- 'lasso_1024x64/dense' --exact
```

The lasso harness constructs data before timing, then measures complete fitting,
including Rust input validation and preprocessing. It verifies convergence
before timing. Criterion filters, batching, and black-box inputs do not
establish that competing harnesses charge equivalent setup or teardown.

Use separate checkouts and target directories for historical builds. Keep raw
Criterion estimates and exact build identities. Prebuild contestants and
alternate measurement order when drift could obscure a small effect. Keep the
whole paired comparison in one session. Complete preparation before timing.
Avoid measuring debug builds, tracing observers, or a copied implementation of
the suspected production kernel.

## Dense SIMD

```sh
devenv shell -- cargo bench --locked --no-default-features \
  --bench dense_simd
```

The benchmark alternates LazyMatrix's automatic and portable SIMD policies on
the same dense inputs. Each sample reports the mean time per fit across five
fits, including preprocessing. Before timing, the harness recomputes objectives
and checks the Lasso KKT conditions and the SLOPE proximal-gradient mapping. The
policy applies to the input matrix. Raw workspace updates use LazyMatrix’s
automatic dispatch independently of the input policy.

## Full scans and single columns

Run the [binary read benchmark](buffered_reads.rs) on Linux with procfs. Use an
available logical CPU in place of CPU 4 if necessary.

```sh
devenv shell -- taskset -c 4 cargo --config 'paths=["../lazymatrix"]' bench \
  --locked --no-default-features --features experimental-block-reader \
  --bench buffered_reads
```

[Results for all 22 cases](buffered_reads.tsv) use LazyMatrix `087ccc6` and the
Shrinkage core at `c1ad2cf`, Rust 1.100.1, the optimized bench profile, an AMD
Ryzen 7 8700G, Linux 6.18.66 and ext4. Each file holds 8 MiB of little-endian
doubles. The row-major and column-major files encode identical values. These
measurements cover warm page-cache reads on one thread. They exclude file
creation, opening, allocation, verification and solver work.

  | Shape       | File order | Aligned scan (µs) | Direct column (µs) | Gather column (µs) |
  | ----------- | ---------- | ----------------: | -----------------: | -----------------: |
  | 8192 by 128 | Row        |            321.72 |            6301.34 |             294.51 |
  | 8192 by 128 | Column     |            289.77 |               2.17 |                  — |
  | 2048 by 512 | Row        |            321.43 |            1448.87 |             292.20 |
  | 2048 by 512 | Column     |            295.54 |               1.03 |                  — |

- **Scan** uses `BufferedMatrix::scan` with a 256 KiB buffer. Each aligned scan
  takes 32 reads. Changing the tall row-major case from 256 by 128 to 8192 by 4
  raises that count to 262,144 for the same payload.
- **Direct column** uses `ReadBlock` to fill an output vector. A full
  column-major request takes one read. Splitting it into 256-row requests takes
  32 or 8 reads. Row-major input needs one read per row either way.
- **Gather column** reads complete rows into a 256 KiB buffer and copies the
  chosen entries into the output vector. This cut elapsed time by about 21 and 5
  times compared with direct row-major requests. It also transferred 128 and 512
  times as many bytes. Cold files and wider designs can change that trade-off.
  Prefer direct reads for column-major working sets. For row-major input,
  consider collecting several active columns during one scan before choosing a
  caching or conversion policy.

Each of nine rounds rotates the case order. Each sample runs in a fresh process
and checks every requested value against its coordinates before timing. The
table shows medians per operation. The TSV includes quartiles. Each sample times
eight aligned scans or one misaligned scan. Column samples use eight distinct
indices per round, repeating that sequence 16 times for short column-major
reads. A second run reproduced all byte and read counts. Aligned scan medians
varied by up to 17% between runs.

The benchmark subtracts the counter read itself from Linux `/proc/self/io`
`rchar` and `syscr` deltas and checks the byte count against the requested
payload. These measure bytes returned to the process and read calls. They
exclude seeks and cannot establish physical disk traffic. The TSV reports the
largest worker peak RSS (`VmHWM`) across rounds, including startup and
verification. It also reports the exact combined size of the block and output
buffers. Peak RSS stayed below 2.8 MiB, with up to 320 KiB of buffers.

## File-backed cross-validation in R

The [R benchmark](buffered_cv.R) times a complete call to `shrinkage()` with
five shuffled folds and eight automatic L1 strengths down to 10% of each
training path's anchor. It includes validation, preprocessing, fold fitting,
scoring, the full-data refit and R result construction. It excludes data
generation, file writes, package startup, explicit garbage collection and
correctness checks. All inputs use double precision, proximal gradient with a
mapping tolerance of `1e-6`, and one thread. The same seed, responses, folds and
normalization apply to all layouts within each case.

Build the R package with the local LazyMatrix checkout as described in the [R
README](../packages/r/README.md#installation). Run from the repository root in
`devenv shell` with that package on the R library path. Replace CPU 4 with an
available CPU.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for workload in '8192 128 gaussian' '2048 512 gaussian' '8192 128 binomial'
do
  taskset -c 4 Rscript benches/buffered_cv.R $workload 6 all
  taskset -c 4 Rscript benches/buffered_cv.R $workload 0 all
done
```

The arguments are rows, columns, response family, rounds and layout. Use `all`
for the dense comparison or isolate `dense`, `column` or `row` for profiling.
Each layout gets one warmup. Timing rounds rotate the first layout and report
shape, family, layout, round, elapsed seconds, user and system CPU seconds,
maximum absolute fold score difference from the first layout, selected index and
total iterations in the full-data refit.

Setting rounds to zero triggers a separate Linux diagnostic fit per layout.
After the first four fields it reports read calls, bytes returned, storage bytes
charged to the process, maximum fold score difference, maximum absolute
objective error, maximum KKT residual and maximum duality gap. The script
corrects `/proc/self/io` for the counter reads. Counts include small runtime
reads, including CPU limits. The dense control made 12 calls for 135 bytes. The
benchmark independently recomputes the objective, a feasible dual bound and L1
optimality conditions for every full-data path point using the original matrix
and population standard deviations.

### Cross-validation results

[Timings and counters](buffered_cv.tsv) use Shrinkage `2c32450`, LazyMatrix
`ccaf700`, R 4.6.1 and Rust 1.100.1 in the R package's release build on an AMD
Ryzen 7 8700G, Linux 6.18.66 and ext4. Each file holds 8 MiB. The table shows
median elapsed seconds over six rounds. The TSV includes the range.

  | Loss     | Shape       | Dense | Column-major | Row-major | Column-major GiB read |
  | -------- | ----------- | ----: | -----------: | --------: | --------------------: |
  | Gaussian | 8192 by 128 | 0.684 |        1.385 |     1.518 |                  8.91 |
  | Gaussian | 2048 by 512 | 0.706 |        1.612 |     1.756 |                 10.50 |
  | Binomial | 8192 by 128 | 3.051 |        6.041 |     6.675 |                 36.91 |

The files were warm in the page cache. Linux charged zero storage bytes to the
process. Column-major reads returned the equivalent of about 1,141, 1,344 and
4,725 full files respectively. A fold selects scattered rows, so bounded
read-ahead often spans nearly the full file even though only selected
observations enter the products. The binomial refit took 373 iterations across
its eight points versus 57 for Gaussian on the same shape. All layouts selected
the same point in each case. Fold scores differed by at most `4.5e-16`, refit
objectives agreed with independent evaluations within `3.6e-14`, and all refit
KKT residuals were below `1e-6`.

### Where the scans occur

A separate gperftools CPU profile of the 8192 by 128 Gaussian case sampled at
500 Hz for one warmup and two fits per layout. Of 2,241 column-major samples
with a native cross-validation frame, 2,146 (96%) included
`iterate_with_workspace`. Forward products accounted for 53% and transpose
products for 42%. Of 1,287 samples in `read_block`, 1,244 occurred within solver
iterations. These inclusive shares overlap.

The row-selection reader itself accounted for 843 samples (38%) in column-major
order and 1,118 of 2,400 (47%) in row-major order, excluding callees.

To reproduce the profile, set `PROFILER_LIB` to gperftools' `libprofiler.so` and
run the following in the same shell. Inspect each profile with a
gperftools-compatible pprof reader. Filter to stacks containing `cross_validate`
in the Shrinkage extension to exclude R startup and setup.

```sh
export CPUPROFILE_FREQUENCY=500
for layout in column row dense
do
  PROFILE_FILE="$layout.prof" taskset -c 4 Rscript -e '
    dyn.load(Sys.getenv("PROFILER_LIB"))
    invisible(.C("ProfilerStart", c(charToRaw(Sys.getenv("PROFILE_FILE")), as.raw(0))))
    source("benches/buffered_cv.R")
    invisible(.C("ProfilerStop"))
  ' 8192 128 gaussian 2 "$layout"
done
```

### Direct products over selected rows

With LazyMatrix `26ba05a`, products use selected entries of each source block
directly. The [repeat measurements](buffered_cv_direct.tsv) use the same
Shrinkage solver, workloads and machine. The table reports median seconds and
the reduction in elapsed time from the packed baseline. One binomial round
shared the benchmark CPU with another process. We repeated that round in a fresh
process after warmup.

  | Loss     | Shape       | Dense | Column-major | Reduction | Row-major | Reduction |
  | -------- | ----------- | ----: | -----------: | --------: | --------: | --------: |
  | Gaussian | 8192 by 128 | 0.688 |        1.084 |       22% |     0.991 |       35% |
  | Gaussian | 2048 by 512 | 0.708 |        1.372 |       15% |     1.171 |       33% |
  | Binomial | 8192 by 128 | 3.054 |        4.710 |       22% |     4.615 |       31% |

Read counts, bytes, selected indices, refit iterations and reported accuracy
matched the baseline. In the repeated Gaussian profile, the selection reader's
`read_block` accounted for 7 of 1,828 column-major samples and 1 of 1,596
row-major samples excluding callees. No sampled solver iteration called that
packing method. Forward and transpose products still accounted for 57% and 37%
of column-major samples respectively.

### Comparing R solvers on the same backing file

The [solver benchmark](biglasso_cv.R) passes the same column-major double
`bigmemory::filebacked.big.matrix` to both packages. Install bigmemory and
biglasso alongside Shrinkage. From the repository root, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for workload in '8190 128 gaussian' '2045 512 gaussian' '8190 128 binomial'
do
  taskset -c 4 Rscript benches/biglasso_cv.R $workload 6
done
```

Both calls use the same five equal folds and eight log-spaced L1 penalties from
0.8 to 0.08 for Gaussian regression and 0.12 to 0.012 for binomial regression.
These fixed paths differ from the automatic paths above. The scores are mean
squared error and binomial deviance. The benchmark warms each call once,
alternates call order and times complete single-threaded CV calls including the
full-data fit. It checks results outside the timed interval.

Shrinkage uses proximal gradient at tolerance `1e-6`. biglasso uses coordinate
descent with `eps = 1e-12` and sequential strong rules (`screen = "SSR"`). The
stopping criteria differ. In a 1020 by 32 Gaussian pilot, the default adaptive
screen gave a first-point KKT residual of 0.0033. With SSR the maximum over that
path fell below `6e-10`.

[Results](biglasso_cv.tsv) use bigmemory 4.6.6 and biglasso 1.7.2 on the same
machine with LazyMatrix `26ba05a`. Times are medians in seconds over six rounds.
We reran the tall Gaussian case after a CPU scheduling conflict.

  | Loss     | Shape       | Shrinkage | biglasso | Time ratio |
  | -------- | ----------- | --------: | -------: | ---------: |
  | Gaussian | 8190 by 128 |     1.851 |    0.592 |        3.1 |
  | Gaussian | 2045 by 512 |     0.972 |    0.574 |        1.7 |
  | Binomial | 8190 by 128 |     6.094 |    0.708 |        8.6 |

Both packages chose the last penalty in every case. Maximum absolute differences
were below `1.7e-6` for mean CV scores, `7.1e-6` for coefficients and `6.5e-12`
for independently evaluated full-data objectives. Full-data KKT residuals were
below `1e-6` for both packages. The TSV also reports timing ranges and maximum
duality gaps. The script prints shape, family, round, elapsed seconds for each
package, selected index and the seven error columns in TSV order.

These small, warm files and three-signal models favor methods that can skip
inactive columns. The ratios include solver, screening and storage access costs.

### File-backed Gaussian lasso working sets

The [coordinate descent runs](biglasso_cv_coordinate.tsv) use LazyMatrix
`84e7599` and the same Gaussian workloads, warmup, hardware and biglasso
settings as above. Shrinkage uses a KKT tolerance of `1e-6` and reads one column
per coordinate update. Each full check refreshes the residual and checks all
features. There is no Gram or active-column cache.

  | Shape       | Proximal gradient (previous run) | Coordinate descent | biglasso (paired run) |
  | ----------- | -------------------------------: | -----------------: | --------------------: |
  | 8190 by 128 |                            1.851 |              0.217 |                 0.576 |
  | 2045 by 512 |                            0.972 |              0.248 |                 0.560 |

The table shows median elapsed seconds over six rounds. Both coordinate solvers
chose the last penalty. Maximum absolute differences were below `5.1e-8` for
mean CV scores, `3.6e-10` for coefficients and `2.3e-16` for full-data
objectives. These small warm-cache cases include R overhead. Dense solutions,
cold storage or row-major files can change the ranking.

To repeat the comparison, pass the solver name as the final argument. The second
loop measures reads on the original automatic paths.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for workload in '8190 128 gaussian' '2045 512 gaussian'
do
  taskset -c 4 Rscript benches/biglasso_cv.R $workload 6 coordinate_descent
done
for workload in '8192 128 gaussian' '2048 512 gaussian'
do
  taskset -c 4 Rscript benches/buffered_cv.R $workload 0 column coordinate_descent
done
```

For the two automatic paths, Linux reported 20,592 and 66,620 reads returning
2.08 and 2.09 GiB respectively, down from 8.91 and 10.50 GiB with proximal
gradient. Both runs charged zero storage bytes. A separate 500 Hz profile of the
taller case with one warmup and ten fits recorded 853 of 1,212 native CV samples
(70%) inside `check_full`. Use the profiler command above with
`8192 128 gaussian 10 column coordinate_descent` and filter stacks to
`cross_validation::buffered::run`.

### Paired primal and dual correlations

A full Gaussian lasso check can compute the residual and dual certificate
correlations in one scan. The two sums remain independent because centering the
certificate changes its entries. A fixed-intercept fit still reuses a single
product when the scaled residual preserves the information needed for the KKT
check.

The baseline uses Shrinkage `7a56334` with LazyMatrix `84e7599`. The paired
build uses LazyMatrix `6611856`. Both use the same release settings and
warm-cache workloads as above. Run the automatic-path loop above with
`4 column coordinate_descent` for timing and zero rounds for counters. For each
shape, run the baseline, paired build, paired build and baseline in separate
processes with one warmup each. Times are median milliseconds over eight fits
with the observed range in parentheses.

  | Shape       | Separate scans | Paired scan   | Read calls before and after | GiB returned before and after |
  | ----------- | -------------: | ------------: | --------------------------: | ----------------------------: |
  | 8192 by 128 |  218 (217–219) | 179 (178–182) |            20,592 to 14,448 |                  2.08 to 1.33 |
  | 2048 by 512 |  244 (243–246) | 200 (200–200) |            66,620 to 47,580 |                  2.09 to 1.31 |

Elapsed time fell by 18% on both shapes. Linux charged zero storage bytes. The
serialized fold scores, fold penalties, selected indices, full-data coefficients
and refit diagnostics matched byte for byte. Repeating the tall-case profile
gave 645 of 1,025 native CV samples (63%) in full checks.

The [repeated comparison with biglasso](biglasso_cv_paired.tsv) uses the same
explicit penalties and six-round command as the previous coordinate descent
comparison. Median times were 178 versus 574 ms on 8190 by 128 and 197 versus
559 ms on 2045 by 512. The selected indices and all seven accuracy measures
matched the earlier comparison.

### Reusing correlations at warm starts

When a buffered Gaussian lasso path advances from a converged fit, the
coefficients and residual are unchanged. The initial check uses the previous
full correlations to recompute the new penalty's KKT violations, dual
certificate, duality gap and screening bounds. Checks after updates still read
the matrix. The `full_checks` counter includes checks that reuse correlations.
With eight penalties, five folds and a refit, this saves 42 scans when all
points converge.

The baseline uses Shrinkage `1cf50d2`. Both release builds use LazyMatrix
`6611856`. The table follows the paired-scan protocol above, including the same
interleaved order, eight timed fits per build, warm files and separate counter
runs. Times are median milliseconds with ranges in parentheses.

  | Shape       | Paired scan     | With reuse    | Read calls before and after | GiB returned before and after |
  | ----------- | --------------: | ------------: | --------------------------: | ----------------------------: |
  | 8192 by 128 | 179.5 (179–183) | 132 (131–133) |            14,448 to 11,664 |                  1.33 to 1.00 |
  | 2048 by 512 |   197 (196–198) | 151 (150–151) |            47,580 to 39,416 |                  1.31 to 0.98 |

Elapsed time fell by 26% and 23% respectively. Linux charged zero storage bytes.
Serialized fold scores, fold penalties, selected indices, full-data coefficients
and refit diagnostics matched byte for byte. The repeated tall-case profile
attributed 368 of 751 native CV samples (49%) to full checks.

In the [six-round comparison with biglasso](biglasso_cv_warm_start.tsv) on the
same explicit paths as above, median times were 131 versus 575.5 ms on 8190 by
128 and 147 versus 559 ms on 2045 by 512. The selected indices and all seven
reported accuracy measures matched the paired-scan results.

### Larger Gaussian designs with more active predictors

The [large-design runs](biglasso_cv_large.tsv) use Shrinkage `2f62de9`,
LazyMatrix `6611856` and biglasso 1.7.2. The release build, single-thread
settings, CPU, solver tolerances and alternating call order match the
working-set comparison above. Each case uses one warmup per solver and four
timed rounds. From the repository root, run

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for workload in '16000 1024 3' '16000 1024 102' '16000 1024 512' \
                '8000 2048 205' '40000 1024 102'
do
  set -- $workload
  taskset -c 4 Rscript benches/biglasso_cv.R "$1" "$2" gaussian 4 coordinate_descent "$3"
done
```

The optional sixth argument sets the number of nonzero generating coefficients
`k`. All design entries are independent standard normal draws. The first `k`
columns in a random permutation receive random signs and magnitude
`sqrt(1.89 / k)`. This holds the population signal variance at 1.89 with unit
noise variance. At a fixed shape, changing `k` preserves the matrix, signs,
noise and fold assignments. Both solvers use the same eight log-spaced penalties
from 0.8 to 0.04 times the coefficient magnitude. Absolute penalties therefore
vary with `k`. The three-signal control uses this same rule.

The script independently checks each solver's full-data path after warmup. It
verifies that each timed fit reproduces the warmup coefficients, mean scores and
selected index exactly. The five extra output fields give `k`, then the number
of nonzero slopes for Shrinkage and biglasso at the selected penalty and again
at the smallest penalty. The intercept is excluded.

Median five-fold CV times include the full-data fit. The files occupy 125 MiB
for the first four cases and 312.5 MiB for the last. Each shape uses one seeded
design with a warm file cache.

  | Shape         | Signals | Selected slopes | Shrinkage (s) | biglasso (s) |
  | ------------- | ------: | --------------: | ------------: | -----------: |
  | 16000 by 1024 |       3 |               3 |         2.038 |        1.875 |
  | 16000 by 1024 |     102 |             380 |         6.723 |        6.441 |
  | 16000 by 1024 |     512 |             840 |        14.822 |       17.191 |
  | 8000 by 2048  |     205 |             542 |        11.554 |       14.341 |
  | 40000 by 1024 |     102 |             369 |        16.747 |       10.325 |

On the same 16000 by 1024 matrix, biglasso took less time with 3 and 102
signals. Shrinkage took 14% less time with 512 signals. At about 10% signal
density, Shrinkage took 19% less time on the widest design and 62% more on the
tallest. The paths also differed in how many slopes entered the model. At the
weakest penalty, the widest design had 1499 nonzero slopes and the tallest had 369.

Both solvers selected the same penalty and the same number of slopes in each
case. The three-signal control and the tallest case selected the weakest penalty
on the grid. Across all paths, the largest absolute differences were 2.07e-7 in
mean CV error, 8.92e-7 in coefficients and 1.45e-11 in objective value (rounded
up).

### CPU profiles of the 40000 by 1024 case

On Linux, set `PROFILER_LIB` to gperftools' `libprofiler.so` and use the same
release builds and thread settings as above. Profiling requires one round. The
script writes separate profiles after warmup and reports process times and Linux
I/O counters on stderr. Use the unprofiled runs above for timings.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
profiles=$(mktemp -d)
BIGLASSO_CV_PROFILE_DIR="$profiles" CPUPROFILE_FREQUENCY=500 \
  taskset -c 4 Rscript benches/biglasso_cv.R 40000 1024 gaussian 1 coordinate_descent 102
```

Read `shrinkage.prof` and `biglasso.prof` in that directory with a
gperftools-compatible reader and the matching package symbols. The table uses
all samples in each profile. Inclusive counts combine the training folds and
full-data refit. Nested rows overlap.

  | Solver    | Operation                                               | Samples | Share |
  | --------- | ------------------------------------------------------- | ------: | ----: |
  | Shrinkage | Coordinate sweeps (`advance`)                           |    4425 | 53.6% |
  | Shrinkage | Column loads inside sweeps                              |    3760 | 45.5% |
  | Shrinkage | Full checks (`check_full`)                              |    1785 | 21.6% |
  | Shrinkage | Paired correlations (`paired_dots`)                     |    1622 | 19.6% |
  | Shrinkage | Residual updates (`add_scaled_checked_avx2`)            |     281 |  3.4% |
  | biglasso  | Gaussian path inner loop (`cdfit_gaussian_lambda_core`) |    2737 | 52.5% |
  | biglasso  | Residual updates (`update_resid`)                       |     907 | 17.4% |
  | biglasso  | Residual correlations (`crossprod_resid`)               |     649 | 12.4% |
  | biglasso  | KKT scans (`check_kkt_set`)                             |     599 | 11.5% |

All 8258 Shrinkage samples and 4976 of 5215 biglasso samples reached the
respective native extension. Shrinkage used 11.513 s of user CPU and 5.003 s of
system CPU. biglasso used 10.427 s and 0.005 s. Neither process incurred storage
reads. Shrinkage read 106.94 GiB through read calls. Linux's read-call counters
exclude biglasso's memory-mapped matrix accesses.

Each buffered coordinate visit loads a contiguous column before computing its
dot product and any residual update. Of the 3760 column-load samples inside
sweeps, 2264 were directly in `SelectedRows::read_block` and 1424 were in stacks
containing `File::read`. The former includes gathering the training rows into
the column buffer. biglasso indexes the mapped column directly in both
operations. The largest measured cost within Shrinkage's sweeps was repeatedly
loading those columns, at 85% of sweep samples.

### Read-only mapping on the tall Gaussian design

This experiment used an isolated build of Shrinkage `061d7fa` with LazyMatrix
`1eb7f44`. The ordinary R package still uses file reads. The experiment relied
on exclusive control of the private benchmark file. A writable `big.matrix`
alias could otherwise change the file during a fit and violate the safety
contract of the Rust mapping.

To reproduce the experiment, use a temporary source tree and private R library.
Point the core's LazyMatrix dependency at the local checkout and enable its
`mmap` feature alongside `faer_v0_24`. In the R binding's `FileDesign::open`,
convert only the double reader with `into_mapped()` after opening it, before
boxing it. The benchmark build allowed this single unsafe call in the temporary
binding. Regenerate its Cargo lockfile, build in release mode and run the
four-round comparison and separate profile above with the private library first
on the R library path. The fixture writer finishes before either solver starts.
No process changes the file during the fits.

The table gives median seconds and ranges for four rounds per build. The
ordinary result comes from the earlier large-design run. Each comparison
alternated the order of Shrinkage and biglasso.

  | Reader   | Shrinkage              | biglasso               |
  | -------- | ---------------------: | ---------------------: |
  | Ordinary | 16.747 (16.162–17.004) | 10.325 (10.322–10.362) |
  | Mapped   | 14.406 (14.305–14.527) | 10.287 (10.268–10.305) |

Mapping reduced median CV time by 14%. Serialized fold scores, fold penalties,
mean scores, selected index and full-data coefficient paths matched byte for
byte across readers.

In separate 500 Hz profiles, system CPU time fell from 4.728 s to 0.015 s and
user CPU time rose from 11.522 s to 14.651 s. Neither run incurred physical
storage reads. Mapping retained the copy into the block buffer and the
subsequent gather of training rows. Column loads still accounted for 3156 of
3856 samples inside coordinate sweeps (82%). Across the entire mapped call, 2779
of 7331 samples (38%) landed directly in `SelectedRows::read_block`.

### Direct indexed columns on the tall Gaussian design

Repeat the isolated mapping experiment above with Shrinkage `d5b2859` and
LazyMatrix `146473e`. For aligned native-endian doubles in column-major order,
coordinate descent borrows a mapped column and the training row indices. Column
summaries, residual correlations and updates operate on that view. Full checks
still stream blocks. The ordinary R package continues to use file reads.

On the 40000 by 1024 design with 102 signals, four alternating rounds with
builds idle took a median 11.4765 s (11.432–11.536) for Shrinkage and 10.2915 s
(10.257–10.318) for biglasso. The earlier mapped reader took 14.406 s, so direct
indexing reduced median time by 20%. An initial run overlapped compilation and
had a wider range (11.668–12.797 s). Both runs reproduced the previous mapped
build's serialized fold scores, fold penalties, mean scores, selected index and
full-data coefficients byte for byte.

In a separate 500 Hz profile, none of the 2807 coordinate-sweep samples included
`SelectedRows::read_block`. Across all 5828 samples, 108 (1.9%) landed directly
in that function, down from 38%. Full checks accounted for 1596 samples (27%),
including 1499 in paired correlations.

### Direct indexed columns for paired correlations

Repeat the isolated R mapping experiment above with the same Shrinkage solver
(`d5b2859`) and LazyMatrix `ea9355e`. Full checks use each borrowed column to
accumulate both the residual and dual correlations in logical row order. Readers
without borrowed columns retain the block scan.

On the same 40000 by 1024 design with 102 signals, four alternating rounds took
a median 10.5485 s (10.486–10.731) for Shrinkage and 10.3185 s (10.313–10.333)
for biglasso. Compared with the previous 11.4765 s median, direct paired
products reduced CV time by 8.1%. Serialized fold scores, fold penalties, mean
scores, selected index and full-data coefficients matched the previous build
byte for byte.

At 500 Hz, paired correlations accounted for 936 of 5320 CPU samples (17.6%),
down from 1499 of 5828 (25.7%). No paired correlation sample included a block
read. Full checks, including these products, accounted for 1028 samples (19.3%).
Neither solver incurred physical storage reads.

### Parallel file-backed folds

The seventh argument to `benches/biglasso_cv.R` sets both Shrinkage's
`n_threads` and biglasso's `ncores`. Use the same Gaussian design, 102 signals,
five folds and eight penalties as above. Shrinkage schedules at most five folds
at once. In this comparison it fit each path in order and refit the full data
serially.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for t in 2 4 8 1; do
  taskset -c 0-7 Rscript benches/biglasso_cv.R 40000 1024 gaussian 2 coordinate_descent 102 "$t"
done
```

The table gives median elapsed seconds for two calls per budget, including
worker startup. The isolated mapped build and biglasso alternated after one
warmup each at each budget. The standard R build ran separately on the same
fixture after one serial warmup, in ascending then descending budget order.
Python package checks overlapped the start of the standard run.

  | Requested threads | Standard R | Mapped prototype | biglasso |
  | ----------------: | ---------: | ---------------: | -------: |
  |                 1 |      17.63 |            10.96 |    10.39 |
  |                 2 |      12.25 |             6.77 |     7.44 |
  |                 4 |      10.65 |             5.03 |     5.87 |
  |                 8 |       9.15 |             3.55 |     4.51 |

For both builds, the serialized fold scores, fold penalties, mean scores,
selected index and full-data coefficients matched the earlier serial mapped
build byte for byte at every budget. The standard reader in this run shared a
locked file cursor across folds. Computation could overlap, but the reads
serialized. The mapped prototype can read the same immutable columns
concurrently. With only two timed calls per setting, treat the differences as
indicative. The two standard calls at the largest budget took 8.54 and 9.76
seconds.

### Concurrent reads on Unix

Repeat the standard R run above with Shrinkage `a00918a` and LazyMatrix
`6e1298e`. The binary reader uses `read_exact_at` on Unix so each fold can read
at its own offset on the shared file. The table compares median elapsed seconds
with the previous run using a locked cursor.

  | Requested threads | Locked cursor | Positioned reads |
  | ----------------: | ------------: | ---------------: |
  |                 1 |         17.63 |            16.17 |
  |                 2 |         12.25 |            10.54 |
  |                 4 |         10.65 |             8.10 |
  |                 8 |          9.15 |             5.50 |

With five active folds, the two calls took 5.416 and 5.589 seconds, a 40%
reduction in median time. Each timed call issued about 718,000 reads covering
114.83 GB. Linux reported zero physical read bytes in `/proc/self/io`, so these
results describe warm-cache performance. Fold scores, fold penalties, mean
scores, the selected index and full-data coefficients matched the serial mapped
reference byte for byte in every run.

### Serial file-backed coordinate descent

On the same Gaussian design, the positioned reader with LazyMatrix `6e1298e`
spent 4430 of 8227 CPU samples in stacks containing a column load. Of the total,
2841 samples were directly in `SelectedRows::read_block` and 2468 included
`read_exact_at`. These counts overlap with the load stacks. In particular, the
40,000-row file column exceeds the 32,768-double read buffer. Finding the end of
each partial read repeatedly walked the training indices.

LazyMatrix `3f7d4cc` finds the end of sorted read-ahead spans by binary search
and gathers single columns directly from contiguous values. Shrinkage caches the
first active columns that fit the budget, checking the feature index on every
visit. The cache serves coordinate sweeps only. Residual refreshes and full
optimality checks still use the reader.

The table reports median serial times for the standard R build. Each row uses
two timed calls after warmup. The first row repeats the positioned baseline. For
the remaining rows, use the same fixture and call as above with `n_threads = 1`
and set `cache_bytes` to zero or `128 * 1024^2`.

  | Row selection | Cache   | Seconds | Read calls | GB read |
  | ------------- | ------: | ------: | ---------: | ------: |
  | Original      |     Off |   16.17 |     717748 |  114.83 |
  | Original      | 128 MiB |   11.60 |     395290 |   63.24 |
  | Optimized     |     Off |   12.86 |     717748 |  114.83 |
  | Optimized     | 128 MiB |    9.87 |     395290 |   63.24 |

Linux reported zero physical read bytes on every call. The serialized fold
scores, fold penalties, mean scores, selected index and full-data coefficients
matched the serial mapped reference byte for byte. At eight requested threads,
five concurrent folds shared the cache budget. The two calls took 4.043 and
4.247 seconds.

In a separate 500 Hz profile, 551 of 5047 samples were directly in
`SelectedRows::read_block` and 1510 included `read_exact_at`. Coordinate sweeps
accounted for 1681 samples, down from 4303. Full checks accounted for 1658,
including 1528 in paired correlations.

For a direct comparison, run three alternating rounds after one warmup per
solver on a single core.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  taskset -c 4 Rscript benches/biglasso_cv.R 40000 1024 gaussian 3 coordinate_descent 102 1
```

Median elapsed time was 9.734 s (9.698–9.734) for Shrinkage and 10.260 s
(10.244–10.451) for biglasso. Both selected the eighth penalty and retained 369
coefficients. The maximum absolute differences were below 2.89e-9 in mean CV
scores and 2.04e-8 in coefficients across the path.

### Choosing a column cache budget

Run the Linux benchmark with the release R package installed. The driver pins
serial fits to CPU 4 and the parallel case to CPUs 0–7. It needs `taskset` and
an R thread budget that permits eight threads.

```sh
bash benches/buffered_cache.sh > benches/buffered_cache.tsv
```

[Individual measurements](buffered_cache.tsv) use Shrinkage `73d17da` and
LazyMatrix `3f7d4cc`. The Gaussian designs, five folds, eight penalties and
tolerances follow the biglasso comparison above. Each case uses a seeded
column-major file of doubles. A separate process writes it before the fits so
the dense generator cannot inflate peak memory. Each fit runs in a fresh R
process with a warm filesystem cache. The timer covers the public call including
the full-data refit. Each budget runs twice in opposite orders to balance drift.
The tests compare the serialized fold scores, fold penalties, mean scores,
selected index and full-data coefficients to the uncached serial fit for the
same design.

The columns give cache limits in MiB. The parallel case shares the limit among
five folds. The following times are medians in seconds. Treat small differences
as timing noise.

  | Shape         | Signals | Selected slopes | Threads | 0     | 16    | 32    | 64    | 128   | 256  |
  | ------------- | ------: | --------------: | ------: | ----: | ----: | ----: | ----: | ----: | ---: |
  | 16000 by 1024 |       3 |               3 |       1 |  2.13 |  2.12 |  2.13 |  2.13 |  2.13 | 2.13 |
  | 16000 by 1024 |     102 |             380 |       1 |  6.65 |  5.64 |  5.12 |  4.69 |  4.57 | 4.56 |
  | 8000 by 2048  |     205 |             542 |       1 | 10.92 |  9.42 |  8.45 |  7.22 |  6.95 | 6.94 |
  | 16000 by 1024 |     512 |             840 |       1 | 14.59 | 13.15 | 11.74 |  9.63 |  8.93 | 8.90 |
  | 40000 by 1024 |     102 |             369 |       1 | 13.93 | 12.84 | 12.04 | 11.20 | 10.51 | 9.89 |
  | 40000 by 1024 |     102 |             369 |       8 |  4.90 |  4.91 |  4.87 |  4.77 |  4.51 | 4.27 |

Maximum process RSS in MiB across the two runs includes R, the package, solver
state, read buffers and cached columns. It excludes the filesystem cache. Linux
reported no physical reads during the timed calls.

  | Shape         | Signals | Selected slopes | Threads | 0   | 16  | 32  | 64  | 128 | 256 |
  | ------------- | ------: | --------------: | ------: | --: | --: | --: | --: | --: | --: |
  | 16000 by 1024 |       3 |               3 |       1 | 150 | 150 | 150 | 150 | 150 | 150 |
  | 16000 by 1024 |     102 |             380 |       1 | 150 | 163 | 180 | 212 | 273 | 273 |
  | 8000 by 2048  |     205 |             542 |       1 | 150 | 161 | 177 | 210 | 270 | 271 |
  | 16000 by 1024 |     512 |             840 |       1 | 150 | 163 | 180 | 212 | 273 | 273 |
  | 40000 by 1024 |     102 |             369 |       1 | 157 | 173 | 189 | 221 | 285 | 413 |
  | 40000 by 1024 |     102 |             369 |       8 | 173 | 186 | 202 | 234 | 300 | 426 |

Keep the R default at 128 MiB. Relative to the fastest median in each case, the
geometric mean slowdown across the six cases was 2.1% at 128 MiB and 6.7% at 64
MiB. The largest slowdowns were 6.2% and 13.2% respectively. The 64 MiB setting
saves about 60–66 MiB of peak memory on the less sparse fits. It captures most
of the serial speedup, but splitting it among five folds only reduced the tall
parallel fit from 4.90 to 4.77 seconds.

The larger 256 MiB budget only reduced read volume on the tall design. There it
saved about 6% of serial time and 5% of parallel time over 128 MiB at the cost
of another 125–128 MiB of peak memory. Sparse fits allocated little at any
limit. These measurements cover a single seed with a warm filesystem cache. They
do not predict cold storage performance.

### Reusing active columns in paired scans

Repeat the serial comparison above on the 40000 by 1024 Gaussian design with 102
signals. The R budget remains 128 MiB. The baseline uses Shrinkage `334b0a2` and
LazyMatrix `3f7d4cc`. With LazyMatrix `6426675`, Shrinkage passes cached raw
columns to the paired scan. It recomputes both correlations for every feature,
reading only the gaps between cached columns. This applies to single-column
blocks and readers advertising packed column-major access. Other wide blocks
retain their original reads. LazyMatrix batches eight independent divisions and
accumulates each sum in logical row order.

The table reports two timed serial calls per build after a warmup on CPU 4. The
middle build isolates cache reuse before batching divisions. Linux
`/proc/self/io` counters exclude the counter reads themselves. No call required
physical storage reads.

  | Build                     | Elapsed seconds | Read calls | GB read |
  | ------------------------- | --------------- | ---------: | ------: |
  | Baseline                  | 9.764, 9.870    |     395290 |   63.24 |
  | Reuse cached columns      | 9.299, 9.361    |     350122 |   56.01 |
  | Reuse and batch divisions | 8.598, 8.614    |     350122 |   56.01 |

Median elapsed time fell by 12.3%. At 500 Hz the paired scan accounted for 842
of 4259 CPU samples (19.8%), down from 1528 of 5047 (30.3%). Serialized fold
scores, fold penalties, mean scores, selected index and full-data coefficients
matched the serial reference byte for byte, including with the cache disabled
and with eight requested threads.

Repeating the standalone comparison in reverse build order gave 8.720 and 8.702
s for the optimized build and 10.718 and 10.738 s for the baseline after one
warmup each. Baseline system CPU time rose from 2.66–2.79 s to 3.56–3.62 s
between comparisons. Across the four timed calls per build the medians were
8.658 and 10.294 s. The separate comparison against biglasso used three
alternating rounds with one warmup per solver, pinned to CPU 4.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  taskset -c 4 Rscript benches/biglasso_cv.R 40000 1024 gaussian 3 coordinate_descent 102 1
```

Shrinkage took a median 9.507 s (8.489–9.530) and biglasso took 10.393 s
(10.382–10.402). Both selected the eighth penalty and 369 nonzero slopes.
Maximum differences in mean scores and coefficients remained below 2.89e-9 and
2.04e-8 respectively.

### Reusing columns for residual correlations

The centered dot product already uses AVX2 on this host. A 500 Hz profile of
Shrinkage `d9450de` with LazyMatrix `6426675` showed that working-set checks
also spent time reading columns retained by the previous sweep. Indexing raw
columns by feature lets checks and residual rebuilds reuse them even when the
working set changes. A sweep replaces only the columns needed to fit its
cacheable prefix. Checks leave the cache contents unchanged.

Repeat the Gaussian comparison above with Shrinkage alone, keeping the 128 MiB
budget across folds. Pin serial runs to CPU 4 and eight-thread runs to CPUs 0–7.
Each row gives two elapsed times after one warmup. Read volumes come from Linux
`/proc/self/io` and reflect a warm file cache. Physical reads were zero.

  | Column lookup  | Requested threads | Elapsed seconds | GB read |
  | -------------- | ----------------: | --------------- | ------: |
  | Sweep position |                 1 | 8.415, 8.436    |   56.01 |
  | Feature index  |                 1 | 7.748, 7.750    |   44.38 |
  | Sweep position |                 8 | 3.864, 3.886    |   87.31 |
  | Feature index  |                 8 | 3.740, 3.780    |   82.73 |

Repeating the serial comparison in reverse build order gave 7.796 and 7.830 s
with feature lookup and 8.623 s twice with positional lookup.

Serial read calls fell from 350122 to 277456. The share of CPU samples in
`read_block` fell from 1742 of 4259 (41%) to 1263 of 3892 (32%). The centered
dot product took 24% of samples after the change. Serialized fold scores, fold
penalties, mean scores, selected index and full-data coefficients matched the
serial reference byte for byte in both thread configurations and with the cache
disabled.

### Prefetching the next cached column

Repeat the 40000 by 1024 comparison with the same warmup, affinity and 128 MiB
budget. The baseline uses Shrinkage `9d911b9` and LazyMatrix `6426675`. With
LazyMatrix `bf0b38d`, a checked residual update can prefetch the next active
column into the CPU cache while processing the current column in batches of 256
doubles. Shrinkage supplies a hint only if it already holds that next column in
memory. The centered dot product keeps its original reduction order.

  | Requested threads | Baseline seconds | Prefetch seconds | GB read by either build |
  | ----------------: | ---------------- | ---------------- | ----------------------: |
  |                 1 | 7.837, 7.792     | 7.554, 7.552     |                   44.38 |
  |                 8 | 3.778, 3.866     | 3.765, 3.860     |                   82.73 |

Serial elapsed time fell by 3.3%. Repeating the serial comparison in reverse
order gave 7.463 and 7.451 s with prefetching and 7.787 and 7.784 s without it.
The eight-thread difference was within run-to-run variation. Serialized fold
scores, fold penalties, mean scores, selected index and full-data coefficients
matched the reference byte for byte. At 500 Hz, centered dots accounted for 633
of 3732 samples (17%), down from 944 of 3892 (24%). Residual updates absorbed
some of that gain, rising from 293 to 437 samples.

The 16 MiB threshold is a heuristic based on the Ryzen 7 8700G's shared L3
cache. A separate AVX2 probe cycled through columns of 32000 doubles on CPU 4,
alternating 3840 centered dots with checked updates. With 32 columns, hints
increased elapsed time from about 29 to 33 ms. With 68 columns, they reduced it
from 40 to 34 ms, and with 384 columns from 46 to 37 ms. Shrinkage estimates the
working set from the smaller of the active and cached column counts. The
crossover can vary by CPU.

### Scoring multiple penalties per scan

Repeat the Gaussian comparison above with the same warmup, CPU affinity, eight
penalties and 128 MiB cache. Shrinkage `782f914` with LazyMatrix `bf0b38d` reads
each validation fold once per penalty. With LazyMatrix `36e74bc`, Shrinkage
borrows the fitted coefficient vectors and multiplies each block by up to eight
vectors in one pass. Each fold uses up to 1 MiB for predictions, or one
prediction vector if it is larger. Longer paths and larger validation folds can
require several passes.

  | Requested threads | Penalties per scan | Elapsed seconds | Read calls | GB read |
  | ----------------: | -----------------: | --------------- | ---------: | ------: |
  |                 1 |                  1 | 7.409, 7.391    |     277456 |   44.38 |
  |                 1 |                  8 | 6.983, 7.044    |     205776 |   32.92 |
  |                 8 |                  1 | 3.666, 3.685    |     517140 |   82.73 |
  |                 8 |                  8 | 3.513, 3.528    |     445460 |   71.27 |

Elapsed time fell by 5.2% with one thread and 4.2% with eight requested threads.
Both configurations avoided 71680 read calls. Linux reported no physical reads.
At 500 Hz, reads for held-out predictions accounted for 28 of 3580 serial CPU
samples, down from 270 of 3732. Serialized fold scores, fold penalties, mean
scores, selected index and full-data coefficients matched the reference byte for
byte.

### Restricting sweeps after the first pass

Repeat the 40000 by 1024 Gaussian comparison above with LazyMatrix `36e74bc` and
a 128 MiB cache. A separate trace of Shrinkage `2ede6f4` recorded the feature
index and cache hit for each column load. Each training fold held 524 columns.
The first fold visited all 1024 features ten times. These sweeps accounted for
5524 of the fold's 5778 sweep misses.

For positive penalties, the automatic buffered lasso policy now uses the first
complete sweep to retain previously active features and features that violated
optimality at the start of the point. Later checks can reactivate other
features. A full check still certifies convergence. Explicit working-set
policies retain their previous behavior.

  | Requested threads | Initial full sweeps | Elapsed seconds | Read calls | GB read |
  | ----------------: | ------------------: | --------------- | ---------: | ------: |
  |                 1 |                  10 | 6.975, 6.987    |     205776 |   32.92 |
  |                 1 |                   1 | 6.016, 6.069    |     149226 |   23.87 |
  |                 8 |                  10 | 3.558, 3.510    |     445460 |   71.27 |
  |                 8 |                   1 | 3.058, 3.058    |     345038 |   55.20 |

Each build ran once to warm up before the two timed calls. Neither timed build
included tracing. Linux reported no physical reads. Serial elapsed time fell by
13.4% and eight-thread time by 13.5%. At 500 Hz, block reads accounted for 712
of 3070 serial CPU samples, down from 1063 of 3580. Serialized fold scores, fold
penalties, mean scores, selected index and full-data coefficients matched the
reference byte for byte.

Restricting sweeps can change the iterates. To test correlated predictors,
repeat the serial comparison with 4000 rows, 256 columns, 32 signals and no
column cache. After generating the Gaussian matrix, replace each column from the
second onward with 0.8 times the preceding transformed column plus 0.6 times its
original values. Both builds selected the eighth penalty. Across the full-data
path, the maximum absolute difference in coefficients was 5.52e-8 and the
maximum objective difference was below 4.45e-15. The maximum independently
recomputed KKT violation was 2.65e-7 or less for both builds at a tolerance of
1e-6.

### Serial and parallel comparison with biglasso

The [individual runs](biglasso_cv_threads.tsv) compare Shrinkage `cd0f98a` with
LazyMatrix `36e74bc` against biglasso 1.7.2 using R 4.6.1 and bigmemory 4.6.6 on
a Ryzen 7 8700G. Each thread budget uses the same seeded 40000 by 1024 Gaussian
design with 102 signals, a 312.5 MiB column-major file, five folds and eight
explicit penalties. Shrinkage uses coordinate descent with the default 128 MiB
cache budget shared across concurrent folds. The harness sets Shrinkage's KKT
tolerance to 1e-6 and biglasso's `eps` to 1e-12 with SSR screening.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for t in 1 8 4 2 5; do
  cpus=0-7
  if [ "$t" = 1 ]; then cpus=4; fi
  taskset -c "$cpus" Rscript benches/biglasso_cv.R 40000 1024 gaussian 4 coordinate_descent 102 "$t"
done
```

Each solver ran once to warm up before four timed calls in alternating order.
The table gives median elapsed seconds with ranges. It includes worker startup,
cross-validation and the full-data fit. Data generation, file creation and
independent accuracy checks fall outside the timings.

  | Requested threads | Shrinkage (s)        | biglasso (s)           | Time saved by Shrinkage |
  | ----------------: | -------------------- | ---------------------- | ----------------------: |
  |                 1 | 6.1055 (6.018–6.160) | 10.299 (10.291–10.305) |                   40.7% |
  |                 2 | 4.6335 (4.463–4.642) | 7.456 (7.415–7.637)    |                   37.9% |
  |                 4 | 3.992 (3.895–4.007)  | 5.7845 (5.777–5.795)   |                   31.0% |
  |                 5 | 3.0945 (2.920–3.170) | 4.3275 (4.290–4.387)   |                   28.5% |
  |                 8 | 3.243 (3.053–3.258)  | 4.4795 (4.444–4.508)   |                   27.6% |

Both solvers recorded their lowest median time with five requested threads. The
ranges for five and eight threads overlap for Shrinkage. Shrinkage runs up to
five folds concurrently and fits the full data serially. On this host, biglasso
starts the requested number of R workers for parallel CV, runs each fold on one
core and passes the core budget to its full-data fit. With five folds, extra
workers cannot take on more folds.

Both solvers selected the eighth penalty and retained 369 nonzero slopes at
every budget. Across the eight penalties, mean CV scores differed by at most
2.89e-9 and full-data coefficients by at most 2.04e-8. Independently recomputed
full-data objectives differed by less than 1.45e-15. Maximum KKT violations were
below 8.05e-16 for Shrinkage and 2e-8 for biglasso.

### Cache allocation during the full-data refit

Repeat the 40000 by 1024 comparison above with Shrinkage alone, five workers and
a 128 MiB cache budget. Shrinkage `cd0f98a` divides the budget by the number of
concurrent folds before starting cross-validation in R. The refit therefore gets
the same 25.6 MiB as a training fold. Splitting the budget only during fold
fitting leaves the serial refit 128 MiB after the fold workspaces have been
released. At 40000 rows this raises the capacity from 83 to 419 raw double
columns.

The table reports six timed calls per build. Run the builds in baseline,
updated, updated, baseline order with a new R process for each group. Each group
starts with one warmup followed by three timed calls. Use CPUs 0–7 and the same
single-threaded BLAS settings as above. The times include validation, fold
fitting, scoring, selection and the complete refit.

  | Refit budget | Median seconds (range) | Read calls | GB read |
  | ------------ | ---------------------- | ---------: | ------: |
  | 25.6 MiB     | 3.0825 (3.040–3.158)   |     345038 |   55.20 |
  | 128 MiB      | 3.027 (3.023–3.062)    |     313856 |   50.21 |

Median elapsed time fell by 1.8%. The ranges overlap. The larger refit cache
consistently saved 31182 read calls and 4.99 GB per cross-validation call.

A separate instrumented build timed the fold schedule and the final path
independently. With five workers, alternate the two refit budgets three times,
holding the fold budget fixed. The median refit fell from 1.140 to 1.008 s. At
the larger refit budget the median fold schedule took 1.946 s and initial
validation took 0.029 s. This baseline used a serial full-data refit.

To isolate fold costs, hold the refit at 128 MiB and vary the combined budget
for the five workers. After a 128 MiB warmup, run the fold budgets in the order
64, 160, 256, 128 MiB and then in reverse. The times cover the folds only. Read
volumes cover the entire call and come from Linux `/proc/self/io`.

  | Combined budget | Per fold | Median fold time (s) | GB read |
  | --------------- | -------: | -------------------: | ------: |
  | 64 MiB          | 12.8 MiB |                2.046 |   64.23 |
  | 128 MiB         | 25.6 MiB |                1.935 |   50.21 |
  | 160 MiB         |   32 MiB |                1.886 |   46.62 |
  | 256 MiB         | 51.2 MiB |                1.752 |   38.42 |

To profile the full-data path in isolation, omit CV and repeat the same
eight-penalty fit four times after warmup on CPU 4. This public path call also
validates the file. The 500 Hz profile attributed 851 of 2319 samples to block
reads with 25.6 MiB and 407 of 2099 with 128 MiB. Paired correlation scans
accounted for 641 of 2099 samples with the larger cache, including 186 samples
in block reads. Both paths reproduced the reference coefficients.

The file cache was warm throughout. All CV runs reproduced the serial
reference's fold scores, fold penalties, mean scores, selected index and
full-data coefficients byte for byte.

### Parallel paired correlations during the refit

Repeat the five-worker R comparison above with the same 128 MiB cache, 40000
rows, 1024 columns, 102 signals and eight penalties. Compare Shrinkage `5dd798d`
with LazyMatrix `36e74bc` against the parallel refit using LazyMatrix `b18c745`.
Use the same warmup and build order as the cache comparison. The table gives
median elapsed seconds and ranges for six complete CV calls per build. A
separate instrumented build timed the full-data path, switching only the paired
scans between serial and parallel execution in the same order, with one warmup
and two timed calls per group.

  | Paired scans | Refit (4 calls)     | Complete CV (6 calls) |
  | ------------ | ------------------- | --------------------- |
  | Serial       | 1.009 (0.996–1.013) | 3.0200 (2.857–3.097)  |
  | Parallel     | 0.775 (0.766–0.780) | 2.7805 (2.777–2.821)  |

Splitting the paired correlations by column reduced median refit time by 23.3%
and median CV time by 7.9%. Each timed call read 50.21 GB in 313856 reads from
the warm file cache with no physical reads. Fold scores, fold penalties, mean
scores, the selected index and all full-data path coefficients matched the
serial reference byte for byte. Cold storage may respond differently to
concurrent reads.

## File-backed proximal fits

Use the `buffered-matrix` branch of both repositories for access hints. The
original native column-major results used LazyMatrix `8aa824f` beside Shrinkage
`101417a`. Earlier comparisons use Shrinkage `29eb1c4` and the LazyMatrix
revision listed with each result. Use a command-local Cargo override until the
buffered reader is released.

```sh
devenv shell -- cargo --config 'paths=["../lazymatrix"]' bench --locked \
  --no-default-features --features experimental-block-reader,zarrs \
  --bench buffered
```

Use `zarrs_v0_23` in place of `zarrs` for the newer backend. Append `-- --sweep`
to try every block shape with every reader. Narrow slices across the storage
order can make this sweep much slower.

[The harness](buffered.rs) writes the same dense double-precision design to two
binary files and an uncompressed filesystem Zarr array. Each reader gets a 256
KiB output buffer. The default comparison reads complete rows or columns from
each binary file and one 512 by 64 chunk per Zarr read. The buffer size excludes
codec storage, reader scratch, and solver state.

The [binary scan test](../tests/binary_buffered.rs) uses an 11 by 7 file with 77
doubles. On Linux, tracing
`packed_scans_use_whole_rows_or_columns_within_budget` with
`strace -f -yy -e trace=read,lseek,close` gave these counts for the data file.
Each scan read 616 bytes. These counts describe system calls on a local file,
not physical disk operations.

  | File order   | Buffer (doubles) | Block (rows by columns) | Read calls |
  | ------------ | ---------------: | ----------------------: | ---------: |
  | Row-major    |               23 |                  3 by 7 |          4 |
  | Column-major |               23 |                 11 by 2 |          4 |
  | Row-major    |                5 |                  1 by 5 |         22 |
  | Column-major |                5 |                  5 by 1 |         21 |

The [Zarr scan test](../tests/buffered.rs) counts store requests for a 5 by 3
array with 2 by 2 chunks. A four-double buffer requires six requests, one per
chunk. Reducing the buffer to two doubles requires ten requests. A one-double
buffer requires fifteen.

Each sample covers one fresh Gaussian ridge fit with an intercept, column
standardization, penalty strength 0.1, and proximal-gradient tolerance `1e-6`.
The timer includes validation, normalization, solver iterations, and coefficient
back-transformation. File creation, opening, and block buffer allocation happen
before timing. The harness independently checks the objective and stationarity
before timing and checks convergence, iterations, and objective agreement on
each fit. It rotates reader order over nine rounds and reports median elapsed
milliseconds with the first and third quartiles. The files are warm in the OS
cache.

### Storage comparison

[Recorded timings](buffered_results.tsv) use LazyMatrix `87e35c4` and the Rust
1.100.1 bench profile on a Ryzen 7 8700G, Linux ext4 on NVMe, CPU 4
(`taskset -c 4`), and one Rayon and OpenBLAS thread. Each matrix occupies 8 MiB.
The harness runs 8,192 by 128 first by default. Append `-- --reverse` to run
2,048 by 512 first in a fresh process. Both orders use the same warmup within
each case.

On this host, running a design second reduced the Zarr 0.22 median from 233 to
54 ms for the tall design and from 471 to 106 ms for the wider design. Zarr 0.23
showed the same pattern. Binary medians changed by less than 4% across orders.
Repeating the default order with glibc's `MALLOC_MMAP_THRESHOLD_` fixed at 1 or
16 MiB removed the second design's Zarr advantage. Process allocation history
can affect this comparison. These runs do not measure cold disk throughput.

For binary files, choose blocks spanning the contiguous axis when possible. In
the separate block sweep, reading four full columns at a time from the tall
row-major file required 262,144 seeks per scan. Reading 256 full rows at a time
required 32. The sweep overlapped other builds on separate cores, so use it to
identify large effects. All readers took 22 and 49 iterations on the tall and
wider designs respectively. Maximum absolute stationarity residuals were below
`9e-7`.

### Centered products and binary reads

[Paired timings](buffered_optimization.tsv) compare LazyMatrix `a65972d` and
`5e271d8` with Shrinkage `29eb1c4` and Zarr 0.22.10. Both revisions center and
divide each entry before multiplying it by the coefficient. Use the command
above with each LazyMatrix revision and the same host and thread settings as the
storage comparison. The default order ran the baseline first. The reverse order
ran the optimized build first.

Across both orders, median fit time fell by 43–45% for row-major files and
19–20% for column-major files. Zarr fits took 4–16% less time, depending on the
design and its position in the process. Both builds took 22 and 49 iterations
respectively, with maximum stationarity residuals below `9e-7`.

Separate CPU timer profiles of the default order included setup and validation.
Of 10,524 baseline samples, 3,747 landed in centered products and 1,241 in the
binary reader. Of 8,197 samples from the optimized build, 2,594 landed in
centered products and 769 in the reader. The forward product groups four
independent terms and adds them in column order. The binary reader fills
row-major blocks directly and copies column-major data one column segment at a
time.

### Native column-major blocks

[Paired timings](buffered_layout.tsv) compare LazyMatrix `5e271d8` with
Shrinkage `108ab6a` against LazyMatrix `8aa824f` with Shrinkage `101417a`. The
latter reads column-major data directly into the block buffer, preserving the
order R writes with `writeBin(as.double(x), "design.bin", endian = "little")`.
Choose a block spanning all rows and as many complete columns as fit.

Both builds used the same storage comparison settings and Zarr 0.22.10. The
default run measured the baseline first. The reverse run and a repeat of the
default matrix order measured the native layout first. Each process took nine
samples per case. Both builds converged in 22 and 49 iterations with the same
reported objectives and stationarity residuals.

Median column-major fit times fell from 94.40 to 51.63 ms for 8,192 by 128 and
from 184.28 to 95.98 ms for 2,048 by 512 in the default run. Across all three
runs the reductions were 34–47% and 47–48%, respectively. The tall design took
62.57 ms when run second. Its Zarr median rose from 246 to 271 ms in the first
comparison, then measured 243 and 244 ms in the repeat.

## Proximal gradient storage layouts

```sh
devenv shell -- cargo test --locked --release \
  --lib layout_benchmark -- --ignored --nocapture
devenv shell -- uv run --no-sync --project packages/python \
  python packages/python/benchmarks/proximal_layout.py
```

The Rust comparison starts with prepared storage. Dense ridge fits use the
runtime adapter. Sparse ridge fits use the same proximal iteration with full
products for both CSR and CSC. These timings exclude conversion, screening, and
selected-column updates. Each case checks the objective and stationarity before
alternating layout order across nine repeats.

Run the Python comparison with a release extension installed. Check the reported
extension path and hash for each build. It times single-threaded Gaussian fits
with equal SLOPE weights, including the input copy. The input order describes
the NumPy array. The solver chooses the internal layout. Compare the same input
order and solver settings across builds.

## Dense Gaussian Gram updates

```sh
devenv shell -- cargo bench --locked --no-default-features \
  --bench lasso_gram
```

The lasso harness compares two single fits and a 20-strength warm path on each
tall dense design. The path comparison includes automatic cache selection and
both explicit settings. The `hybrid_gram` harness compares a single SLOPE fit
and a six-strength warm SLOPE path on the same designs. It compares residual
updates, Gram updates with column-based construction, and Gram updates with
LazyMatrix's native kernel. The hybrid harness uses four workers with
`parallel`. Both harnesses vary the method order across nine repeats and include
preprocessing, cache construction, and convergence checks in the timer. They
independently check the objective and stationarity on the original rows before
timing.

## Rayon pool overhead

```sh
cargo bench --locked --no-default-features --features parallel --bench pool_overhead > pool.csv
```

The harness alternates the order of fresh and reused pools over 11 paired
batches. Each batch runs 100 minimal dispatches or 10 Gaussian lasso fits. The
fresh case creates and joins a scoped pool for each call. The reused case warms
one pool before timing and joins it afterward. One thread runs inline. The
harness checks convergence, objective, and KKT conditions before timing each
design and thread count.

On an AMD Ryzen 7 8700G with 16 logical CPUs, the median paired difference in
microseconds per call (fresh minus reused) was as follows.

  | Threads | Minimal dispatch | 2048 × 128 fit | 8192 × 128 fit |
  | ------: | ---------------: | -------------: | -------------: |
  |       1 |              0.0 |            0.2 |            2.1 |
  |       2 |             29.2 |          103.8 |          441.2 |
  |       4 |             50.2 |           58.4 |          300.5 |
  |       8 |             94.1 |           90.8 |          192.9 |

Minimal dispatch estimates the cost of starting workers, dispatching the first
task, and joining workers. Full fits also reflect scheduling and cache effects.
The CSV includes each pair so you can inspect variation.

## Parallel Gaussian lasso paths

```sh
devenv shell -- cargo bench --locked --no-default-features \
  --features parallel --bench parallel_paths
```

The benchmark fits 64 and 100 strengths on a correlated dense design. It
compares serial and interval paths, then compares serial cross-validation,
concurrent folds, and folds with interval refinement. It uses four folds and an
eight-worker Rayon pool. Timings include preprocessing, fitting, and, for
cross-validation, scoring and the full-data refit. The harness independently
checks the objective and KKT violation of the complete paths before timing.

### Binding thread cutoffs

A Python 3.14 release build of `2a4b05b` and the stored-value cutoff ran on
eight distinct cores of an AMD Ryzen 9 7900. The probe timed calls on
preconstructed NumPy and SciPy CSC inputs, including the binding's input
conversion and pool startup. It interleaved worker counts and reports medians
and interquartile ranges for nine runs after warmup. The fitted coefficients
agreed within `1e-10`. The fitted point or full-data refit converged and had
independently checked KKT violation below `2e-4`.

  | Workload                                | Workers | Logical-size cutoff (ms) | Stored-value cutoff (ms) |
  | --------------------------------------- | ------: | -----------------------: | -----------------------: |
  | 2,048 × 128 CSC, 5% density, single fit |       1 |     0.191 [0.190, 0.199] |     0.178 [0.177, 0.178] |
  | 2,048 × 128 CSC, 5% density, single fit |       8 |     0.305 [0.288, 0.344] |     0.177 [0.177, 0.178] |

The CSC fit stores about 13,000 values. Counting stored values keeps it below
the normalization cutoff of 262,144 values. In an isolated dense normalization
probe at 131,072 values, the serial, scoped four-worker, and scoped eight-worker
medians were 231, 150, and 247 microseconds respectively. Fresh process probes
for 8,192 × 512 dense CV with eight folds and three strengths peaked at 136,
221, and 333 MiB RSS with one, four, and eight workers. Benchmark worker counts
and concurrent fold copies when refining the CV policy.

## Clustered lasso on CSC input

```sh
devenv shell -- task bench:clustered:csc
devenv shell -- task bench:clustered:heap
```

The CSC harness fits the same 4,096 by 128 Gaussian designs as dense and faer
CSC matrices. Each fit starts from zero, uses population standardization and a
free intercept, and runs with backtracking, screening disabled, and working sets
disabled. The L1 strength is `0.01`. The two fusion strengths are `0.25 / p` and
`1e-6 / p`. The timer includes preprocessing, aggregate rebuilds, coordinate
sweeps, final diagnostics, and the returned fit. The harness constructs the
input before timing and recomputes both the primal objective and the full
proximal-gradient mapping from the dense design outside the timer. The DHAT
harness measures peak live heap during the fit, excluding the input.

The run used Rust 1.100.1 and faer 0.24.4, pinned to one logical CPU of an AMD
Ryzen 7 8700G. The same optimized harness compared the CSC fits at `6369ae1`
with sparse aggregate storage. Times are medians with interquartile ranges over
40 Criterion samples per build in two paired runs. Each sample divides elapsed
time by its number of completed fits.

  | CSC case                   | Clusters | Baseline time (ms)      | Sparse time (ms)        | Baseline peak (MiB) | Sparse peak (MiB) |
  | -------------------------- | -------: | ----------------------- | ----------------------- | ------------------: | ----------------: |
  | 0.76% density, clustered   |       66 | 16.594 [16.579, 16.601] | 12.302 [12.300, 12.305] |               5.762 |             0.511 |
  | 0.76% density, weak fusion |      128 | 22.085 [22.075, 22.095] | 16.464 [16.449, 16.488] |               8.294 |             0.489 |
  | 10.04% density, clustered  |       15 | 6.482 [6.479, 6.485]    | 6.074 [6.072, 6.077]    |               4.279 |             1.110 |

Both CSC builds took 5 proximal steps and 25 sweeps, 4 and 16, and 4 and 16,
respectively. The independently computed mapping was at most `5.4e-12` on each
case. Dense and CSC fits agreed within `1e-9` in objective value. The allocation
counts rose from 485 to 824, 576 to 694, and 379 to 629.

## Chain fused lasso on CSC input

```sh
devenv shell -- task bench:chain:csc
devenv shell -- task bench:chain:heap
```

The chain benchmark uses the same dimensions, matrix densities, preprocessing,
timing boundaries, solver settings, and toolchain as the clustered-lasso CSC
benchmark. The response uses coefficient levels in contiguous groups of 16. The
L1 strength is `0.01`, the fusion strengths are `0.25` and `1e-6`, and the chain
has nonuniform weights with one zero-weight edge.

The baseline is `f3d2103`, which stored dense segment aggregates for CSC input.
Times are medians with interquartile ranges over 40 Criterion samples per build
in two paired runs, pinned to one logical CPU of an AMD Ryzen 7 8700G.

  | CSC case                   | Segments | Baseline time (ms)      | Sparse time (ms)        | Baseline peak (MiB) | Sparse peak (MiB) |
  | -------------------------- | -------: | ----------------------- | ----------------------- | ------------------: | ----------------: |
  | 0.76% density, segmented   |       32 | 6.009 [6.004, 6.015]    | 4.436 [4.432, 4.440]    |               2.349 |             0.460 |
  | 0.76% density, weak fusion |      128 | 20.624 [20.588, 20.702] | 14.836 [14.832, 14.839] |               8.282 |             0.482 |
  | 10.04% density, segmented  |       26 | 5.589 [5.580, 5.603]    | 5.492 [5.489, 5.495]    |               2.065 |             1.442 |

Every case took four proximal steps and 16 sweeps. The independently computed
mapping was at most `9.7e-12`, and dense and CSC objectives agreed within
`1e-9`. Peak live heap excludes the input matrices. Allocation counts rose from
134 to 253, 320 to 446, and 124 to 263. The 10.04% case also went from 2.08 to
3.54 MiB in cumulative allocated bytes.

## SLOPE on CSC input

```sh
devenv shell -- task bench:slope:csc
devenv shell -- task bench:slope:heap
```

The SLOPE benchmark uses the same dimensions, matrix densities, preprocessing,
timing boundaries, solver settings, and toolchain as the other CSC benchmarks.
The response uses alternating signs with magnitudes repeated in groups of 16 or
distinct across the features. Rank weights decrease linearly from `0.3` to `0.1`
for the tied cases and from `1e-6` to one third of that value for the distinct
case.

The baseline is `1aa329c`. Both builds used the same optimized harness. Times
are medians with interquartile ranges over 40 Criterion samples per build in two
paired runs pinned to one logical CPU of an AMD Ryzen 7 8700G.

  | CSC case                | Clusters | Baseline time (ms)      | Sparse time (ms)        | Baseline peak (MiB) | Sparse peak (MiB) |
  | ----------------------- | -------: | ----------------------- | ----------------------- | ------------------: | ----------------: |
  | 0.76% density, tied     |      104 | 23.995 [23.987, 24.013] | 18.345 [18.339, 18.357] |               7.452 |             0.500 |
  | 0.76% density, distinct |      128 | 21.307 [21.293, 21.331] | 15.761 [15.742, 15.772] |               8.296 |             0.498 |
  | 10.04% density, tied    |      112 | 23.029 [23.019, 23.040] | 21.524 [21.490, 21.542] |               7.358 |             2.132 |

Both builds took five proximal steps and 25 sweeps in the tied cases, and four
steps and 16 sweeps in the distinct case. All independently computed mappings
were at most `4.9e-9`. Dense and CSC objectives agreed within `1e-9`. Peak live
heap excludes the input matrices. Allocation counts rose from 545 to 916, 577 to
703, and 537 to 1,589. Cumulative requested bytes fell from 7.49 to 0.84 MiB and
from 8.32 to 0.58 MiB in the two low-density cases. The higher-density case
increased from 7.40 to 10.79 MiB.

## Sparse Gaussian hybrid sweeps

The three CSC harnesses above also compare residual offsets against `d472a69`,
which expanded a sparse aggregate into a row buffer for each coordinate. Input
data, solver settings, and timing boundaries match the aggregate storage
benchmarks. Both builds used Rust 1.100.1 and faer 0.24.4 on one logical CPU of
an AMD Ryzen 7 8700G.

Times are medians with interquartile ranges over 40 samples per build in two
paired runs. Each fit used the same number of proximal steps and coordinate
sweeps in both builds. The largest independently computed mapping was `4.9e-9`.

  | Penalty           | CSC case                   | Baseline time (ms)      | Offset time (ms)        |
  | ----------------- | -------------------------- | ----------------------- | ----------------------- |
  | Clustered lasso   | 0.76% density, clustered   | 12.326 [12.322, 12.337] | 2.993 [2.989, 2.995]    |
  | Clustered lasso   | 0.76% density, weak fusion | 16.514 [16.506, 16.521] | 3.260 [3.251, 3.270]    |
  | Clustered lasso   | 10.04% density, clustered  | 6.098 [6.096, 6.101]    | 5.023 [5.021, 5.025]    |
  | Chain fused lasso | 0.76% density, segmented   | 4.435 [4.434, 4.437]    | 1.754 [1.750, 1.760]    |
  | Chain fused lasso | 0.76% density, weak fusion | 14.829 [14.825, 14.836] | 1.667 [1.666, 1.669]    |
  | Chain fused lasso | 10.04% density, segmented  | 5.489 [5.483, 5.493]    | 5.472 [5.469, 5.475]    |
  | SLOPE             | 0.76% density, tied        | 18.358 [18.352, 18.369] | 3.178 [3.176, 3.181]    |
  | SLOPE             | 0.76% density, distinct    | 15.778 [15.767, 15.789] | 2.543 [2.542, 2.546]    |
  | SLOPE             | 10.04% density, tied       | 21.514 [21.496, 21.534] | 11.362 [11.358, 11.369] |

Peak live heap in the SLOPE heap benchmark fell by 64 KiB in each low-density
case. The 10.04% density case used 2.13 MiB in both builds.

## Overlapping group infinity

```sh
devenv shell -- cargo bench --locked --no-default-features \
  --bench group_linf
```

The harness uses a 128-feature bidiagonal Gaussian design and cyclic groups of
width eight and stride four. It constructs the response from a known subgradient
at a signed, three-level solution. Both solvers start from zero with the same
curvature seed. The design uses \`Normalization::None), and the fits disable
intercepts and screening.

The timer covers complete fitting. The harness independently recomputes the
objective and uses an exact proximal evaluation to check the full mapping. The
median over nine paired runs on one logical CPU of an AMD Ryzen 7 8700G was
4.545 ms for proximal gradient and 3.683 ms for hybrid coordinate descent.
Proximal gradient took 57 updates. Hybrid took 11 proximal updates and 39
sweeps. Every measured fit reached a mapping at most `1e-8`.

The [raw timings](group_linf_results.tsv) include the warmup as repetition zero.
The benchmark used Rust 1.100.1 and the `ndarray_v0_17` feature. The executable
SHA-256 was `8e06c4f8867a47bd67fc074480744191eba4a397b38225225c754256ff870e55`.

## Python comparison

The public reproduction command rebuilds the release extension, checks the
harness, measures both packages, and overwrites the tracked JSON and figure:

```sh
devenv shell -- \
  task python:bench
```

Use it when refreshing the published comparison is in scope. For diagnosis
alone, use the same manifest with the Metewand CLI's `check`,
`run --output-dir`, and `export --format json --require-complete` commands,
writing to a fresh ignored `.build/` directory. See
`packages/python/benchmarks/README.md` for CLI setup and `report.py` for the
exact invocation. The CLI is installed separately from the locked Python worker
package; verify compatibility rather than assuming a sibling checkout or an
executable on PATH. `METEWAND` selects an explicit executable.

For ordinary package preparation:

```sh
devenv shell -- uv sync --locked --project packages/python \
  --group benchmark --reinstall-package shrinkage \
  --config-settings-package 'shrinkage:build-args=--profile release'
```

`cargo build` alone does not install the Python extension. Record the loaded
`shrinkage._shrinkage.__file__` and its SHA-256 hash. Historical checkouts need
separate virtual environments and native artifacts as well as separate Cargo
outputs; otherwise an editable rebuild can silently replace the contestant.
After preparation, `uv run --no-sync --project packages/python ...` keeps
synchronization out of measurements.

The current lasso worker sets numerical thread limits before importing NumPy.
Verify actual threadpool settings and retain them when adapting a probe. Both
methods receive the same centered Fortran-contiguous float64 arrays, disable
intercepts, and start from zero. Shrinkage disables column standardization. The
independent evaluator recomputes objective, feasible dual bound, and KKT
violation. The target is relative gap `1e-8` against the null-model half-squared
loss. Scikit-learn uses `tol=5e-9` because its gap threshold uses twice that
reference loss; inspect the installed version's actual stopping rules too.

The plotted `implementation_time_ns` includes model construction, API
validation, input copies, and fitting. Loading arrays, coefficient extraction,
independent accuracy checks, serialization, and statistics lie outside it. The
exported `execute_only` wall time has a wider boundary, including result
conversion and protocol work. Do not substitute one timer for the other.

Each `fresh_sequence` observation is a separately timed fit from zero to its own
iteration limit. Times are neither incremental sweep costs nor samples from one
continuous fit. Profiles stop on independently verified accuracy. Compare
medians at the common target, retain intermediate gaps and failure history, and
check that the schedule is long enough after any change to working-set or check
cadence. The current Gaussian CD checks initially, every ten working-set sweeps,
and at the iteration limit; intermediate truncated fits therefore perform a
final check that a longer unconstrained fit may defer. Read the implementation
and manifest instead of applying this schedule to every solver.

## R comparison

The [R benchmark harness](r-glmnet/README.md) compares Shrinkage and glmnet on
Gaussian lasso. Use the smoke experiment to check an edited checkout, or run the
vignette experiment to measure convergence at one lambda.

The [chain fused lasso benchmark](r-chain-fused-lasso/README.md) compares
Shrinkage with genlasso and penalized at one penalty on a dense Gaussian
problem.

The [clustered lasso benchmark](r-clustered-lasso/README.md) compares Shrinkage
with genlasso on two small, dense Gaussian problems with complete graphs.

The [SLOPE benchmark harness](r-slope/README.md) compares single Gaussian fits
on three Datamonger datasets and records the measurements for the R vignette.

## Allocation and numerical checks

Heap harnesses use DHAT separately from timing. For example:

```sh
devenv shell -- cargo bench --locked --no-default-features \
  --bench lasso_heap
```

The lasso heap harness creates input data before measurement, counts fitting and
its returned result, and checks that dropping the result releases retained
storage. `total_blocks` counts allocations, `total_bytes` is cumulative
requested memory, and `max_bytes` is peak live instrumented heap. None is
process peak RSS. Use the other heap harnesses for their respective solver and
workspace scopes.

Use independent numerical checks outside timers and source-level work counters
inside focused correctness tests. `WorkingSetDiagnostics` distinguishes feature
visits, full checks, restricted checks, and membership changes. Interpret these
in their solver context: a full IRLS check is not interchangeable with a
Gaussian CD check. HybridCoordinateDescent fits also distinguish accepted PG
steps and coordinate sweeps. Avoid adding callbacks to both solvers merely to
obtain convergence plots when independent truncated fits already answer the
question.

## Establish comparable work

Keep the user's solver, workload, and competitor. If no case is specified,
choose a bounded existing case and state the choice. Match data, matrix layout,
precision, normalization, intercept treatment, penalty, initialization, thread
counts, and timing boundaries. Record resolved backend versions and features. A
dense Fortran-contiguous array and a strided view can exercise different work.

Distinguish two questions:

- **Solver effectiveness:** time to a common independently checked accuracy
  target, or quality within the same budget. Retain failures and budget misses.
- **Implementation cost:** identical kernel inputs or matched numerical work.
  Compare feature visits, full checks, inner iterations, matrix products, and
  allocations where relevant. Equal iteration limits do not imply equal work.

Check the actual objective and termination semantics before timing. Preserve
`P(beta_0, beta) = F(beta_0, beta) + R(beta)`, the sample normalization of the
loss, and the complete penalty. Equal tolerance values across packages do not
establish equal accuracy. For lasso, independently evaluate the primal
objective, a feasible dual bound, and KKT violation outside the fit timer. For
other models, use their applicable stationarity or optimality certificate. A
budget-limited fit may supply an intermediate convergence point but does not
certify success. Compare predictions and objective values when coefficients need
not be unique.

Check whether each iteration is a complete working-set sweep, an outer IRLS
step, a proximal step, or a hybrid transition containing multiple inner sweeps.
Identify check frequency, residual refreshes, screening, and working-set growth.
A diagnostic matrix product or prox call is additional work, not an accepted
solver step. Retain algorithm differences as part of the practical competitor
comparison and isolate matched kernels when explaining implementation overhead.
