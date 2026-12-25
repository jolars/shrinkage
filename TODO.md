# Shrinkage roadmap

## MVP

### 1. Clustered lasso and the paper's hybrid method

- [x] **Clustered-lasso contract:** Specify uniform all-pairs fusion of signed
  optimization-scale coefficients, with separate nonnegative L1 and fusion
  strengths and each unordered pair counted once. Use Shrinkage's average
  squared loss. To reproduce the research objective, divide both research
  strengths by the observation count `n` and use `Normalization::None` with
  no intercept. Record the conversion of objectives, curvature bounds, and
  stopping tolerances, and test the equivalence. Capture a pinned research
  revision and the contracts from that project's `docs/cluster-updates.md`,
  `docs/pg-partition.md`, and `docs/convergence.md` in this repository.
  Builds must be independent of the research checkout.
- [x] **Clustered-lasso penalty and prox:** Implement value evaluation and the
  complete L1-plus-fusion prox using signed sorting, PAVA, and
  soft-thresholding, with reusable buffers and no explicit pairwise graph.
  Validate strengths and dimensions, and test ties, opposite signs, signed
  zero, each zero-strength limit, the unpenalized case, and independent
  proximal optimality fixtures.
- [x] **Gaussian clustered-lasso baseline:** Fit the complete penalty through
  typed and runtime proximal gradient on dense input. Establish a justified
  full-space proximal-gradient stopping check at the returned coefficients.
  Compare objectives, fitted values, and optimality residuals with
  independent small-problem fixtures, including rank-deficient and
  zero-design cases.
- [x] **Signed cluster state:** Represent exact signed-equality blocks, feature
  membership, aggregate columns, curvatures, and residual state for dense
  Gaussian fits. Normalize signed zero and preserve distinct opposite signs
  and adjacent unequal values. Check coefficient reconstruction, aggregate
  predictions, curvature cross terms, and residual refreshes. Document and
  measure aggregate storage as the cluster count approaches the feature
  count.
- [x] **Exact cluster sweeps:** Implement scalar cluster minimization and a
  deterministic sweep visitation policy. Support crossings, exact-tie
  merges, moving zero blocks, and zero aggregate curvature through the
  weighted-median rule. Compare scalar subproblems with independent
  references and complete sweeps with a reference that rebuilds residuals
  and aggregates after each move. Verify objective descent and state
  invariants.
- [x] **HybridCoordinateDescent iteration:** Start with a full PG step, then
  interleave a configurable finite number of cluster sweeps with full PG
  transitions, initially matching the research setting of five sweeps. Use a
  justified curvature bound for the averaged loss. Refresh residuals and
  rebuild all membership-dependent caches after PG so zero and nonzero
  blocks can split. Require the full-space stopping check, and report PG
  steps, CD sweeps, stopping values, and termination reasons separately.
  Test split-required cases, unchanged sweeps, iteration limits, and
  agreement with the proximal baseline at matched accuracy. Benchmark
  complete solves, including rebuilds and diagnostics, on clustered and
  weakly fused cases.
- [x] **HybridCoordinateDescent normalization and intercepts:** Integrate the
  dense hybrid with fitted lazy normalization and unpenalized intercepts.
  Verify agreement between explicit and lazy normalization and
  prediction-preserving back-transformation. Document that cluster labels
  describe optimization-scale coefficients; scaling can change equality
  among reported original-scale coefficients. Preserve the paper's
  unnormalized, no-intercept configuration as a tested case.

### 2. Chain fused lasso

- [x] **Chain fused-lasso contract:** Define the L1-plus-fusion objective on
  adjacent coefficients, with independent strengths and validated edge
  weights. Count each edge once and preserve the average-loss convention.
  Fused blocks are contiguous constant segments; equal values on separate
  segments remain separate blocks. Record the contract in `DESIGN.md`, and
  test zero-strength limits, empty chains, and single-feature cases.
- [x] **Chain fused-lasso penalty and prox:** Implement penalty evaluation and a
  validated complete proximal map with reusable storage. Support the
  documented edge weights, and state accuracy requirements if the prox is
  iterative. Test independent small-problem references, constant segments,
  zero coefficients, and each zero-strength limit. Establish Gaussian
  proximal-gradient reference fits before adding the hybrid.
- [x] **Fused-segment updates:** Represent contiguous fused segments, aggregate
  columns, and boundary edge weights. Implement exact scalar segment
  updates, crossings, adjacent merges, and zero-curvature handling. Compare
  updates and complete sweeps with independent restricted problems, and
  check reconstruction, residuals, and objective descent.
- [x] **Chain fused-lasso hybrid:** Interleave segment sweeps with full PG steps
  that rebuild segments and permit splitting. Reuse the validated
  scheduling, stopping, and diagnostic machinery where applicable. Integrate
  normalization and intercepts, compare complete fits with the proximal
  baseline, and benchmark setup, rebuilds, allocations, and solve time.

### 3. SLOPE

- [x] **SLOPE cluster state:** Build on the exact prox to represent coefficient
  ordering, signs, and equal-magnitude clusters, including the zero block.
  Use signed aggregate columns and retain individual coefficient signs. Test
  ties, opposite signs, permutations, repeated and zero weights, and
  coefficient and prediction reconstruction.
- [x] **SLOPE cluster updates:** Implement exact Gaussian cluster-coordinate
  sweeps with residual updates, rank-dependent weight sums, crossings, sign
  changes, merges, and zero-curvature handling. Hold the zero block fixed
  during restricted sweeps and allow full PG steps to reactivate its
  coordinates. Verify scalar updates against independent subproblems and
  check objective descent and state invariants.
- [x] **SLOPE hybrid iteration:** Alternate cluster sweeps with full PG steps
  that rebuild ordering, signs, and clusters and allow splitting. Reuse
  workspaces and common controls while preserving SLOPE's cluster semantics.
  Require full optimality checks, and test merges, splits, iteration limits,
  and agreement with the proximal-gradient baseline.
- [x] **SLOPE normalization and solver comparison:** Integrate dense lazy
  normalization and unpenalized intercepts. Check explicit/lazy agreement
  and prediction-preserving back-transformation, and document the scale on
  which clusters are defined. Benchmark complete hybrid and proximal fits on
  distinct, tied, and highly clustered solutions.

### 4. Logistic regression through IRLS

- [x] **HybridCoordinateDescent quadratic subproblems:** Extend the existing
  curvature and IRLS capabilities to weighted Gaussian subproblems for
  clustered lasso, chain fused lasso, and SLOPE. Provide compatible proximal
  and hybrid inner solvers with reusable weighted summaries, aggregates, and
  residual storage. Test weighted scalar updates, zero weights and
  curvatures, and agreement with independently solved quadratic subproblems.
- [x] **Logistic hybrid IRLS:** Integrate the three penalties with stable
  binomial weights, an unpenalized intercept, controlled inner accuracy, and
  globalization against the original penalized logistic objective. Rebuild
  curvature-dependent state as weights change, and certify convergence using
  full original-loss optimality checks. Compare with proximal-gradient
  references, including extreme logits, separated data, normalization,
  failed inner solves, and iteration limits. Report inner and outer work
  separately and benchmark complete fits.

### 5. Screening rules and working sets

- [x] **Screening certificates:** Add original-problem certificates and safe
  spheres for Gaussian and binomial losses with the complete MVP penalties.
  Validate normalization, free intercepts, rank deficiency, SLOPE weights,
  and zero-strength fallbacks independently. Keep original-space mapping
  stopping; the feasible zero certificate can remain loose in degenerate
  cases.
- [x] **Dynamic zero screening:** Enable Gap Safe zero restrictions by default
  in HybridCoordinateDescent and proximal gradient, including existing
  proximal paths and runtime composition. Preserve every removed-zero
  interaction in the exact objective, skip screened matrix work, and expose
  controls and diagnostics. Validate strict boundaries, conservative
  rounding, original-space results, path resets, and agreement with
  unscreened fits. Benchmark complete enabled and disabled solves,
  allocations, and memory at matched accuracy.
- [ ] **Fusion screening:** Add certified equality restrictions, including
  clustered-lasso fusion where safe. Preserve original feature masses and
  the exact reduced penalty, validate lifting and strict boundaries
  independently, and rebuild certificates at every path point.
- [x] **HybridCoordinateDescent working sets:** Extend existing working-set
  machinery to select coefficients or clusters using full optimality
  violations. Permit excluded coordinates to reactivate and clusters to
  split. Refresh eligibility after PG transitions, IRLS weight changes, and
  path-strength changes. Test deliberately omitted violators, compare with
  full sweeps, and require a full original-loss check before accepting
  convergence.
- [x] **Screening and working-set integration:** Expose independent controls and
  diagnostics for supported screening and working sets in coordinate
  descent, separable IRLS, and HybridCoordinateDescent, including existing
  coordinate and IRLS paths. Compare policies and enabled and disabled
  combinations at matched accuracy, including warm starts and IRLS.
  Benchmark complete solve time, certificate passes, rebuilds, active
  dimensions, allocations, and memory.

### 6. Paths, cross-validation, and plotting

- [x] **HybridCoordinateDescent regularization paths:** Extend existing
  warm-start paths to all three hybrid solvers. Support explicit L1/fusion
  strength pairs for clustered and chain fused lasso, including fixed-ratio
  sequences, and scaled SLOPE weight profiles. Retain all tuning parameters
  and per-point diagnostics, rebuild cluster and screening state correctly,
  and compare with cold fits. Automatic sequences require a justified null
  model and tuning direction for the complete penalty.
- [x] **Logistic hybrid paths:** Reuse IRLS workspaces and warm starts across
  tuning points for all three penalties. Refresh weighted summaries, working
  sets, and screening eligibility, and preserve inner and outer diagnostics.
  Compare with cold logistic fits, test boundary null models and failures,
  and verify original-scale predictions at every path point.
- [x] **Cross-validation folds and metrics:** Add validated user-supplied and
  seeded fold assignments, including binomial stratification, and
  family-appropriate scoring for Gaussian and logistic models. Document
  score normalization and aggregation, and test coverage, invalid folds,
  reproducibility, and degenerate training folds.
- [x] **Cross-validation paths:** Fit preprocessing and any automatic path
  anchors using training-fold data only. Define comparable tuning candidates
  across folds while preserving independent fusion strengths and SLOPE
  weight profiles. Reuse each fold's path workspace, verify held-out
  predictions against independent fits, and check absence of preprocessing
  and tuning-grid leakage with targeted fixtures.
- [x] **Cross-validation selection:** Aggregate scores and uncertainty, expose
  minimum-error and one-standard-error selection rules, and refit the chosen
  tuning point on all training observations. Document tuning order for
  multiple strengths. Test failed and nonconverged fits, ties, independently
  checked selections, and reproducibility for all three penalties and both
  families.
- [ ] **Coefficient-path plotting:** Add an optional Python plotting layer over
  path results for all three penalties. Show the tuning direction,
  coefficient scale, and selected points clearly, including clustered and
  fused coefficient trajectories. Return plot objects for customization,
  keep plotting dependencies optional, and verify plotted data and
  noninteractive rendering with runnable examples.
- [x] **Cross-validation plotting:** Plot mean validation scores, uncertainty,
  and selected tuning points from cross-validation results. Support the
  documented multi-parameter tuning representation and both selection rules.
  Verify plotted values against result arrays and add an example that fits,
  selects, refits, and plots through the installed Python package.

### 7. Complete the Python MVP surface

- [x] **Python hybrid fitting and prediction:** Expose clustered lasso, chain
  fused lasso, and SLOPE through the Rust fitting facade, with Gaussian
  hybrids and logistic IRLS using hybrid inner solves. Provide explicit
  solver choice, penalty parameters, normalization, stopping controls,
  screening, working sets, and diagnostics. Preserve the dense input and GIL
  contracts, verify Rust/Python agreement, and return actionable
  compatibility errors.
- [x] **Python paths:** Bind Gaussian and logistic paths for all three penalties
  with explicit output shapes, complete tuning metadata, per-point
  diagnostics, and prediction. Compare warm starts, failures, screening,
  working sets, and predictions with Rust paths in installed-package tests.
- [x] **Python cross-validation:** Bind fold configuration, scoring, selection,
  and refitting, and connect the result objects to plotting. Verify selected
  penalties, uncertainty, refits, failure handling, and leakage checks
  against Rust results. Add an installed-package workflow for each MVP
  penalty and family.

## Additional work

### Broader penalties and solvers

#### Penalty composition

- [ ] **Disjoint group composition:** Apply a complete vector penalty to each
  validated disjoint group with reusable gather/scatter buffers. Check value
  and proximal agreement with independent group calculations.
- [ ] **Penalty sums:** Represent independently weighted sums for value
  evaluation and explicit splitting solvers. Require a separately
  implemented complete prox before exposing a sum to proximal gradient.

#### Convex penalties

- [ ] **Group LASSO paths:** Add warm-start paths with reusable workspaces for
  group-penalty strengths, and compare with cold fits. Require a justified
  null model and maximum-penalty calculation before exposing automatic
  sequences.
- [ ] **Sparse-group lasso:** Implement the complete prox for L1 plus disjoint
  group L2 penalties. Check limiting cases against lasso and group lasso,
  and verify proximal optimality.
- [ ] **Group SLOPE:** Implement the penalty and complete prox for disjoint
  groups under documented group-size and weight conventions. Check equal
  group norms, ordering, zero groups, and proximal optimality.
- [ ] **Overlapping groups:** After an explicit splitting solver is available,
  support one documented overlapping-group formulation. Test shared
  coefficients and compare small solutions with an independent reference.
- [ ] **Nuclear norm:** Implement matrix penalty evaluation and singular-value
  thresholding for one optional linear algebra backend. Verify layout,
  rank-deficient cases, and proximal optimality.
- [ ] **Coefficient bounds:** Add validated lower and upper bounds as an
  indicator penalty with an exact projection. Test feasibility, infinite
  endpoints, fixed coordinates, and small constrained fits.
- [ ] **Additional constraints:** Select one concrete constraint needed by a
  supported model, document its projection or splitting requirements, and
  add a separate implementation item with acceptance checks.

#### Convex solvers

- [ ] **FISTA:** Add accelerated proximal gradient for the existing smooth
  datafits and complete convex proximal terms, reusing product workspaces
  and backtracking. Document assumptions, check convergence at the returned
  iterate, and compare fits and work counts with proximal gradient.
- [ ] **Three-operator splitting:** Add an oracle and iteration for a smooth
  term plus two separately proximable convex terms. Start with one Gaussian
  penalty-plus-bounds example, document step assumptions, and verify a
  justified fixed-point stopping criterion.
- [ ] **ATOS:** Add adaptive three-operator splitting using the validated
  three-operator formulation. Document adaptation assumptions, report step
  and line-search diagnostics, and compare solutions and work counts with
  fixed-step three-operator splitting.
- [ ] **ADMM splitting:** Define one Gaussian penalty split, its subproblem
  contracts, and primal and dual residual conventions. Implement the oracle
  with tests for its operators and error propagation.
- [ ] **ADMM quadratic subproblem:** Implement the Gaussian coefficient
  subproblem for that split using products and reusable solve storage.
  Verify solve residuals and failures without forming a Gram matrix by
  default.
- [ ] **ADMM iteration:** Combine the validated split and subproblem solver with
  dual updates and residual-based stopping. Compare Gaussian lasso solutions
  with existing solvers, and test iteration and inner-solve limits.

#### Nonconvex penalties and methods

- [ ] **MCP penalty:** Implement MCP values and scalar coordinate subproblems
  with validated shape parameters. Test thresholds, boundary cases, and
  subproblem optimality against an independent scalar reference.
- [ ] **SCAD penalty:** Implement SCAD values and scalar coordinate subproblems
  with validated shape parameters. Test thresholds, boundary cases, and
  subproblem optimality against an independent scalar reference.
- [ ] **Gaussian MCP fitting:** Add coordinate descent using the MCP subproblem,
  explicit initialization, and a justified stationarity check. Test multiple
  starts and report local convergence separately from convex guarantees.
- [ ] **Gaussian SCAD fitting:** Add coordinate descent using the SCAD
  subproblem and the established nonconvex diagnostics. Verify stationarity
  and initialization sensitivity without requiring identical local
  solutions.
- [ ] **Group MCP penalty:** Implement disjoint-group MCP values and valid block
  subproblems. Verify block optimality on small independent reference cases
  and check reduction to scalar MCP for singleton groups.
- [ ] **Gaussian group MCP fitting:** Add block descent using the validated
  group MCP subproblem. Check final stationarity, initialization
  sensitivity, and agreement with scalar MCP fits for singleton groups.
- [ ] **Group SCAD penalty:** Implement disjoint-group SCAD values and valid
  block subproblems. Verify block optimality on small independent reference
  cases and check reduction to scalar SCAD for singleton groups.
- [ ] **Gaussian group SCAD fitting:** Add block descent using the validated
  group SCAD subproblem. Check final stationarity, initialization
  sensitivity, and agreement with scalar SCAD fits for singleton groups.
- [ ] **Majorization-minimization:** Implement one Gaussian MCP or SCAD
  formulation with explicit surrogate and inner-solve requirements. Verify
  surrogate validity, objective descent, and the final stationarity check.
- [ ] **Difference-of-convex fitting:** Implement one MCP or SCAD decomposition
  using an existing convex subsolver. Document inner tolerances and compare
  stationarity and initialization sensitivity with coordinate descent.
- [ ] **Specialized solver comparison:** Benchmark implemented block and
  nonconvex methods on documented supported combinations. Compare convex
  solutions where applicable and nonconvex stationarity otherwise; record
  evidence before adding solver-selection preferences.

### Additional outcomes and statistical semantics

#### Weights, offsets, and GLMs

- [ ] **Weight conventions:** Specify observation-weight validation, loss
  normalization, zero-weight behavior, and how weights affect fitted
  preprocessing and null models. Record the decision in `DESIGN.md`.
- [ ] **Weighted Gaussian fits:** Apply the documented weight conventions to
  Gaussian proximal fits. Test derivatives, zero weights, intercepts, and
  agreement with independently computed weighted least squares cases.
- [ ] **Weighted binomial fits:** Add observation weights to binomial proximal
  fits using the same conventions. Check derivatives, extreme predictors,
  and independent weighted reference fits.
- [ ] **Gaussian offsets:** Add validated predictor offsets to Gaussian proximal
  fits and prediction. Check dimensions, finite values, intercept
  interaction, and coefficient back-transformation.
- [ ] **Binomial offsets:** Extend the offset contract to binomial proximal fits
  and prediction. Check extreme predictors, intercept interaction, and
  independent reference fits.
- [ ] **Weighted and offset Gaussian paths:** Extend Gaussian null models,
  maximum penalties, and warm-start paths to weights and offsets. Compare
  with cold fits and test degenerate null models.
- [ ] **Weighted and offset binomial paths:** Extend binomial null models,
  maximum penalties, and warm-start paths to weights and offsets. Compare
  with cold fits and reject unsupported boundary null models.
- [ ] **Poisson datafit:** Implement stable Poisson loss and predictor
  derivatives with validated responses, weights, and offsets. Document loss
  normalization and test finite differences and overflow behavior.
- [ ] **Poisson fitting:** Fit Poisson models through proximal gradient with
  intercepts and original-scale prediction. Verify independent reference
  fits, all-zero responses, and numerical and iteration-limit diagnostics.
- [ ] **Poisson paths:** Implement the supported null model and maximum-penalty
  calculation, including weights and offsets. Compare warm paths with
  independent cold fits and reject nonfinite null optima.
- [ ] **Next GLM:** Select one additional family with a concrete use case.
  Specify its response, link, weight, offset, and intercept conventions, and
  add separate datafit and fitting tasks.

#### Multinomial and multivariate models

- [ ] **Multinomial conventions:** Choose identifiability, class encoding,
  coefficient layout, intercept handling, and penalty axes. Document how
  these choices affect prediction and normalization.
- [ ] **Multinomial datafit:** Implement stable loss and predictor gradients
  under those conventions. Validate class inputs and check finite
  differences, extreme logits, and invariance properties.
- [ ] **Multinomial fitting:** Add proximal fitting with the chosen
  identifiability constraint and existing compatible penalties. Verify
  probabilities, back-transformation, and independent reference fits.
- [ ] **Multivariate model extension:** Select the next multivariate datafit and
  specify response coupling, coefficient layout, and penalty axes. Add
  separate datafit and solver-integration tasks for that model.
- [ ] **Multivariate group penalties:** Integrate the implemented group and
  sparse-group penalties with feature rows of multivariate Gaussian
  coefficients. Test axis semantics, intercept exclusion, and reference
  solutions with coupled responses.

#### Survival models

- [ ] **Cox response and risk sets:** Validate event indicators and times,
  choose a tie convention, and implement reusable risk-set ordering. Test
  tied times, censored observations, and invalid inputs.
- [ ] **Cox datafit:** Implement partial likelihood and predictor gradients with
  the chosen tie convention. Keep risk-set coupling in the datafit, and
  verify derivatives and independent likelihood calculations.
- [ ] **Cox fitting:** Add proximal fitting with documented normalization,
  intercept, weight, and offset support. Verify stationarity and independent
  reference fits, and reject unsupported metadata explicitly.
- [ ] **Stratified Cox:** Extend risk sets, loss, and fitting to validated
  strata. Compare with sums of stratum-specific likelihoods and reference
  fits, including strata with no events.

#### Further curvature-based solvers

- [ ] **Further specialized methods:** Choose one additional datafit/solver
  pairing only after its required curvature or product capability is
  justified. Add a bounded implementation task and reference checks.

### Out-of-core execution

The design matrix can exceed RAM. Observation vectors, row indices, coefficients
and fitted paths still reside in memory. LazyMatrix provides the readers and
matrix operations. Shrinkage schedules folds and owns the solver workspaces and
column cache.

#### Implemented and measured

- [x] Verify file compatibility with double-precision `bigstatsr::FBM`,
  single-file `bigmemory::big.matrix`, NumPy `memmap`, and `.npy` fixtures.
  Check layout, payload offset, byte order, partial blocks, and dense fit
  parity. See the [fixture generators](tests/fixtures/buffered/README.md).
- [x] Support buffered proximal fits, explicit and automatic paths,
  cross-validation and prediction in [R](packages/r/README.md) and
  [Python](packages/python/README.md). Accept packed R files, single-file
  `big.matrix` and `FBM` objects, and direct NumPy mappings in C or Fortran
  order. Reject unsupported views, encodings and solver combinations.
- [x] Compare [full scans and individual column
  reads](benches/benchmarking.md#full-scans-and-single-columns) on packed
  files. Measure time, read calls, transferred bytes, and peak RSS.
- [x] Choose block shapes using LazyMatrix access hints and the memory budget.
  Prefer complete columns for R backing files and complete rows for C-order
  arrays when they fit. Measure actual reads for each layout.
- [x] Support single-precision storage in R and Python with double-precision
  computation. Recognize reserved missing values in float FBM and big.matrix
  files.
- [x] Support `bigstatsr::FBM.code256` for buffered fits and predictions. Reject
  nonfinite codes only when they occur in the data.
- [x] Stream packed signed and unsigned integers in R and Python. Preserve R
  missing-value conventions and reject inexact conversions to doubles.
- [x] Stream training and validation rows for file-backed cross-validation. Fit
  normalization on training rows alone and compare fold predictions and
  scores with in-memory designs.
- [x] Fit file-backed Gaussian lasso paths with working sets in Rust and R. Use
  borrowed columns where available, reuse correlations at warm starts and
  check all features for convergence. Test read failures and compare with
  in-memory fits.
- [x] Cache active columns across sweeps and reuse them in residual and paired
  correlation checks. Verify eviction and agreement with caching disabled.
  Choose the [default cache
  budget](benches/benchmarking.md#choosing-a-column-cache-budget) of 128 MiB
  from measurements.
- [x] Compare [binary and Zarr proximal
  fits](benches/benchmarking.md#file-backed-proximal-fits) and benchmark
  [serial and parallel R cross-validation against
  biglasso](benches/benchmarking.md#serial-and-parallel-comparison-with-biglasso)
  at matched accuracy. See [automatic parallel
  fitting](#automatic-parallel-fitting) for fold scheduling, scoring and
  refit measurements.

#### Release checks

- [ ] Check allocation and buffer bounds for the current solvers, including
  concurrent folds and the full-data refit. Detect full-matrix copies and
  test undersized buffers and disabled caches.
- [ ] Benchmark cold reads with a packed matrix larger than available RAM.
  Compare block sizes, cache budgets and worker counts. Report passes,
  logical and physical reads, peak memory, elapsed time and numerical
  agreement. Use smaller cases for the in-memory comparison.
- [ ] After LazyMatrix publishes the buffered APIs, update the dependency and
  lockfiles. Remove the local override from benchmark instructions. Document
  binary input without optional storage dependencies and the optional Zarr
  adapter.
- [ ] Verify Rust, R and Python builds against the published crate without local
  overrides. Check the R build on Rust 1.84 and repeat the serial and
  parallel biglasso comparison with the final cache and refit changes.
- [ ] Vendor registry crates in the R release archive and verify installation
  with an empty Cargo cache.

#### Future storage and execution work

- [ ] Expose file-backed Gaussian lasso coordinate descent in Python. Compare
  mapped paths, predictions and CV results with in-memory fits.
- [ ] Evaluate HDF5 and sparse file-backed inputs for Bioconductor and AnnData
  once LazyMatrix provides the corresponding storage capabilities.
- [ ] Extend block selection with user-configurable memory limits. Account for
  backend decoding and distinguish hard limits from estimates.
- [ ] Extend thread and cache controls with explicit permissions for temporary
  copies, transposes, conversions and disk caches. Reject prohibited
  operations before execution.
- [ ] Expose diagnostics for passes, block reads and bytes. Distinguish backend
  measurements from estimates and test counters on small fits.

#### Observation vectors larger than RAM

- [ ] Define fallible block access, lifetime and temporary storage for one
  file-backed `O(n)` solver vector. Keep essential `O(p)` state in RAM.
- [ ] Implement the workspace for a Gaussian solver. Check allocation bounds,
  compare with the RAM workspace and inject failures during updates and
  final checks.
- [ ] Accumulate Gaussian loss and gradients in reusable blocks. Compare with
  full-vector evaluation, including normalization, intercepts and injected
  read failures.
- [ ] Extend blockwise loss and gradient accumulation to binomial models. Check
  extreme predictors and agreement with in-memory fits.

### Bindings, selection, and model evaluation

#### Runtime specifications and selection

- [ ] **Runtime fit specifications:** Extend the first-release runtime API to
  remaining implemented families and layouts with validated penalty, solver,
  and normalization specifications. Test typed/runtime agreement and
  actionable compatibility errors.
- [ ] **Runtime path specifications:** Extend runtime path specifications to the
  remaining implemented families and layouts. Preserve independent penalty
  strengths and compare ordering, warm starts, and failures with typed
  paths.
- [ ] **Runtime prediction:** Extend runtime prediction to the remaining
  implemented families and layouts, with supported response transformations.
  Verify original-scale coefficients, preprocessing, offsets, and errors on
  incompatible inputs.
- [ ] **Compatibility matrix expansion:** Extend the first-release tested matrix
  of families, penalties, solvers, layouts, and storage capabilities. Link
  unsupported selections to useful alternatives.
- [ ] **Automatic solver selection:** Implement a documented deterministic
  `auto` policy using the compatibility matrix, efficient storage access,
  memory policy, and measured solver preferences. Report the selected solver
  and test explicit overrides and unsupported requests.

#### Python extensions

- [ ] **Python penalty coverage:** Expose remaining implemented Rust penalties
  and compositions beyond the MVP, including ridge, elastic net, and Group
  LASSO. Preserve their parameters and diagnostics, and compare fitting,
  prediction, and supported paths with Rust results.
- [x] **Python sparse input:** Add a checked sparse CSC input contract and bind
  the compatible Rust fits and paths. Verify ownership, copies, validation,
  and agreement with dense input, and keep the advertised solver coverage
  within the tested matrix.

#### Python support for clustlasso-cd

Run the Shrinkage fits for the [clustlasso-cd competitor
benchmarks](https://github.com/jolars/clustlasso-cd/tree/main/experiments/competitors)
through the public Python API. The dense API already covers clustered lasso,
weighted chain fused lasso, and SLOPE with Gaussian and logistic loss. Add the
remaining Gaussian models and the input and stopping options needed for the
benchmark cases.

- [x] **Structured penalties.** Bind the existing Rust `GraphFusedLasso`,
  `HypergraphTotalVariation`, and `GroupLinf` penalties through `Problem`,
  with Gaussian `HybridCoordinateDescent` and `ProximalGradient` fits.
  Preserve edge and hyperedge weights, overlapping groups, and each
  penalty's strength parameters. Compare objectives, predictions, and
  available gap diagnostics with typed Rust fits and independent
  small-problem references.
- [x] **Sparse designs.** Implement the CSC input contract above for SciPy
  matrices and arrays. Reuse the Rust sparse backend and validate indices,
  pointers, shapes, and finite values. Document copies and check agreement
  between dense and sparse fits and predictions. Cover Gaussian and logistic
  clustered lasso paths first, then the Gaussian TV and overlapping-group
  fits. Verify that sparse input stays sparse through preprocessing and
  fitting, including identity, row-selection, and sparse blur designs used
  by the TV studies.
- [x] **Duality-gap stopping.** Add a relative gap criterion to the structured
  Rust solvers where a feasible certificate is available, then expose it in
  Python. Scale the tolerance by the fixed null loss and check the full
  original objective, including in logistic IRLS and with screening enabled.
  Test loose certificates, degenerate null loss, and iteration limits. Keep
  the benchmark's independent certificate as the acceptance check.
- [x] **Clustered-lasso paths.** Fit the shared explicit strength grid for
  Gaussian Koussounadis2014 and logistic RCV1 at relative gap targets of
  `1e-4`, `1e-5`, and `1e-6`. Verify the warm starts, L1 and fusion weights,
  per-point status, and screening and working-set diagnostics against the
  benchmark protocol. Use the same grid for every timed method. The
  independent evaluator certified all 570 fits from an installed wheel. One
  Gaussian proximal-gradient point reached the iteration limit at the
  tightest null-loss tolerance.
  [Reproduction](packages/python/benchmarks/README.md#clustered-lasso-paths)
- [ ] **Benchmark adapters and release.** Run tractable checks from an installed
  wheel, then exercise the public API on SLOPE, weighted chain fused lasso,
  sparse clustered lasso, graph TV, hypergraph TV, and overlapping group
  norms. Match preprocessing, intercepts, weights, and observation
  operators. Include setup and binding copies in fit time, record the wheel
  version and native extension hash, and retain fits that miss the accuracy
  target. Document the tested combinations, release the Python package, and
  update the research pin and adapters once the wheel passes those checks.

#### R bindings

- [ ] **R input contract:** Add the minimal optional binding package and
  validate matrix ownership, lifetime, layout, and mutability. Test accepted
  zero-copy inputs and explicit copies or errors for other inputs.
- [ ] **R fitting and prediction:** Expose Gaussian lasso through the runtime
  facade with fitted diagnostics, prediction, and translated errors. Compare
  with Rust results and keep callbacks outside numerical loops.
- [ ] **R paths:** Expose explicit and automatic regularization paths with
  validated output shapes and independent penalty strengths. Compare
  predictions, diagnostics, and failures with Rust paths.
- [ ] **R cross-validation:** Bind the Rust cross-validation API and verify
  selected penalties, refits, and leakage checks against Rust results.

#### Coverage and documentation

- [ ] **Binding coverage plan:** After the first fit/path/predict interfaces
  work, list remaining implemented families and input backends for each
  language. Add one bounded integration task per family or backend, with
  Rust parity and ownership checks.
- [ ] **Extended statistical API documentation:** Document newly supported
  objectives, normalization, intercepts, weights, offsets, stopping
  tolerances, and diagnostics for the public runtime and binding interfaces.
- [ ] **Rust user examples:** Extend runnable runtime fit, path, prediction, and
  cross-validation examples. Verify outputs against shared reference cases.
- [ ] **Python user examples:** Extend runnable binding examples for fitting,
  paths, prediction, and cross-validation. Verify agreement with the Rust
  examples and document input ownership and copies.
- [ ] **R user examples:** Add runnable binding examples for fitting, paths,
  prediction, and cross-validation. Verify agreement with the Rust examples
  and document input ownership and copies.
- [ ] **Performance documentation:** Publish measured performance for supported
  typed, runtime, and binding combinations, including copies, allocations,
  and memory. Keep advertised coverage within the tested matrix.

### R package benchmarks

Extend the [Gaussian lasso benchmark against glmnet](benches/r-glmnet/README.md)
one penalty at a time. Start with single-threaded Gaussian fits. Match inputs,
intercepts, preprocessing, and penalties. Check the objective and optimality
independently before comparing fit times. Include solver setup in the timing and
record package versions.

- [x] **SLOPE:** Compare with the released R package's hybrid solver at one
  penalty on three Datamonger datasets. Record fits at matched accuracy in
  the [Quarto vignette](packages/r/vignettes/slope-benchmark.qmd).
- [x] **Chain fused lasso:** Compare genlasso's path through a requested lambda
  and penalized's single fit with Shrinkage on a dense, full-column-rank
  design. The [benchmark](benches/r-chain-fused-lasso/README.md) checks the
  objective and relative duality gap for all three packages.
- [x] **Clustered lasso:** Compare genlasso's complete graph path through a
  requested lambda with Shrinkage on two small, full-column-rank designs.
  The [benchmark](benches/r-clustered-lasso/README.md) checks the objective
  and relative duality gap for both packages.
- [ ] **Hypergraph total variation:** Expose the penalty in R, then compare with
  `CVXR` and Clarabel. Use lower and upper bounds on the coefficients in
  each hyperedge to model its weighted range, alongside the L1 penalty.
  Match the [existing reference
  fixtures](scripts/hypergraph_total_variation_fixtures.py) and start with
  overlapping hyperedges of size three or larger. [CVXR solver
  reference](https://www.cvxgrp.org/CVXR/reference/psolve.html)

### Optional accelerators

- [ ] **Accelerator workload:** Select one representative bulk workload and
  optional device backend after the CPU interfaces are proven. Record CPU
  baselines and define numerical and performance acceptance checks.
- [ ] **Device storage:** Add optional device buffers and explicit upload and
  download operations for that backend. Validate shape, ownership, and
  lifetime contracts without requiring host slices in universal interfaces.
- [ ] **Device products:** Implement forward and transpose products for the
  selected workload. Compare with CPU kernels and test backend failures and
  transfer accounting.
- [ ] **Device datafit:** Implement loss and gradient kernels for the selected
  datafit, including reductions and intercept handling. Verify CPU agreement
  across ordinary and extreme inputs.
- [ ] **Device proximal map:** Implement the workload's complete proximal term
  with reusable device scratch storage. Check proximal optimality and CPU
  agreement.
- [ ] **Device solver:** Connect the validated kernels through a device oracle
  and iteration routine. Keep matrices, coefficients, gradients, and scratch
  storage on the device between iterations, and report transfer diagnostics.
- [ ] **Device fit verification:** Compare complete CPU and device fits,
  stopping diagnostics, and original-scale predictions. Test iteration
  limits, backend errors, and the lean build without GPU dependencies.
- [ ] **Accelerator benchmarks:** Measure transfers, device memory, kernel work,
  and end-to-end time against the CPU baseline. Document which workload
  sizes benefit before recommending device execution.

### Other deferred work

- [ ] **Original-scale L1:** Derive and implement the transformed weighted L1
  subproblem under nontrivial normalization. Verify equivalent predictions
  and objectives against an explicitly transformed reference problem.
- [ ] **Other original-scale penalties:** Choose one additional penalty only
  when a consumer needs it. Derive its transformed subproblem and add a
  separate implementation task; reject unsupported original-scale requests.
- [ ] **Workspace split assessment:** Use actual dependency-isolation or reuse
  requirements to decide whether one concrete crate boundary is justified.
  Record the decision and add a migration task only if needed.
- [ ] **Selection planner assessment:** Use measured failures or costs of the
  deterministic `auto` policy to identify one needed improvement. Specify
  its inputs, benchmark, and a separate implementation task.

Distributed execution, general symbolic optimization, out-of-core coefficient
vectors, and global optimization of arbitrary nonconvex objectives remain
outside the initial scope.

## Automatic parallel fitting

### File-backed fits

- [x] Run buffered CV folds concurrently in R and Python. Give each active fold
  its own buffers and keep training paths sequential. Measure [concurrent
  reads on Unix](benches/benchmarking.md#concurrent-reads-on-unix).
- [x] [Score up to eight penalties per
  scan](benches/benchmarking.md#scoring-multiple-penalties-per-scan) with
  LazyMatrix batched products. Bound prediction storage per fold by 1 MiB or
  one prediction vector, whichever is larger.
- [x] Divide the Gaussian lasso column cache among concurrent folds and [restore
  the full budget for the
  refit](benches/benchmarking.md#cache-allocation-during-the-full-data-refit).
- [x] [Parallelize paired correlations during the Gaussian lasso
  refit](benches/benchmarking.md#parallel-paired-correlations-during-the-refit)
  for large designs with packed column-major storage or single-column
  blocks. Preserve row order within each dot product and keep coordinate
  updates serial.

### In-memory fits

Use the thread budget for independent work within a single fit. For paths,
prioritize path intervals and use matrix kernels when there is too little
interval work to fill the pool. For CV, assign workers to folds first and lend
idle workers to path intervals within folds.

- [ ] Benchmark the break-even points for parallel normalization and CV on dense
  and CSC inputs. Measure peak memory from concurrent fold copies. Use the
  results to refine the automatic worker budget and limit fold concurrency
  where copying the training designs would use too much memory.
- [x] Wire the existing Gaussian lasso interval scheduler into Python and R
  paths and CV. Enable interval scheduling where it beats sequential warm
  starts at matched accuracy. Size the pool for path work as well as matrix
  size, and let CV retain workers beyond the fold count when paths can use
  them. Share idle workers across eligible folds, including when every
  worker started on a fold. Use the full budget for the full-data refit.
- [x] Forward LazyMatrix's shared column views through `ParallelMatrix` under
  the matrix execution policy. Use them for IRLS weighted column summaries
  and for transposed products on large proximal working sets. Keep these
  kernels serial while path intervals or folds occupy the pool.
- [x] Parallelize full residual and dual correlations in Gaussian coordinate
  descent and full KKT gradients in IRLS. Preserve sequential residual
  updates within each sweep.
- [x] Use LazyMatrix's parallel forward and transpose products for eligible
  proximal-gradient fits within the fit's thread budget. Benchmark dense and
  CSC inputs at matched solution accuracy.
- [ ] Use LazyMatrix's batched products across responses in multivariate
  proximal fits.
- [ ] Batch candidate penalties when scoring in-memory validation folds. Bound
  prediction workspace and respect the fold's thread budget.
- [ ] Benchmark borrowed `IndexedRows` views for held-out scoring to reduce
  copying and peak memory during concurrent CV. Benchmark borrowed training
  subsets separately because coordinate sweeps revisit the same columns.

### Worker pools

- [x] Measure [Rayon pool startup
  costs](benches/benchmarking.md#rayon-pool-overhead) for minimal dispatches
  and Gaussian lasso fits with fresh and reused pools.
- [ ] Evaluate fork-safe pool reuse and worker sharing across independent calls
  from the same process.
