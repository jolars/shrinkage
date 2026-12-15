# Solvers

Select a solver explicitly after choosing the datafit and penalty. Typed
compositions require an implemented `Solver` capability; unsupported typed
combinations fail to compile. Runtime selections perform capability checks and
return an unsupported-combination error when necessary.

  | Solver                                      | Datafit               | Penalties                                        | Paths                                                        | Default stopping check                              |
  | ------------------------------------------- | --------------------- | ------------------------------------------------ | ------------------------------------------------------------ | --------------------------------------------------- |
  | [Coordinate descent](coordinate-descent.md) | Gaussian              | L1                                               | Explicit and automatic                                       | Relative duality gap; absolute KKT at zero strength |
  | [Proximal gradient](proximal-gradient.md)   | Gaussian and binomial | All seven base penalties and compatible wrappers | Explicit; automatic when the penalty provides PathPenalty    | Absolute full PG mapping                            |
  | [Proximal gradient](proximal-gradient.md)   | Multivariate Gaussian | AxisPenalty with an exact inner prox             | Explicit; automatic with a compatible inner path penalty     | Absolute full PG mapping                            |
  | [IRLS](irls.md)                             | Gaussian and binomial | L1, ridge, elastic net                           | Explicit and automatic when the penalty provides PathPenalty | Absolute original-loss KKT                          |
  | [Hybrid coordinate descent](hybrid.md)      | Gaussian and binomial | SLOPE, fused penalties, overlapping groups       | Explicit and automatic when the penalty provides PathPenalty | Absolute original-loss full PG mapping              |

Coordinate descent and proximal gradient support runtime problems. IRLS and
hybrid use typed problems; selecting them on an erased runtime problem returns
an error. Proximal gradient also supports runtime multivariate problems.

## Interpret convergence

Tolerances have units specific to the selected criterion. A lasso duality-gap
check compares the primal-dual gap with
$\epsilon_{\mathrm{abs}} + \epsilon_{\mathrm{rel}}F_{\mathrm{ref}}$, where
$F_{\mathrm{ref}}$ is the fixed zero-coefficient reference loss. KKT violation
and PG mapping checks use an absolute infinity-norm threshold on the
optimization scale. All default numerical tolerances are `1e-6` in their
respective units.

The PG mapping $M_s$ for the penalized coefficients is

$$
  M_s(\beta_0,\beta)
  = \frac{\beta - \operatorname{prox}_{sR}(\beta - s\nabla_\beta F(\beta_0,\beta))}{s}.
$$

With a fitted intercept, the full check also includes the unpenalized intercept
derivative. Solvers refresh the state used for final checks. Iteration limits
remain independent work budgets and report `IterationLimit`, not convergence.
Check frequencies and iteration units depend on the solver.

## Working sets {#working-sets}

`CoordinateDescent`, `Irls`, `HybridCoordinateDescent`, `ProximalGradient`, and
the `Lasso` builder support working sets. `WorkingSetPolicy::Auto` uses adaptive
sets for single fits and `EverActive` for paths. Override it with
`.working_set_policy(...)`, or use `.working_sets(false)` to disable heuristic
restrictions. Calling `.working_sets(true)` restores `Auto`; the last setter
wins.

```rust
use shrinkage::{CoordinateDescent, WorkingSetPolicy};

let solver = CoordinateDescent::new().working_set_policy(
    WorkingSetPolicy::Adaptive { initial_size: 10, prune: true },
);
```

`EverActive` retains features that become nonzero at accepted iterates,
including previous path points. It discovers activity with a full eligible sweep
or PG transition on a cold start. Complete checks add excluded optimality
violators.

`Adaptive` always retains current nonzeros and fills its budget with the largest
optimality violations, breaking ties by feature index. Separable penalties use
coordinate KKT violations, and proximal and hybrid updates use full PG mapping
components. With `prune: false`, unsuccessful restricted solves retain and
double the set. With `prune: true`, they rebuild around twice the current
support, with the initial size as a floor. Stalled solves increase a persistent
minimum budget, eventually allowing the full problem. The default initial size
is ten; it must be positive. This combines Celer-inspired growth with general
optimality scoring rather than Celer's dual-distance ranking.

Original-loss checks refresh excluded features and certify convergence. IRLS
updates the working set on the original loss and solves each weighted model on
that set. Path points reset certificates and scores, retaining EverActive
history even for increasing or repeated strengths. On eligible decreasing paths,
a sequential strong rule supplies candidates from the preceding converged fit.
Screening controls remain independent of working-set policy.

`working_set_diagnostics()` reports the resolved policy, full and restricted
checks, rebuilds, budget expansions, feature reactivations, eligible dimensions,
and feature and block visits. Counts refer to one fitted model, including its
quadratic subproblems. `task bench:working-sets` compares complete fits and
paths, including starting sizes 10, 100, and 200, at independently checked
accuracy.

## Paths and storage

`Problem::fit_path` accepts an `Explicit` request with penalties in caller order
or an `Automatic` request with a penalty template and sequence options. Both
reuse solver storage. Automatic paths require a null-model calculation and a
penalty-specific maximum-strength and scaling capability. Built-in automatic
paths support L1, ridge, elastic net, SLOPE, fusion penalties, group
infinity-norm penalties, and compatible axis penalties. Ridge has no finite
zero-coefficient threshold for a nonzero null gradient; its default starting
anchor is the maximum absolute null gradient divided by `0.001`. Elastic net
with zero L1 mixing uses the same ridge convention. SLOPE paths multiply the
supplied rank weights by a scalar strength.

No solver forms a Gram matrix or materializes the normalized design by default.
Hybrid solvers can retain cluster aggregates as large as the dense design.
Clustered-lasso, chain fused-lasso, and SLOPE hybrids compress aggregates for
CSC input. See [installation](../../installation.md) for matrix backend
requirements and the [shared conventions](../../modeling.md) for preprocessing.

API:
[`shrinkage::Solver`](https://shrinkage.cc/packages/rust/reference/f80ebf14b213d3129f84bb1ccc4912d7d7123fed16e872d24da1a9f5ef741b0a),
[`shrinkage::StoppingCriterion`](https://shrinkage.cc/packages/rust/reference/3b62080d01f42c76b09853b75250a14941119801c6f676b199a1a311bb65cdcb),
and
[`shrinkage::PathOptions`](https://shrinkage.cc/packages/rust/reference/21f99e48696dcba0a8b440da1f7edf02d640beefa18dad50b5605b9a2811fff1).
