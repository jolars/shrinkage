# Hybrid coordinate descent

`HybridCoordinateDescent` alternates proximal-gradient transitions with exact
updates of coefficient blocks. Gaussian problems use the original quadratic
loss. Binomial problems use weighted hybrid subproblems inside IRLS, with
backtracking on the original objective.

Clustered lasso groups equal signed effects. Chain fused lasso groups contiguous
equal segments, and SLOPE groups equal magnitudes while retaining individual
signs. Graph fused lasso links equal coefficients along edges. Hypergraph total
variation links coefficients tied at a hyperedge minimum or maximum. PG
transitions can split blocks and reactivate selected zero coefficients.

## Fit clustered lasso

```rust
use faer::{Col, Mat};
use shrinkage::{ClusteredLasso, Gaussian, HybridCoordinateDescent, Problem, Termination};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Mat::from_fn(8, 3, |i, j| ((i * 7 + j * 3) % 11) as f64 - 5.0);
    let y: Vec<_> = (0..8).map(|i| 2.0 + x[(i, 0)] + x[(i, 1)]).collect();
    let fit = Problem::new(&x, Gaussian::new(&y))
        .with_solver(&HybridCoordinateDescent::<Col<f64>>::new())
        .fit(&ClusteredLasso::new(0.05, 0.1))?;
    assert_eq!(fit.termination(), Termination::Converged);
    println!("Cluster labels: {:?}", fit.cluster_labels());
    println!("Cluster values: {:?}", fit.cluster_values());
    Ok(())
}
```

## Controls and convergence

The default schedule starts with one PG transition on the working set, then
alternates five block sweeps with another PG transition. The Gaussian budget is
10,000 PG transitions and complete sweeps combined. Gaussian fits check the
working set at the regular interval, widening the check after local progress
reaches its target or stalls. A changed working set can trigger an earlier PG
transition. Set `.cluster_sweeps(...)`, `.check_every(...)`, and
`.max_iterations(...)` to change these policies.

The default convergence check uses the full original-loss PG mapping, including
the free-intercept derivative, with an absolute threshold of `1e-6`. Select
`.terminate_on(StoppingCriterion::duality_gap(1e-6))` to require a feasible gap
bounded by the tolerance times the averaged null-model loss. The null model has
zero coefficients and optimizes the intercept when enabled. For Gaussian fits
with gap stopping, the solver checks the mapping between certificates. It checks
the gap periodically, when the mapping suggests convergence, and at the
iteration limit. Only a certified gap can satisfy the gap criterion. Hybrid IRLS
checks the gap at accepted iterates using the logistic loss and complete
penalty. Backtracking is the default curvature policy. `HybridStep::FixedBound`
uses a conservative computed bound.

Logistic fitting has separate outer and inner budgets. The [logistic
controls](../../models/clustered-lasso.md#logistic-regression) explain their
meanings and the returned diagnostics. The [SLOPE](../../models/slope.md) and
[chain fused lasso](../../models/chain-fused-lasso.md) guides cover their block
semantics.

Typed Gaussian and binomial problems support single fits and paths. Supply
explicit penalty grids for graph fused lasso and hypergraph total variation
through the Rust API. Dense aggregates require $O(nK + p + n)$ storage for $K$
stored blocks. Clustered lasso, chain fused lasso, and SLOPE use
$O(nnz + p + n)$ aggregate storage for CSC input. Rebuilds stage a second
aggregate set. Graph fused lasso and hypergraph total variation also store edge
memberships.

Eligible tall, dense Gaussian designs use compact Gram updates for block sweeps
and proximal-gradient steps. For clustered lasso, the default allows up to 128
features for a single fit and 256 features for a regularization path. Other
hybrid penalties use Gram updates at any eligible width. The first sweep builds
the cache, which uses $O(p^2)$ storage and is reused across a path. Full
convergence and screening checks use the training rows. Sparse, logistic, and
poorly conditioned fits use row updates.

To bypass the feature limits, set `precompute_gram(true)` in Rust or
`precompute_gram=True` in Python. Use `false` or `False` to use row updates.

## Working sets

[Working sets](index.md#working-sets) are enabled independently of screening.
For single fits, the default adaptive policy starts with ten features and ranks
candidates by components of the full PG mapping. Current nonzeros remain
eligible. Restricted PG transitions can split clusters and reactivate selected
zero coefficients. If excluded coefficients must enter together, a stalled
restricted solve grows the minimum feature budget until progress resumes.

Paths use `EverActive` by default, retaining activation history across tuning
points. Eligible SLOPE paths check sequential strong candidates before a full
check. Screening restrictions and partition state refresh for each penalty.
Logistic fits select features on the original loss and solve their weighted
models on those features. See [regularization
paths](../../modeling.md#regularization-paths) for automatic sequences and
explicit independent strengths.

Exact restrictions retain interactions between free and fixed coefficients,
including graph edges and hyperedges that touch fixed zeros. Convergence checks
evaluate the full original problem, including features outside the working set.

## Dynamic zero screening

Gap Safe zero screening is enabled by default for Gaussian and binomial fits
with the supported hybrid penalties. Set `.screening(false)` to compare with an
unscreened solve. Screening fixes only certified zeros and preserves the
complete penalty, including fusion edges touching removed zeros. Returned
coefficients keep their original feature order and dimension.

`dual_certificate()`, `dual_objective()`, and `duality_gap()` return optional
original-problem diagnostics. `screening_diagnostics()` reports certificate
passes, zero tests, certified features, remaining dimensions, and rebuilds. At
zero sparsity strength, a feasible zero certificate can give a loose gap and
leave features eligible. Gap stopping computes certificates even with screening
disabled.

The interval between zero screening passes grows over the course of the fit.
Gaussian clustered lasso skips intermediate screening passes when the fusion
strength makes its zero test unable to certify any feature. The solver refreshes
the certificate at the returned coefficients.

API:
[`shrinkage::HybridCoordinateDescent`](https://shrinkage.cc/packages/rust/reference/6e142c2de8c70807e35ff7553fffda094241be993dc7a332ee193688dc1f04bf),
[`shrinkage::HybridStep`](https://shrinkage.cc/packages/rust/reference/8c2324572d804bcaf844c43f1cf5a8cfa03c0ef3439c88e54a8dcdd948cdc85e),
and
[`shrinkage::HybridFit`](https://shrinkage.cc/packages/rust/reference/4cfe41c15bbeb98348e19c60ae6240bfb650cf4d7fe4c2c32a660c298508b022).
