# Proximal gradient

`ProximalGradient` combines a smooth datafit with an exact proximal map for the
complete penalty. A step updates the coefficients by

$$
  \beta^+ = \operatorname{prox}_{sR}(\beta - s\nabla_\beta F(\beta_0,\beta)).
$$

The free intercept takes an ordinary gradient step. Backtracking halves the step
until the smooth loss satisfies its quadratic upper bound. This is the broadest
built-in solver: it supports Gaussian and binomial losses with all seven base
penalties, compatible wrappers, and explicit multivariate layouts.

## Fit Gaussian ridge

```rust
use faer::{Col, Mat};
use shrinkage::{Gaussian, Problem, ProximalGradient, Ridge, Termination};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Mat::from_fn(3, 1, |i, _| i as f64);
    let fit = Problem::new(&x, Gaussian::new(&[1.0, 3.0, 5.0]))
        .with_solver(&ProximalGradient::<Col<f64>>::new())
        .fit(&Ridge::new(0.1))?;
    assert_eq!(fit.termination(), Termination::Converged);
    println!("Coefficients: {:?}", fit.coefficients());
    Ok(())
}
```

## Controls and convergence

Defaults are 10,000 accepted updates, initial step one, at most 100 backtracking
halvings per iteration, and absolute full PG mapping tolerance `1e-6`. Use
`.max_iterations(...)`, `.initial_step(...)`, `.max_backtracks(...)`, and
`.tolerance(...)` to control them. The mapping includes the intercept derivative
when fitted. Single-response problems with certificate support can use
`.terminate_on(StoppingCriterion::duality_gap(1e-6))`. This sets the threshold
to the relative tolerance times the averaged loss at zero coefficients, with the
intercept optimized when enabled. Add an absolute tolerance with
`StoppingCriterion::DualityGap { absolute, relative }`. When the null loss is
zero, the threshold equals the absolute tolerance.

The vector type matches the matrix integration: `faer::Col<f64>`,
`nalgebra::DVector<f64>`, `ndarray::Array1<f64>`, or `Vec<f64>` for sprs.
Designs need forward and transposed products plus preprocessing capabilities.
The iteration reuses its product and proximal workspaces.

Typed and runtime problems share the solver. Explicit paths accept compatible
penalty sequences; automatic paths additionally need `PathPenalty`.
[Multivariate regression](../../models/multivariate.md) uses the same iteration
with `AxisPenalty` and response-major storage.

## Working sets

When the design supplies selected-column products and the penalty supports exact
fixed-zero updates, proximal gradient can work on a subset of features.
`.working_set_policy(...)` controls selection and `.working_sets(false)`
disables heuristic restrictions. The default uses adaptive sets for single fits
and ever-active sets for paths. Strong candidates from eligible decreasing paths
can enter before the full mapping check. Inspect `working_set_diagnostics()` to
see checks and features visited.

## Dynamic zero screening

Gap Safe zero screening is enabled by default for Gaussian and binomial fits
with L1, clustered lasso, chain fused lasso, and SLOPE. Set `.screening(false)`
to compare with an unscreened solve. Screening fixes only certified zeros and
preserves the complete penalty, including fusion edges touching removed zeros.
Returned coefficients keep their original feature order and dimension.

`dual_certificate()`, `dual_objective()`, and `duality_gap()` return optional
original-problem diagnostics. `screening_diagnostics()` reports certificate
passes, zero tests, certified features, remaining dimensions, and rebuilds. Gap
stopping evaluates the full objective and constructs certificates even with
screening disabled. At zero sparsity strength, a feasible zero certificate can
give a loose gap and leave features eligible.

Paths reset zero certificates at every penalty point so features can reactivate.
Boxed runtime components retain their screening capabilities.

API:
[`shrinkage::ProximalGradient`](https://shrinkage.cc/packages/rust/reference/dbf207e0ed64fdc5c0f5cc6c364e567527bca92737c69f45f608ed62e8d669d5).
