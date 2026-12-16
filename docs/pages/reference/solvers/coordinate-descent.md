# Coordinate descent

`CoordinateDescent` fits Gaussian L1 problems by cyclic updates of individual
coefficients, maintaining reusable residuals. It is also the solver behind the
`Lasso` convenience API. Each coordinate solves its exact one-dimensional
quadratic-plus-L1 problem.

For a feasible observation-scale dual point $\theta$, Gaussian lasso uses

$$
  D(\theta) = y^\mathsf{T}\theta - \frac{n}{2}\|\theta\|_2^2,
  \qquad
  \|\widetilde X^\mathsf{T}\theta\|_\infty \leq \lambda.
$$

A free intercept also requires $\mathbf{1}^\mathsf{T}\theta = 0$. The gap is
$G(\beta_0,\beta,\theta) = P(\beta_0,\beta) - D(\theta)$, using the [shared
primal objective convention](../../modeling.md#objective-and-notation).

## Fit a Gaussian lasso

```rust
use faer::Mat;
use shrinkage::{CoordinateDescent, Gaussian, L1, Problem, Termination};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let x = Mat::from_fn(3, 1, |i, _| i as f64);
    let fit = Problem::new(&x, Gaussian::new(&[1.0, 3.0, 5.0]))
        .with_solver(&CoordinateDescent::new())
        .fit(&L1::new(0.1))?;
    assert_eq!(fit.termination(), Termination::Converged);
    println!("Coefficients: {:?}", fit.coefficients());
    Ok(())
}
```

## Controls and convergence

The default budget is 10,000 coordinate sweeps. For positive strength, the
default relative duality-gap tolerance is `1e-6`; zero-strength problems instead
use absolute KKT tolerance `1e-6`. `.tolerance(value)` selects absolute KKT
stopping. `.terminate_on(...)` selects a supported criterion explicitly. At zero
strength, the solver's dual construction can yield a loose gap, so absolute KKT
stopping is the default.

Explicit and automatic regularization paths reuse preprocessing and residual
storage. Gap Safe screening is enabled for positive penalties and controlled
with `.screening(...)`. A sweep visits the current [working
set](index.md#working-sets). Small sets use restricted KKT checks to decide when
to look for more features. Eligible decreasing paths check sequential strong
candidates before a full check. The solver refreshes residuals for full checks,
including at the iteration limit.

The default residual updates use column access and $O(n + p)$ solver storage.
Sparse coordinate updates operate on stored column entries. The solver requires
`RawColumns` and `ColumnStats`; it supports typed and runtime Gaussian L1
problems. Other datafits and penalties require a different solver.

For tall dense designs, enable `precompute_gram(true)` on `CoordinateDescent` or
`Lasso` to cache the cross-products of the normalized features. The first sweep
builds the cache, which uses $O(p^2)$ storage and is reused across a path. Full
convergence and screening checks still use the training rows. The precomputation
can cost more than it saves on a short fit with few active predictors. Sparse
designs use residual updates.

API:
[`shrinkage::CoordinateDescent`](https://shrinkage.cc/packages/rust/reference/a483abd31a32ac227c08ded97cd2308397e21a231635317d7b09559f288d410d).
