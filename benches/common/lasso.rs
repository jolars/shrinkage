use shrinkage::{LassoFit, Termination};

pub const TOLERANCE: f64 = 1e-8;

pub fn verify<X: std::ops::Index<(usize, usize), Output = f64>>(
    x: &X,
    y: &[f64],
    lambda: f64,
    fit: &LassoFit,
) -> f64 {
    assert_eq!(fit.termination(), Termination::Converged);
    let beta = fit.coefficients();
    let n = y.len() as f64;
    let mut residual = y.to_vec();
    for (j, &coefficient) in beta.iter().enumerate() {
        for (i, value) in residual.iter_mut().enumerate() {
            *value -= coefficient * x[(i, j)];
        }
    }
    let mut violation: f64 = 0.0;
    for (j, &coefficient) in beta.iter().enumerate() {
        let correlation = residual
            .iter()
            .enumerate()
            .map(|(i, r)| x[(i, j)] * r)
            .sum::<f64>()
            / n;
        let error = if coefficient == 0.0 {
            (correlation.abs() - lambda).max(0.0)
        } else {
            (correlation - lambda * coefficient.signum()).abs()
        };
        violation = violation.max(error);
    }
    let objective = 0.5 * residual.iter().map(|r| r * r).sum::<f64>() / n
        + lambda * beta.iter().map(|b| b.abs()).sum::<f64>();
    assert!((objective - fit.objective()).abs() < 1e-9 * (1.0 + objective.abs()));
    assert!(violation <= 1.01 * TOLERANCE, "KKT violation {violation}");
    objective
}
