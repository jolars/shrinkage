//! Paired end-to-end comparisons of Gaussian coordinate descent on tall designs.

use std::{hint::black_box, time::Instant};

use faer::Mat;
use shrinkage::{Lasso, LassoFit, Normalization, Termination};

#[allow(dead_code)]
#[path = "common/slope.rs"]
mod fixture;

const TOLERANCE: f64 = 1e-8;

fn verify(x: &Mat<f64>, y: &[f64], lambda: f64, fit: &LassoFit) -> f64 {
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

fn tall_lasso(n: usize, p: usize, mixing: f64) {
    let (x, mut y, _) = fixture::dataset(n, p, 4, mixing);
    for (i, y) in y.iter_mut().enumerate() {
        *y += if i & (n / 2) == 0 { 0.125 } else { -0.125 };
    }
    let lambda_max = (0..p)
        .map(|j| {
            y.iter()
                .enumerate()
                .map(|(i, &y)| x[(i, j)] * y)
                .sum::<f64>()
                .abs()
                / n as f64
        })
        .fold(0.0, f64::max);
    let path: Vec<_> = (0..20)
        .map(|i| lambda_max * 0.8 * 0.075_f64.powf(f64::from(i) / 19.0))
        .collect();
    for (case, strengths) in [
        ("single_sparse", &[0.999 * lambda_max][..]),
        ("single_dense", &[0.06 * lambda_max][..]),
        ("path", &path),
    ] {
        let baseline = Lasso::new(strengths[0])
            .fit_intercept(false)
            .normalize(Normalization::None)
            .tolerance(TOLERANCE)
            .precompute_gram(false);
        let cached = baseline.clone().precompute_gram(true);
        let fit = |model: &Lasso, check| {
            if strengths.len() == 1 {
                let fit = black_box(model).fit(black_box(&x), black_box(&y)).unwrap();
                if check {
                    return vec![verify(&x, &y, strengths[0], &fit)];
                }
                let _ = black_box(fit);
            } else {
                let path = black_box(model)
                    .fit_path(black_box(&x), black_box(&y), strengths)
                    .unwrap();
                if check {
                    return path
                        .fits()
                        .iter()
                        .zip(strengths)
                        .map(|(fit, &lambda)| verify(&x, &y, lambda, fit))
                        .collect();
                }
                let _ = black_box(path);
            }
            Vec::new()
        };
        let baseline_objectives = fit(&baseline, true);
        let cached_objectives = fit(&cached, true);
        for (baseline, cached) in baseline_objectives.into_iter().zip(cached_objectives) {
            assert!((baseline - cached).abs() < 1e-9 * (1.0 + baseline.abs()));
        }

        for repeat in 0..9 {
            let mut solvers = [("residual", &baseline), ("gram", &cached)];
            if repeat % 2 == 1 {
                solvers.reverse();
            }
            for (method, model) in solvers {
                let start = Instant::now();
                fit(model, false);
                let ms = start.elapsed().as_secs_f64() * 1e3;
                println!("{n},{p},{mixing},{case},{method},{repeat},{ms:.6}");
            }
        }
    }
}

fn main() {
    println!("rows,features,mixing,case,method,repeat,ms");
    tall_lasso(16_384, 64, 0.25);
    tall_lasso(16_384, 64, 0.8);
    tall_lasso(4_096, 256, 0.8);
}
