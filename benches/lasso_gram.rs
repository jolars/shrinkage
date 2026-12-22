//! Paired end-to-end comparisons of Gaussian coordinate descent on tall designs.

use std::{hint::black_box, time::Instant};

use shrinkage::{Lasso, Normalization};

#[allow(dead_code)]
#[path = "common/slope.rs"]
mod fixture;

#[path = "common/lasso.rs"]
mod accuracy;
use accuracy::{TOLERANCE, verify};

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
        let automatic = Lasso::new(strengths[0])
            .fit_intercept(false)
            .normalize(Normalization::None)
            .tolerance(TOLERANCE);
        let baseline = automatic.clone().precompute_gram(false);
        let cached = automatic.clone().precompute_gram(true);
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
        let mut solvers = vec![("residual", &baseline), ("gram", &cached)];
        if strengths.len() > 1 {
            solvers.push(("auto", &automatic));
        }
        for (_, model) in &solvers[1..] {
            for (&reference, objective) in baseline_objectives.iter().zip(fit(model, true)) {
                assert!((reference - objective).abs() < 1e-9 * (1.0 + reference.abs()));
            }
        }

        for repeat in 0..9 {
            solvers.rotate_left(1);
            for &(method, model) in &solvers {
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
