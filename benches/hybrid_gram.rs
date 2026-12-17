//! Paired end-to-end comparisons of Gaussian hybrid fits on tall designs.

use std::{hint::black_box, time::Instant};

use faer::{Col, Mat};
use shrinkage::{
    Gaussian, HybridCoordinateDescent, HybridFit, Normalization, PenalizedProblem, Penalty, Slope,
    Termination,
};

#[path = "common/slope.rs"]
mod fixture;

const TOLERANCE: f64 = 1e-8;

fn verify(x: &Mat<f64>, y: &[f64], penalty: &Slope, fit: &HybridFit) -> f64 {
    assert_eq!(fit.termination(), Termination::Converged);
    let beta = fit.coefficients();
    let mapping = fixture::mapping(x, y, beta, penalty);
    assert!(mapping <= 2.0 * TOLERANCE, "original-row mapping {mapping}");
    let objective = 0.5
        * y.iter()
            .enumerate()
            .map(|(i, y)| ((0..beta.len()).map(|j| x[(i, j)] * beta[j]).sum::<f64>() - y).powi(2))
            .sum::<f64>()
        / y.len() as f64
        + penalty.value(beta).unwrap();
    assert!((fit.objective() - objective).abs() <= 1e-9 * (1.0 + objective.abs()));
    objective
}

fn tall_slope(n: usize, p: usize, mixing: f64) {
    let (x, mut y, penalty) = fixture::dataset(n, p, 4, mixing);
    for (i, y) in y.iter_mut().enumerate() {
        *y += if i & (n / 2) == 0 { 0.125 } else { -0.125 };
    }
    let problem =
        PenalizedProblem::new(&x, Gaussian::new(&y).fit_intercept(false), penalty.clone())
            .normalize(Normalization::None);
    let native_problem = problem.clone().with_native_gram();
    let strengths: Vec<_> = [1.4, 1.2, 1.0, 0.9, 0.8, 0.7]
        .into_iter()
        .map(|strength| {
            Slope::new(
                penalty
                    .weights()
                    .iter()
                    .map(|weight| weight * strength)
                    .collect(),
            )
        })
        .collect();
    let residual = HybridCoordinateDescent::<Col<f64>>::new()
        .tolerance(TOLERANCE)
        .precompute_gram(false);
    let gram = residual.clone().precompute_gram(true);
    for path in [false, true] {
        let fit = |solver: &HybridCoordinateDescent<Col<f64>>, native, check| -> Vec<f64> {
            let problem = if native { &native_problem } else { &problem };
            if path {
                let result = black_box(problem)
                    .fit_path_with(black_box(solver), strengths.clone())
                    .unwrap();
                if check {
                    return result
                        .iter()
                        .map(|(p, fit)| verify(&x, &y, p, fit))
                        .collect();
                }
                let _ = black_box(result);
            } else {
                let result = black_box(problem).fit_with(black_box(solver)).unwrap();
                if check {
                    assert_eq!(result.cluster_values().len(), p / 4);
                    return vec![verify(&x, &y, &penalty, &result)];
                }
                let _ = black_box(result);
            }
            Vec::new()
        };
        let reference = fit(&residual, false, true);
        for native in [false, true] {
            for (&reference, compact) in reference.iter().zip(fit(&gram, native, true)) {
                assert!((reference - compact).abs() <= 1e-9 * (1.0 + reference.abs()));
            }
        }
        let case = if path { "path" } else { "fit" };
        for repeat in 0..9 {
            let mut solvers = [
                ("rows", &residual, false),
                ("gram", &gram, false),
                ("gram_native", &gram, true),
            ];
            solvers.rotate_left(repeat % 3);
            for (method, solver, native) in solvers {
                let start = Instant::now();
                fit(solver, native, false);
                let ms = start.elapsed().as_secs_f64() * 1e3;
                println!("{n},{p},{mixing},{case},{method},{repeat},{ms:.6}");
            }
        }
    }
}

fn main() {
    #[cfg(feature = "parallel")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(bench);

    #[cfg(not(feature = "parallel"))]
    bench();
}

fn bench() {
    println!("rows,features,mixing,case,method,repeat,ms");
    tall_slope(16_384, 64, 0.25);
    tall_slope(16_384, 64, 0.8);
    tall_slope(4_096, 256, 0.8);
}
