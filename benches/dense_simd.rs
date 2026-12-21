//! Complete dense fits with automatic and portable LazyMatrix kernels.
//! The policy applies to the input matrix, not raw slices of solver workspace.

use std::{hint::black_box, time::Instant};

use faer::Col;
use lazymatrix::{Execution, MatrixShape, Simd};
use shrinkage::{
    Gaussian, HybridCoordinateDescent, Lasso, Normalization, PenalizedProblem, Penalty, Termination,
};

#[path = "common/lasso.rs"]
mod accuracy;
#[path = "common/slope.rs"]
mod fixture;

fn compare<T>(name: &str, rows: usize, fit: impl Fn(Simd) -> T, verify: impl Fn(&T) -> f64) {
    let auto = verify(&fit(Simd::Auto));
    let portable = verify(&fit(Simd::Portable));
    assert!((auto - portable).abs() < 1e-9 * (1.0 + auto.abs()));
    eprintln!("{name} {rows} objective={auto:.12}");
    for repeat in 0..11 {
        let mut policies = [Simd::Auto, Simd::Portable];
        if repeat % 2 == 1 {
            policies.reverse();
        }
        for policy in policies {
            let start = Instant::now();
            for _ in 0..5 {
                black_box(fit(policy));
            }
            let us = start.elapsed().as_secs_f64() * 1e6 / 5.0;
            println!("{name},{rows},{policy:?},{repeat},{us:.3}");
        }
    }
}

fn main() {
    println!("solver,rows,simd,repeat,microseconds");
    for n in [512, 4096] {
        let (x, y, penalty) = fixture::dataset(n, 128, 4, 0.8);
        let design = |policy| (&x).with_execution(Execution::serial().with_simd(policy));
        let model = Lasso::new(0.03)
            .fit_intercept(false)
            .normalize(Normalization::None)
            .precompute_gram(false)
            .tolerance(accuracy::TOLERANCE);
        compare(
            "lasso",
            n,
            |policy| model.fit(&design(policy), &y).unwrap(),
            |fit| accuracy::verify(&x, &y, 0.03, fit),
        );
        let solver = HybridCoordinateDescent::<Col<f64>>::new()
            .tolerance(accuracy::TOLERANCE)
            .max_iterations(100_000);
        let designs = [Simd::Auto, Simd::Portable].map(design);
        let problems = designs.each_ref().map(|matrix| {
            PenalizedProblem::new(
                matrix,
                Gaussian::new(&y).fit_intercept(false),
                penalty.clone(),
            )
            .normalize(Normalization::None)
        });
        compare(
            "slope",
            n,
            |policy| {
                problems[usize::from(policy == Simd::Portable)]
                    .fit_with(&solver)
                    .unwrap()
            },
            |fit| {
                assert_eq!(fit.termination(), Termination::Converged);
                let beta = fit.coefficients();
                assert!(fixture::mapping(&x, &y, beta, &penalty) < 5e-8);
                let rss = (0..n)
                    .map(|i| {
                        let prediction = beta
                            .iter()
                            .enumerate()
                            .map(|(j, b)| x[(i, j)] * b)
                            .sum::<f64>();
                        (prediction - y[i]).powi(2)
                    })
                    .sum::<f64>();
                let objective = 0.5 * rss / n as f64 + penalty.value(beta).unwrap();
                assert!((objective - fit.objective()).abs() < 1e-9 * (1.0 + objective.abs()));
                objective
            },
        );
    }
}
