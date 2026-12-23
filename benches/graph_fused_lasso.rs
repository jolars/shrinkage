//! Weighted grid proximal operations and complete Gaussian solves.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use faer::{Col, Mat};
use shrinkage::{
    Gaussian, GraphFusedLasso, HybridCoordinateDescent, Normalization, PenalizedProblem,
    ProximalGradient, ProximalPenalty, Termination,
};

fn grid(c: &mut Criterion) {
    let width = 8;
    let p = width * width;
    let mut edges = Vec::new();
    for j in 0..p {
        if j % width + 1 < width {
            edges.push((j, j + 1, 0.5 + (j % 7) as f64 / 8.0));
        }
        if j + width < p {
            edges.push((j, j + width, 0.25 + (j % 5) as f64 / 8.0));
        }
    }
    let l1 = 0.02;
    let fusion = 0.03;
    let expected = Col::<f64>::from_fn(p, |j| if j / width < width / 2 { -1.0 } else { 1.0 });
    let mut subgradient = Col::<f64>::from_fn(p, |j| l1 * expected[j].signum());
    for &(i, j, weight) in &edges {
        let delta = expected[i] - expected[j];
        if delta != 0.0 {
            let flow = fusion * weight * delta.signum();
            subgradient[i] += flow;
            subgradient[j] -= flow;
        }
    }
    let penalty = GraphFusedLasso::new(p, l1, fusion, edges).unwrap();
    let x = Mat::from_fn(p, p, |i, j| {
        if i == j {
            1.0
        } else if i == j + 1 {
            0.4
        } else {
            0.0
        }
    });
    let mut residual = subgradient * p as f64;
    for j in (0..p - 1).rev() {
        residual[j] -= 0.4 * residual[j + 1];
    }
    // Back substitution gives X^T residual / p equal to the penalty subgradient.
    let y = (&x * &expected + residual)
        .try_as_col_major()
        .unwrap()
        .as_slice()
        .to_vec();
    let mut output = vec![0.0; p];
    let mut group = c.benchmark_group("weighted_graph_grid");
    group.bench_function("prox", |bench| {
        bench.iter(|| {
            penalty
                .prox(black_box(&y), 0.5, black_box(&mut output))
                .unwrap()
        });
    });

    let problem = PenalizedProblem::new(&x, Gaussian::new(&y).fit_intercept(false), penalty)
        .normalize(Normalization::None);
    let pg = ProximalGradient::<Col<f64>>::new().tolerance(1e-8);
    let hybrid = HybridCoordinateDescent::<Col<f64>>::new().tolerance(1e-8);
    let pg_fit = problem.fit_with(&pg).unwrap();
    let hybrid_fit = problem.fit_with(&hybrid).unwrap();
    assert_eq!(pg_fit.termination(), Termination::Converged);
    assert_eq!(hybrid_fit.termination(), Termination::Converged);
    assert!((pg_fit.objective() - hybrid_fit.objective()).abs() < 1e-8);
    for coefficients in [pg_fit.coefficients(), hybrid_fit.coefficients()] {
        for (&value, &reference) in coefficients.iter().zip(expected.iter()) {
            assert!((value - reference).abs() < 1e-5);
        }
    }
    group.bench_function("pg", |bench| {
        bench.iter(|| black_box(&problem).fit_with(black_box(&pg)).unwrap());
    });
    group.bench_function("hybrid", |bench| {
        bench.iter(|| black_box(&problem).fit_with(black_box(&hybrid)).unwrap());
    });
    group.finish();
}

criterion_group!(benches, grid);
criterion_main!(benches);
