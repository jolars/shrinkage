//! Weighted hyperedges with known stationarity for proximal and hybrid fits.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use faer::{Col, Mat};
use shrinkage::{
    Gaussian, HybridCoordinateDescent, HypergraphTotalVariation, Normalization, PenalizedProblem,
    ProximalGradient, ProximalPenalty, Termination,
};

fn overlapping_grid(c: &mut Criterion) {
    let width = 8;
    let p = width * width;
    let mut hyperedges = Vec::new();
    for row in 0..width - 1 {
        for col in 0..width - 1 {
            let j = row * width + col;
            hyperedges.push((
                vec![j, j + 1, j + width, j + width + 1],
                0.25 + (j % 7) as f64 / 8.0,
            ));
        }
    }
    let l1 = 0.02;
    let fusion = 0.03;
    let expected = Col::<f64>::from_fn(p, |j| if j / width < width / 2 { -1.0 } else { 1.0 });
    let mut subgradient = Col::<f64>::from_fn(p, |j| l1 * expected[j].signum());
    let mut regularization = l1 * p as f64;
    for (members, weight) in &hyperedges {
        let minimum = *members
            .iter()
            .min_by(|&&i, &&j| expected[i].total_cmp(&expected[j]))
            .unwrap();
        let maximum = *members
            .iter()
            .max_by(|&&i, &&j| expected[i].total_cmp(&expected[j]))
            .unwrap();
        if expected[minimum] < expected[maximum] {
            let mass = fusion * weight;
            subgradient[minimum] -= mass;
            subgradient[maximum] += mass;
            regularization += mass * (expected[maximum] - expected[minimum]);
        }
    }

    let x = Mat::from_fn(p, p, |i, j| {
        if i == j {
            1.0
        } else if i == j + 1 {
            0.4
        } else {
            0.0
        }
    });
    let mut residual = &subgradient * p as f64;
    for j in (0..p - 1).rev() {
        residual[j] -= 0.4 * residual[j + 1];
    }
    // Back substitution makes the design gradient cancel the chosen subgradient.
    let stationarity = (x.transpose() * &residual) / p as f64 - subgradient;
    assert!(stationarity.iter().all(|value| value.abs() < 1e-14));
    let optimum = residual.squared_norm_l2() / (2.0 * p as f64) + regularization;
    let y = (&x * &expected + residual)
        .try_as_col_major()
        .unwrap()
        .as_slice()
        .to_vec();

    let penalty = HypergraphTotalVariation::new(p, l1, fusion, hyperedges).unwrap();
    let mut output = vec![0.0; p];
    let mut group = c.benchmark_group("weighted_hypergraph_grid");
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
    for (termination, objective, mapping, coefficients) in [
        (
            pg_fit.termination(),
            pg_fit.objective(),
            pg_fit.stopping_value(),
            pg_fit.coefficients(),
        ),
        (
            hybrid_fit.termination(),
            hybrid_fit.objective(),
            hybrid_fit.stopping_value(),
            hybrid_fit.coefficients(),
        ),
    ] {
        assert_eq!(termination, Termination::Converged);
        assert!(mapping <= 1e-8);
        assert!((objective - optimum).abs() < 1e-8);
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

criterion_group!(benches, overlapping_grid);
criterion_main!(benches);
