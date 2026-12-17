//! Complete lasso paths and cross-validation at a common KKT tolerance.

use std::hint::black_box;

use criterion::{Criterion, criterion_group, criterion_main};
use faer::Mat;
use rayon::ThreadPoolBuilder;
use shrinkage::{
    CrossValidation, FoldAssignments, L1, Lasso, LassoFit, ParallelPathOptions, PathFit,
    PathOptions, Termination,
};

const TOLERANCE: f64 = 1e-8;

fn dataset(n: usize, p: usize) -> (Mat<f64>, Vec<f64>) {
    let mut state = 17_u64;
    let mut uniform = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (state >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
    };
    let mut x = Mat::zeros(n, p);
    for i in 0..n {
        let mut previous = 0.0;
        for j in 0..p {
            previous = 0.8 * previous + uniform();
            x[(i, j)] = previous;
        }
    }
    let y = (0..n)
        .map(|i| 1.0 + 2.0 * x[(i, 0)] - 3.0 * x[(i, 10)] + x[(i, 21)] + uniform())
        .collect();
    (x, y)
}

fn check_path(path: &PathFit<LassoFit, L1>, x: &Mat<f64>, y: &[f64]) {
    let n = y.len() as f64;
    for (penalty, fit) in path.iter() {
        let residual: Vec<_> = y
            .iter()
            .zip(fit.predict(x).unwrap())
            .map(|(&target, eta)| target - eta)
            .collect();
        let centers = fit.preprocessing().centers().unwrap();
        let scales = fit.preprocessing().scales().unwrap();
        let mut violation = (residual.iter().sum::<f64>() / n).abs();
        let mut l1 = 0.0;
        for j in 0..x.ncols() {
            let beta = fit.coefficients()[j] * scales[j];
            l1 += beta.abs();
            let gradient = residual
                .iter()
                .enumerate()
                .map(|(i, r)| r * (x[(i, j)] - centers[j]) / scales[j])
                .sum::<f64>()
                / n;
            let lambda = penalty.lambda();
            let coordinate = if beta == 0.0 {
                (gradient.abs() - lambda).max(0.0)
            } else {
                (gradient - lambda * beta.signum()).abs()
            };
            violation = violation.max(coordinate);
        }
        let objective =
            residual.iter().map(|r| r * r).sum::<f64>() / (2.0 * n) + penalty.lambda() * l1;
        assert_eq!(fit.termination(), Termination::Converged);
        assert!(violation <= TOLERANCE + 1e-12);
        assert!((fit.objective() - objective).abs() <= 1e-12 * (1.0 + objective));
    }
}

fn benchmark_paths(c: &mut Criterion) {
    benchmark_case(c, "gaussian_lasso_path", "gaussian_lasso_cv", 100);
    benchmark_case(c, "lasso_path_cutoff", "lasso_cv_cutoff", 64);
}

fn benchmark_case(c: &mut Criterion, path_group: &str, cv_group: &str, points: usize) {
    let (x, y) = dataset(512, 256);
    let model = Lasso::new(1.0).tolerance(TOLERANCE);
    let options = PathOptions::new()
        .nlambda(points)
        .early_stopping(false)
        .lambda_min_ratio(0.01);
    let parallel = ParallelPathOptions::new();
    let cv = CrossValidation::new(FoldAssignments::kfold(y.len(), 4, 17).unwrap());
    let pool = ThreadPoolBuilder::new().num_threads(8).build().unwrap();

    let serial_path = || {
        model
            .fit_regularization_path(black_box(&x), black_box(&y), &options)
            .unwrap()
    };
    let parallel_path = || {
        pool.install(|| {
            model
                .fit_regularization_path_parallel(black_box(&x), black_box(&y), &options, &parallel)
                .unwrap()
        })
    };
    let serial = serial_path();
    let interval = parallel_path();
    for path in [&serial, &interval] {
        assert_eq!(path.len(), points);
        check_path(path, &x, &y);
    }
    for (serial, interval) in serial.fits().iter().zip(interval.fits()) {
        assert!((serial.objective() - interval.objective()).abs() < 1e-8);
    }

    let mut group = c.benchmark_group(path_group);
    group.bench_function("serial", |b| b.iter(serial_path));
    group.bench_function("interval_pool", |b| b.iter(parallel_path));
    group.finish();

    let serial_cv = || {
        model
            .cross_validate_regularization_path(black_box(&x), black_box(&y), &options, &cv)
            .unwrap()
    };
    let fold_cv = || {
        pool.install(|| {
            model
                .cross_validate_regularization_path_parallel(
                    black_box(&x),
                    black_box(&y),
                    &options,
                    &cv,
                )
                .unwrap()
        })
    };
    let interval_cv = || {
        pool.install(|| {
            model
                .cross_validate_regularization_path_with_parallel_paths(
                    black_box(&x),
                    black_box(&y),
                    &options,
                    &cv,
                    &parallel,
                )
                .unwrap()
        })
    };
    let serial = serial_cv();
    for result in [fold_cv(), interval_cv()] {
        check_path(result.refit_path(), &x, &y);
        for (&actual, &expected) in result.mean_scores().iter().zip(serial.mean_scores()) {
            assert!((actual - expected).abs() < 1e-7);
        }
    }

    let mut group = c.benchmark_group(cv_group);
    group.bench_function("serial", |b| b.iter(serial_cv));
    group.bench_function("fold_parallel", |b| b.iter(fold_cv));
    group.bench_function("interval_pool", |b| b.iter(interval_cv));
    group.finish();
}

criterion_group!(benches, benchmark_paths);
criterion_main!(benches);
