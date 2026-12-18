//! End-to-end fitting time, including validation and fitted preprocessing.

use std::hint::black_box;
use std::time::Duration;

use criterion::{Criterion, criterion_group, criterion_main};
use shrinkage::{Lasso, Normalization, Termination};

#[path = "common/fixture.rs"]
mod fixture;

#[cfg(feature = "parallel")]
#[path = "../src/solver/column_products.rs"]
mod column_products;

#[cfg(feature = "parallel")]
#[allow(dead_code)]
#[path = "../src/solver/dense.rs"]
mod dense;

#[cfg(feature = "parallel")]
fn benchmark_full_correlations(c: &mut Criterion) {
    use lazymatrix::LazyMatrix;
    use rayon::ThreadPoolBuilder;

    let mut group = c.benchmark_group("full_correlations_dense");
    for (n, p) in [(2048, 128), (8192, 256)] {
        let x = faer::Mat::from_fn(n, p, |i, j| ((i * (j + 1)) % 19) as f64);
        let matrix = LazyMatrix::from_column_parts(&x, Some(vec![2.0; p]), Some(vec![3.0; p]));
        let input: Vec<f64> = (0..n).map(|i| (i % 7) as f64 - 2.0).collect();
        let sum = input.iter().sum();
        let reference: Vec<_> = (0..p)
            .map(|j| matrix.column(j).dot_with_sum(&input, sum))
            .collect();
        for threads in [1, 4] {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut output = vec![0.0; p];
            pool.install(|| column_products::column_dots(&matrix, &input, sum, &mut output));
            assert_eq!(output, reference);
            group.bench_function(format!("{n}x{p}/{threads}"), |b| {
                b.iter_custom(|iterations| {
                    pool.install(|| {
                        let start = std::time::Instant::now();
                        for _ in 0..iterations {
                            column_products::column_dots(
                                &matrix,
                                black_box(&input),
                                sum,
                                black_box(&mut output),
                            );
                        }
                        start.elapsed()
                    })
                })
            });
        }
    }
    group.finish();
}

fn benchmark_lasso(c: &mut Criterion) {
    #[cfg(feature = "parallel")]
    benchmark_full_correlations(c);

    let (dense, sparse, y) = fixture::dataset(1_024, 64);
    for (name, model) in [
        ("lasso_1024x64", Lasso::new(0.03)),
        (
            "lasso_1024x64_no_intercept",
            Lasso::new(0.03)
                .fit_intercept(false)
                .normalize(Normalization::None),
        ),
    ] {
        for status in [
            model.fit(&dense, &y).unwrap().termination(),
            model.fit(&sparse, &y).unwrap().termination(),
        ] {
            assert_eq!(status, Termination::Converged);
        }
        let mut group = c.benchmark_group(name);
        group.sample_size(20);
        group.warm_up_time(Duration::from_secs(1));
        group.measurement_time(Duration::from_secs(2));
        group.bench_function("dense", |b| {
            b.iter(|| model.fit(black_box(&dense), black_box(&y)).unwrap())
        });
        group.bench_function("csc", |b| {
            b.iter(|| model.fit(black_box(&sparse), black_box(&y)).unwrap())
        });
        group.finish();
    }
}

criterion_group!(benches, benchmark_lasso);
criterion_main!(benches);
