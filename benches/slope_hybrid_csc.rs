//! Complete Gaussian SLOPE fits of identical dense and CSC inputs.

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};

#[path = "common/slope_csc.rs"]
mod sparse;

fn benchmark_csc(c: &mut Criterion) {
    let mut group = c.benchmark_group("slope_hybrid_csc");
    group.sample_size(20);
    group.warm_up_time(Duration::from_millis(500));
    group.measurement_time(Duration::from_secs(2));
    for (name, sparsity, block_size, strength) in sparse::CASES {
        let case = sparse::Case::new(sparsity, block_size, strength);
        let dense = case.design.fit(&case.design.dense, case.penalty());
        let csc = case.design.fit(&case.design.csc, case.penalty());
        case.check(&format!("{name}/dense"), &dense);
        case.check(&format!("{name}/csc"), &csc);
        assert!((dense.objective() - csc.objective()).abs() < 1e-9);
        group.bench_function(BenchmarkId::new(name, "dense"), |b| {
            b.iter(|| black_box(&case.design).fit(black_box(&case.design.dense), case.penalty()))
        });
        group.bench_function(BenchmarkId::new(name, "csc"), |b| {
            b.iter(|| black_box(&case.design).fit(black_box(&case.design.csc), case.penalty()))
        });
    }
    group.finish();
}

criterion_group!(benches, benchmark_csc);
criterion_main!(benches);
