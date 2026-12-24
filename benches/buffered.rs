//! Warm-cache, single-threaded Gaussian ridge fits over filesystem readers.

use std::{io::Write, sync::Arc, time::Instant};

use shrinkage::experimental::{buffered_block_shape, fit_buffered};
use shrinkage::lazymatrix::{BinaryLayout, BinaryMatrix, ReadBlock, ZarrMatrix};
use shrinkage::{
    Gaussian, Normalization, PenalizedProblem, ProximalFit, ProximalGradient, Ridge, Termination,
};
use zarrs::array::ArrayBuilder;
use zarrs::filesystem::FilesystemStore;
use zarrs_backend::{float64, store_chunk, zarrs};

#[path = "../tests/common/zarrs.rs"]
mod zarrs_backend;

const LAMBDA: f64 = 0.1;
const SAMPLES: usize = 9;
const ELEMENTS: usize = 32768;

fn fit<M: ReadBlock<f64>>(
    reader: &M,
    y: &[f64],
    shape: [usize; 2],
    buffer: &mut [f64],
) -> ProximalFit {
    let problem = PenalizedProblem::new(reader, Gaussian::new(y), Ridge::new(LAMBDA))
        .normalize(Normalization::Standardize);
    fit_buffered(
        &problem,
        &ProximalGradient::new().tolerance(1e-6),
        shape,
        buffer,
    )
    .unwrap()
}

// Recompute the primal objective and stationarity on the standardized design
// independently of the reader, preprocessing metadata, and solver diagnostics.
fn verify(x: &[f64], y: &[f64], fit: &ProximalFit) -> f64 {
    assert_eq!(fit.termination(), Termination::Converged);
    let p = fit.coefficients().len();
    let n = y.len() as f64;
    let residual: Vec<_> = x
        .chunks_exact(p)
        .zip(y)
        .map(|(row, target)| {
            fit.intercept() - target
                + row
                    .iter()
                    .zip(fit.coefficients())
                    .map(|(a, b)| a * b)
                    .sum::<f64>()
        })
        .collect();
    let mut objective = residual.iter().map(|r| r * r).sum::<f64>() / (2. * n);
    let mut kkt = (residual.iter().sum::<f64>() / n).abs();
    for (j, b) in fit.coefficients().iter().enumerate() {
        let col = || x[j..].iter().step_by(p);
        let mean = col().sum::<f64>() / n;
        let sd = (col().map(|a| (a - mean).powi(2)).sum::<f64>() / n).sqrt();
        let beta = b * sd;
        objective += 0.5 * LAMBDA * beta * beta;
        let grad = col()
            .zip(&residual)
            .map(|(a, r)| (a - mean) * r)
            .sum::<f64>()
            / (sd * n);
        kkt = kkt.max((grad + LAMBDA * beta).abs());
    }
    assert!((objective - fit.objective()).abs() < 1e-9);
    assert!(kkt < 2e-6, "KKT residual {kkt}");
    kkt
}

fn compare(n: usize, p: usize) -> Result<(), Box<dyn std::error::Error>> {
    let dir = tempfile::tempdir()?;
    // Deterministic full-density design, independent of the storage order.
    let mut state = 42u64;
    let x: Vec<_> = (0..n * p)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1u64 << 52) as f64 - 1.
        })
        .collect();
    let y: Vec<_> = x
        .chunks_exact(p)
        .map(|r| 1. + 2. * r[0] - 1.5 * r[2] + 0.75 * r[7] + 0.01 * r[9])
        .collect();
    let binary = |layout| -> std::io::Result<_> {
        let path = dir.path().join(format!("{layout:?}.bin"));
        let mut file = std::io::BufWriter::new(std::fs::File::create(&path)?);
        for k in 0..x.len() {
            let i = match layout {
                BinaryLayout::RowMajor => k,
                BinaryLayout::ColumnMajor => (k % n) * p + k / n,
            };
            file.write_all(&x[i].to_le_bytes())?;
        }
        file.flush()?;
        BinaryMatrix::<f64>::open(path, [n, p], layout)
    };
    let row = binary(BinaryLayout::RowMajor)?;
    let col = binary(BinaryLayout::ColumnMajor)?;
    let mut buffer = vec![0.; ELEMENTS];
    let rows = buffered_block_shape(&row, ELEMENTS);
    let columns = buffered_block_shape(&col, ELEMENTS);
    let tile = [512, 64];
    // The sweep uses identical logical blocks for all three readers. By
    // default each binary file gets contiguous reads at the same buffer size.
    let sweep = std::env::args().any(|arg| arg == "--sweep");
    let cases = if sweep {
        vec![[rows; 3], [tile; 3], [columns; 3]]
    } else {
        vec![[rows, columns, tile]]
    };
    for shapes in cases {
        let [h, w] = shapes[2];
        let store = Arc::new(FilesystemStore::new(
            dir.path().join(format!("zarr-{h}-{w}")),
        )?);
        let array = ArrayBuilder::new(
            vec![n as u64, p as u64],
            vec![h as u64, w as u64],
            float64(),
            0f64,
        )
        .build(store, "/design")?;
        array.store_metadata()?;
        for i in (0..n).step_by(h) {
            for j in (0..p).step_by(w) {
                let values: Vec<_> = (i..i + h)
                    .flat_map(|r| x[r * p + j..r * p + j + w].iter().copied())
                    .collect();
                store_chunk(&array, &[(i / h) as u64, (j / w) as u64], &values)?;
            }
        }
        let zarr = ZarrMatrix::<_, f64>::try_new(array)?;
        let mut run = |id| match id {
            0 => fit(&row, &y, shapes[0], &mut buffer),
            1 => fit(&col, &y, shapes[1], &mut buffer),
            _ => fit(&zarr, &y, [h, w], &mut buffer),
        };
        let mut samples = [const { Vec::new() }; 3];
        let names = ["row", "column", "zarr"];
        let reference = run(0);
        for (id, name) in names.iter().enumerate() {
            let [h, w] = shapes[id];
            let result = run(id);
            let kkt = verify(&x, &y, &result);
            assert_eq!(result.iterations(), reference.iterations());
            assert!((result.objective() - reference.objective()).abs() < 1e-10);
            eprintln!(
                "{n}x{p} {h}x{w} {name} iterations={} objective={:.12} kkt={kkt:.3e}",
                result.iterations(),
                result.objective()
            );
        }
        for round in 0..SAMPLES {
            for k in 0..3 {
                let id = (round + k) % 3;
                let start = Instant::now();
                let result = run(id);
                samples[id].push(start.elapsed().as_secs_f64() * 1000.);
                assert_eq!(result.termination(), Termination::Converged);
                assert_eq!(result.iterations(), reference.iterations());
                assert!((result.objective() - reference.objective()).abs() < 1e-10);
            }
        }
        for ((name, [h, w]), times) in names.into_iter().zip(shapes).zip(&mut samples) {
            times.sort_by(f64::total_cmp);
            println!(
                "{n}x{p} {h}x{w} {name} {:.2} [{:.2}, {:.2}] ms",
                times[SAMPLES / 2],
                times[SAMPLES / 4],
                times[3 * SAMPLES / 4]
            );
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut designs = [(8192, 128), (2048, 512)];
    if std::env::args().any(|arg| arg == "--reverse") {
        designs.reverse();
    }
    for (n, p) in designs {
        compare(n, p)?;
    }
    Ok(())
}
