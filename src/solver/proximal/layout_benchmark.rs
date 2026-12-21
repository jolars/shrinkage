//! Run with cargo test --release --features faer_v0_24 --lib layout_benchmark -- --ignored --nocapture

use super::{NativeDesign, iterate};
use crate::{
    Gaussian, MatrixDesign, Normalization, ProximalFit, ProximalGradient, Ridge, RuntimeProblem,
    Termination,
};
use faer::{
    Col, Mat,
    sparse::{SparseColMat, Triplet},
};
use lazymatrix::{ColumnStats, MatTransposeVecInto, MatVecInto};
use std::{hint::black_box, time::Instant};

const LAMBDA: f64 = 0.25;
const TOL: f64 = 1e-8;

// CSR lacks RawColumns. Compare both sparse layouts with the same full
// products and no selected-column operations, using the production iteration.
fn products<M>(x: &M, y: &[f64]) -> ProximalFit
where
    M: ColumnStats<f64> + MatVecInto<Col<f64>> + MatTransposeVecInto<Col<f64>>,
    M::Error: std::fmt::Debug,
{
    let prepared =
        crate::problem::prepare_normalization(x, Normalization::None, None, None, false).unwrap();
    let mut design = NativeDesign::<_, Col<f64>>::new(prepared);
    let solver = ProximalGradient::<Col<f64>>::new().tolerance(TOL);
    let solution = iterate(
        &mut design,
        &Gaussian::new(y).fit_intercept(false),
        &Ridge::new(LAMBDA),
        &solver,
        TOL,
    )
    .unwrap();
    ProximalFit::from_solution::<M::Error>(solution, design.into_preprocessing()).unwrap()
}

fn verify(x: &Mat<f64>, y: &[f64], fit: &ProximalFit) {
    assert_eq!(fit.termination(), Termination::Converged);
    let beta = fit.coefficients();
    let n = y.len() as f64;
    let mut residual = y.to_vec();
    for (j, &b) in beta.iter().enumerate() {
        for (i, r) in residual.iter_mut().enumerate() {
            *r -= x[(i, j)] * b;
        }
    }
    let objective = 0.5
        * (residual.iter().map(|r| r * r).sum::<f64>() / n
            + LAMBDA * beta.iter().map(|b| b * b).sum::<f64>());
    assert!((objective - fit.objective()).abs() < 1e-9);
    for (j, &b) in beta.iter().enumerate() {
        let grad = residual
            .iter()
            .enumerate()
            .map(|(i, r)| x[(i, j)] * r)
            .sum::<f64>()
            / n;
        assert!((grad - LAMBDA * b).abs() < 3.0 * TOL);
    }
}

#[test]
#[ignore = "paired layout timings"]
fn proximal_layouts() {
    for (n, p) in [(1024, 64), (4096, 128), (512, 1024)] {
        let mut state = 42_u64;
        let dense = Mat::from_fn(n, p, |_, _| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            (state >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
        });
        let rows = dense.transpose().to_owned();
        let sparse = Mat::from_fn(n, p, |i, j| {
            if dense[(i, j)].abs() > 0.95 {
                dense[(i, j)]
            } else {
                0.0
            }
        });
        let mut entries = Vec::new();
        for j in 0..p {
            for i in 0..n {
                if sparse[(i, j)] != 0.0 {
                    entries.push(Triplet::new(i, j, sparse[(i, j)]));
                }
            }
        }
        let csc = SparseColMat::<usize, f64>::try_new_from_triplets(n, p, &entries).unwrap();
        let csr = csc.to_row_major().unwrap();
        for (x, mut layouts) in [(&dense, ["F", "C"]), (&sparse, ["CSC", "CSR"])] {
            let y: Vec<f64> = (0..n).map(|i| (0..8).map(|j| x[(i, j)]).sum()).collect();
            let fit = |layout| match layout {
                "CSR" => products(&csr, &y),
                "CSC" => products(&csc, &y),
                _ => {
                    let matrix = if layout == "C" {
                        rows.transpose()
                    } else {
                        dense.as_ref()
                    };
                    let problem = RuntimeProblem::new(
                        Box::new(MatrixDesign::<_, Col<f64>>::new(&matrix)),
                        Box::new(Gaussian::new(&y).fit_intercept(false)),
                        Box::new(Ridge::new(LAMBDA)),
                    )
                    .normalize(Normalization::None);
                    problem
                        .fit_with(&ProximalGradient::new().tolerance(TOL))
                        .unwrap()
                }
            };
            for layout in layouts {
                verify(x, &y, &fit(layout));
            }
            for repeat in 0..9 {
                layouts.reverse();
                for layout in layouts {
                    let start = Instant::now();
                    let result = black_box(fit(layout));
                    let ms = start.elapsed().as_secs_f64() * 1000.0;
                    println!("{n},{p},{layout},{repeat},{},{ms:.6}", result.iterations());
                }
            }
        }
    }
}
