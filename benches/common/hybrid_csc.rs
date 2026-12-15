use std::fmt::Debug;

use faer::sparse::{SparseColMat, Triplet};
use faer::{Col, Mat};
use shrinkage::lazymatrix::MatrixErrorType;
use shrinkage::{
    FitError, Gaussian, HybridCoordinateDescent, HybridFit, Normalization, PenalizedProblem,
    Problem, ProximalPenalty, Solver, Termination,
};

const TOLERANCE: f64 = 1e-8;

pub struct Design {
    pub dense: Mat<f64>,
    pub csc: SparseColMat<usize, f64>,
    y: Vec<f64>,
}

impl Design {
    pub fn new(sparsity: usize, coefficient: impl Fn(usize) -> f64) -> Self {
        let (n, p) = (4_096, 128);
        let mut seed = 20261212_u64;
        let dense = Mat::from_fn(n, p, |_, _| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            if (seed >> 32) % sparsity as u64 == 0 {
                0.5 + (seed >> 11) as f64 / (1_u64 << 53) as f64
            } else {
                0.0
            }
        });
        let triplets: Vec<_> = (0..p)
            .flat_map(|j| {
                let dense = &dense;
                (0..n).filter_map(move |i| {
                    let value = dense[(i, j)];
                    (value != 0.0).then_some(Triplet::new(i, j, value))
                })
            })
            .collect();
        let csc = SparseColMat::try_new_from_triplets(n, p, &triplets).unwrap();
        let y = (0..n)
            .map(|i| {
                1.5 + (0..p)
                    .map(|j| dense[(i, j)] * coefficient(j) * (sparsity as f64).sqrt())
                    .sum::<f64>()
                    + 0.01 * ((i * 7 % 11) as f64 - 5.0)
            })
            .collect();
        Self { dense, csc, y }
    }

    pub fn fit<'a, M, P>(&'a self, x: &'a M, penalty: P) -> HybridFit
    where
        M: MatrixErrorType,
        M::Error: Debug,
        HybridCoordinateDescent<Col<f64>>:
            Solver<Problem<&'a M, Gaussian<'a>>, P, Fit = HybridFit, Error = FitError<M::Error>>,
    {
        PenalizedProblem::new(x, Gaussian::new(&self.y), penalty)
            .normalize(Normalization::Standardize)
            .fit_with(
                &HybridCoordinateDescent::<Col<f64>>::new()
                    .tolerance(TOLERANCE)
                    .screening(false)
                    .working_sets(false),
            )
            .unwrap()
    }

    pub fn check<P: ProximalPenalty>(
        &self,
        label: &str,
        fit: &HybridFit,
        penalty: &P,
        penalty_value: impl FnOnce(&[f64]) -> f64,
    ) where
        P::Error: Debug,
    {
        let n = self.dense.nrows();
        let p = self.dense.ncols();
        let means: Vec<f64> = (0..p)
            .map(|j| self.dense.col(j).iter().sum::<f64>() / n as f64)
            .collect();
        let scales: Vec<f64> = (0..p)
            .map(|j| {
                (self
                    .dense
                    .col(j)
                    .iter()
                    .map(|x| (x - means[j]).powi(2))
                    .sum::<f64>()
                    / n as f64)
                    .sqrt()
            })
            .collect();
        let beta_original = fit.coefficients();
        let beta: Vec<f64> = beta_original
            .iter()
            .zip(&scales)
            .map(|(b, s)| b * s)
            .collect();
        let r: Vec<_> = (0..n)
            .map(|i| {
                fit.intercept() - self.y[i]
                    + (0..p)
                        .map(|j| self.dense[(i, j)] * beta_original[j])
                        .sum::<f64>()
            })
            .collect();
        let step = 1.0 / (p + 1) as f64;
        let input: Vec<_> = (0..p)
            .map(|j| {
                let gradient = (0..n)
                    .map(|i| (self.dense[(i, j)] - means[j]) / scales[j] * r[i])
                    .sum::<f64>()
                    / n as f64;
                beta[j] - step * gradient
            })
            .collect();
        let mut prox = vec![0.0; p];
        penalty.prox(&input, step, &mut prox).unwrap();
        let intercept_gradient = r.iter().sum::<f64>().abs() / n as f64;
        let mapping = beta
            .iter()
            .zip(prox)
            .map(|(b, z)| (b - z).abs() / step)
            .fold(intercept_gradient, f64::max);
        let loss = 0.5 * r.iter().map(|r| r * r).sum::<f64>() / n as f64;
        let objective = loss + penalty_value(&beta);
        assert_eq!(fit.termination(), Termination::Converged);
        assert!(mapping <= 2.0 * TOLERANCE, "{label}: mapping {mapping:e}");
        assert!((fit.objective() - objective).abs() <= 1e-10 * (1.0 + objective.abs()));
        eprintln!(
            "{label},nnz={},blocks={},pg_steps={},sweeps={},objective={objective:.12},mapping={mapping:.3e}",
            self.csc.val().len(),
            fit.cluster_values().len(),
            fit.pg_steps(),
            fit.coordinate_sweeps(),
        );
    }
}
