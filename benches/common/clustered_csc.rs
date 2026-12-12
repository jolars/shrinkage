use faer::sparse::{SparseColMat, Triplet};
use faer::{Col, Mat};
use shrinkage::lazymatrix::{ColumnStats, MatTransposeVecInto, MatVecInto, RawColumns};
use shrinkage::{
    ClusteredLasso, Gaussian, HybridCoordinateDescent, HybridFit, Normalization, Problem,
    ProximalPenalty, Termination,
};

pub const CASES: [(&str, usize, f64); 3] = [
    ("low_density_clustered", 128, 0.25),
    ("low_density_weak_fusion", 128, 1e-6),
    ("higher_density_clustered", 10, 0.25),
];

const TOLERANCE: f64 = 1e-8;

pub struct Case {
    pub dense: Mat<f64>,
    pub csc: SparseColMat<usize, f64>,
    y: Vec<f64>,
    l1: f64,
    fusion: f64,
}

impl Case {
    pub fn new(sparsity: usize, fusion: f64) -> Self {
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
        let levels = [-1.0, -0.5, 0.5, 1.0];
        let y = (0..n)
            .map(|i| {
                1.5 + (0..p)
                    .map(|j| dense[(i, j)] * levels[j % levels.len()] * (sparsity as f64).sqrt())
                    .sum::<f64>()
                    + 0.01 * ((i * 7 % 11) as f64 - 5.0)
            })
            .collect();
        Self {
            dense,
            csc,
            y,
            l1: 0.01,
            fusion: fusion / p as f64,
        }
    }

    fn penalty(&self) -> ClusteredLasso {
        ClusteredLasso::new(self.l1, self.fusion)
    }

    pub fn fit<M>(&self, x: &M) -> HybridFit
    where
        M: RawColumns<f64>
            + ColumnStats<f64>
            + MatVecInto<Col<f64>>
            + MatTransposeVecInto<Col<f64>>,
    {
        Problem::new(x, Gaussian::new(&self.y), self.penalty())
            .normalize(Normalization::Standardize)
            .fit_with(
                &HybridCoordinateDescent::<Col<f64>>::new()
                    .tolerance(TOLERANCE)
                    .screening(false)
                    .working_sets(false),
            )
            .unwrap()
    }

    pub fn check(&self, label: &str, fit: &HybridFit) {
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
        self.penalty().prox(&input, step, &mut prox).unwrap();
        let intercept_gradient = r.iter().sum::<f64>().abs() / n as f64;
        let mapping = beta
            .iter()
            .zip(prox)
            .map(|(b, z)| (b - z).abs() / step)
            .fold(intercept_gradient, f64::max);
        let fusion = beta
            .iter()
            .enumerate()
            .map(|(j, b)| beta[j + 1..].iter().map(|c| (b - c).abs()).sum::<f64>())
            .sum::<f64>();
        let loss = 0.5 * r.iter().map(|r| r * r).sum::<f64>() / n as f64;
        let objective =
            loss + self.l1 * beta.iter().map(|b| b.abs()).sum::<f64>() + self.fusion * fusion;
        assert_eq!(fit.termination(), Termination::Converged);
        assert!(mapping <= 2.0 * TOLERANCE, "{label}: mapping {mapping:e}");
        assert!((fit.objective() - objective).abs() <= 1e-10 * (1.0 + objective.abs()));
        eprintln!(
            "{label},nnz={},clusters={},pg_steps={},sweeps={},objective={objective:.12},mapping={mapping:.3e}",
            self.csc.val().len(),
            fit.cluster_values().len(),
            fit.pg_steps(),
            fit.coordinate_sweeps(),
        );
    }
}
