use shrinkage::{HybridFit, Slope};

#[path = "hybrid_csc.rs"]
mod hybrid_csc;

use hybrid_csc::Design;

pub const CASES: [(&str, usize, usize, f64); 3] = [
    ("low_density_tied", 128, 16, 0.3),
    ("low_density_distinct", 128, 1, 1e-6),
    ("higher_density_tied", 10, 16, 0.3),
];

pub struct Case {
    pub design: Design,
    penalty: Slope,
}

impl Case {
    pub fn new(sparsity: usize, block_size: usize, strength: f64) -> Self {
        let design = Design::new(sparsity, |j| {
            let magnitude = 0.75 + (j / block_size * block_size) as f64 / 128.0;
            if j % 2 == 0 { magnitude } else { -magnitude }
        });
        let p = design.dense.ncols();
        let weights = (0..p)
            .map(|j| strength * (1.0 - 2.0 * j as f64 / (3.0 * (p - 1) as f64)))
            .collect();
        Self {
            design,
            penalty: Slope::new(weights),
        }
    }

    pub fn penalty(&self) -> Slope {
        self.penalty.clone()
    }

    pub fn check(&self, label: &str, fit: &HybridFit) {
        let penalty = self.penalty();
        self.design.check(label, fit, &penalty, |beta| {
            let mut magnitudes: Vec<_> = beta.iter().map(|b| b.abs()).collect();
            magnitudes.sort_unstable_by(|a, b| b.total_cmp(a));
            magnitudes
                .iter()
                .zip(penalty.weights())
                .map(|(b, w)| b * w)
                .sum()
        });
    }
}
