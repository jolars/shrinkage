use shrinkage::{ChainFusedLasso, HybridFit};

#[path = "hybrid_csc.rs"]
mod hybrid_csc;

use hybrid_csc::Design;

pub const CASES: [(&str, usize, f64); 3] = [
    ("low_density_segmented", 128, 0.25),
    ("low_density_weak_fusion", 128, 1e-6),
    ("higher_density_segmented", 10, 0.25),
];

pub struct Case {
    pub design: Design,
    penalty: ChainFusedLasso,
}

impl Case {
    pub fn new(sparsity: usize, fusion: f64) -> Self {
        let levels = [-1.0, -0.5, 0.5, 1.0];
        let design = Design::new(sparsity, |j| levels[(j / 16) % levels.len()]);
        let weights = (0..design.dense.ncols() - 1)
            .map(|j| {
                if j == 63 {
                    0.0
                } else {
                    0.5 + (j % 7) as f64 / 6.0
                }
            })
            .collect();
        let penalty = ChainFusedLasso::new(0.01, fusion).with_weights(weights);
        Self { design, penalty }
    }

    pub fn penalty(&self) -> ChainFusedLasso {
        self.penalty.clone()
    }

    pub fn check(&self, label: &str, fit: &HybridFit) {
        let penalty = self.penalty();
        self.design.check(label, fit, &penalty, |beta| {
            let fusion = beta
                .windows(2)
                .zip(penalty.weights().unwrap())
                .map(|(pair, weight)| weight * (pair[1] - pair[0]).abs())
                .sum::<f64>();
            penalty.l1() * beta.iter().map(|b| b.abs()).sum::<f64>() + penalty.fusion() * fusion
        });
    }
}
