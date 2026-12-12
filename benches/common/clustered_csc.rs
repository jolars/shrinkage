use shrinkage::{ClusteredLasso, HybridFit};

#[path = "hybrid_csc.rs"]
mod hybrid_csc;

use hybrid_csc::Design;

pub const CASES: [(&str, usize, f64); 3] = [
    ("low_density_clustered", 128, 0.25),
    ("low_density_weak_fusion", 128, 1e-6),
    ("higher_density_clustered", 10, 0.25),
];

pub struct Case {
    pub design: Design,
    fusion: f64,
}

impl Case {
    pub fn new(sparsity: usize, fusion: f64) -> Self {
        let levels = [-1.0, -0.5, 0.5, 1.0];
        let design = Design::new(sparsity, |j| levels[j % levels.len()]);
        let fusion = fusion / design.dense.ncols() as f64;
        Self { design, fusion }
    }

    pub fn penalty(&self) -> ClusteredLasso {
        ClusteredLasso::new(0.01, self.fusion)
    }

    pub fn check(&self, label: &str, fit: &HybridFit) {
        let penalty = self.penalty();
        self.design.check(label, fit, &penalty, |beta| {
            let fusion = beta
                .iter()
                .enumerate()
                .map(|(j, b)| beta[j + 1..].iter().map(|c| (b - c).abs()).sum::<f64>())
                .sum::<f64>();
            penalty.l1() * beta.iter().map(|b| b.abs()).sum::<f64>() + penalty.fusion() * fusion
        });
    }
}
