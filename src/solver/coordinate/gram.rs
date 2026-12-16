use std::sync::Arc;

use lazymatrix::{LazyMatrix, RawColumns};

use super::ColumnSummary;
use crate::solver::gram::CrossProducts;

pub(super) struct Gram {
    // The full symmetric matrix makes every coordinate update contiguous.
    // Parallel path workspaces share these design-only entries.
    products: Arc<CrossProducts>,
    pub(super) correlations: Vec<f64>,
}

impl Gram {
    pub(super) fn new<M: RawColumns<f64>>(
        matrix: &LazyMatrix<M>,
        summaries: &[ColumnSummary],
        fit_intercept: bool,
    ) -> Option<Self> {
        let products = CrossProducts::new(matrix, fit_intercept, |j| {
            let summary = &summaries[j];
            (summary.sum, summary.norm_squared)
        })?;
        let correlations = vec![0.0; products.size()];
        Some(Self {
            products: Arc::new(products),
            correlations,
        })
    }

    #[cfg(feature = "parallel")]
    pub(super) fn fork(&self) -> Self {
        Self {
            products: Arc::clone(&self.products),
            correlations: vec![0.0; self.correlations.len()],
        }
    }

    pub(super) fn subtract(&mut self, j: usize, delta: f64) {
        for (correlation, &product) in self.correlations.iter_mut().zip(self.products.row(j)) {
            *correlation -= delta * product;
        }
    }
}
