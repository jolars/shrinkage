use std::sync::Arc;
#[cfg(feature = "parallel")]
use std::sync::OnceLock;

use lazymatrix::{LazyMatrix, RawColumns};

use super::ColumnSummary;
use crate::solver::gram::{CrossProducts, GramKernel};

#[derive(Clone, Default)]
pub(super) struct PendingGram {
    // Forks can reach their first sweep at different path points. Share the
    // build result, including an ineligible design, across their workspaces.
    #[cfg(feature = "parallel")]
    products: Arc<OnceLock<Option<Arc<CrossProducts>>>>,
}

impl PendingGram {
    fn get_or_build(
        &self,
        build: impl FnOnce() -> Option<CrossProducts>,
    ) -> Option<Arc<CrossProducts>> {
        #[cfg(feature = "parallel")]
        {
            self.products.get_or_init(|| build().map(Arc::new)).clone()
        }
        #[cfg(not(feature = "parallel"))]
        {
            build().map(Arc::new)
        }
    }
}

pub(super) struct Gram {
    // The full symmetric matrix makes every coordinate update contiguous.
    // Parallel path workspaces share these design-only entries.
    products: Arc<CrossProducts>,
    pub(super) correlations: Vec<f64>,
}

impl Gram {
    pub(super) fn new<M: RawColumns<f64>>(
        pending: &PendingGram,
        matrix: &LazyMatrix<M>,
        summaries: &[ColumnSummary],
        fit_intercept: bool,
        kernel: Option<GramKernel<M>>,
    ) -> Option<Self> {
        let products = pending.get_or_build(|| {
            CrossProducts::new(matrix, fit_intercept, kernel, |j| {
                let summary = &summaries[j];
                (summary.sum, summary.norm_squared)
            })
        })?;
        let correlations = vec![0.0; products.size()];
        Some(Self {
            products,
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
