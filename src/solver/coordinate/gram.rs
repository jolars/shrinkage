use std::sync::Arc;

use lazymatrix::{LazyMatrix, RawColumn, RawColumns};

use super::ColumnSummary;

pub(super) struct Gram {
    // The full symmetric matrix makes every coordinate update contiguous.
    // Parallel path workspaces share these design-only entries.
    products: Arc<Vec<f64>>,
    pub(super) correlations: Vec<f64>,
}

impl Gram {
    pub(super) fn new<M: RawColumns<f64>>(
        matrix: &LazyMatrix<M>,
        summaries: &[ColumnSummary],
        fit_intercept: bool,
    ) -> Option<Self> {
        let p = matrix.ncols();
        if p == 0 || (0..p).any(|j| !matrix.column(j).raw().is_dense()) {
            return None;
        }
        let size = p.checked_add(usize::from(fit_intercept))?;
        let entries = size.checked_mul(size)?;
        let mut products = Vec::new();
        products.try_reserve_exact(entries).ok()?;
        products.resize(entries, 0.0);
        let n = matrix.nrows();
        let inv_n = 1.0 / n as f64;
        let mut column = vec![0.0; n];
        for (j, summary) in summaries.iter().enumerate() {
            products[j * size + j] = summary.norm_squared / n as f64;
            if fit_intercept {
                let mean = summary.sum / n as f64;
                products[j * size + p] = mean;
                products[p * size + j] = mean;
            }
            if j == 0 || summary.norm_squared == 0.0 {
                continue;
            }
            column.fill(0.0);
            // Form the logical column before taking products. Subtracting
            // raw cross-products of the centers can lose small variation.
            matrix.column(j).scaled_add_to(inv_n, &mut column);
            let sum = column.iter().sum();
            for (k, other) in summaries[..j].iter().enumerate() {
                if other.norm_squared == 0.0 {
                    continue;
                }
                let product = matrix.column(k).dot_with_sum(&column, sum);
                if !product.is_finite() {
                    return None;
                }
                products[j * size + k] = product;
                products[k * size + j] = product;
            }
        }
        if fit_intercept {
            products[p * size + p] = 1.0;
        }
        Some(Self {
            products: Arc::new(products),
            correlations: vec![0.0; size],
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
        let size = self.correlations.len();
        let row = &self.products[j * size..][..size];
        for (correlation, &product) in self.correlations.iter_mut().zip(row) {
            *correlation -= delta * product;
        }
    }
}
