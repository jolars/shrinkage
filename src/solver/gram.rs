use lazymatrix::{LazyMatrix, RawColumn, RawColumns};

/// Averaged cross-products of the normalized features and optional intercept.
pub(super) struct CrossProducts {
    size: usize,
    entries: Vec<f64>,
}

impl CrossProducts {
    pub(super) fn new<M: RawColumns<f64>>(
        matrix: &LazyMatrix<M>,
        fit_intercept: bool,
        summarize: impl Fn(usize) -> (f64, f64),
    ) -> Option<Self> {
        let p = matrix.ncols();
        if p == 0 || (0..p).any(|j| !matrix.column(j).raw().is_dense()) {
            return None;
        }
        let size = p.checked_add(usize::from(fit_intercept))?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(size.checked_mul(size)?).ok()?;
        entries.resize(size * size, 0.0);
        let n = matrix.nrows() as f64;
        let mut column = vec![0.0; matrix.nrows()];
        let mut nonzero = Vec::with_capacity(p);
        for j in 0..p {
            let (sum, norm_squared) = summarize(j);
            if !sum.is_finite() || !norm_squared.is_finite() {
                return None;
            }
            entries[j * size + j] = norm_squared / n;
            if fit_intercept {
                let mean = sum / n;
                entries[j * size + p] = mean;
                entries[p * size + j] = mean;
            }
            if norm_squared == 0.0 {
                continue;
            }
            if !nonzero.is_empty() {
                column.fill(0.0);
                // Apply normalization before multiplying to preserve variation
                // around large column centers.
                matrix.column(j).scaled_add_to(1.0 / n, &mut column);
                let sum = column.iter().sum();
                for &k in &nonzero {
                    let product = matrix.column(k).dot_with_sum(&column, sum);
                    if !product.is_finite() {
                        return None;
                    }
                    entries[j * size + k] = product;
                    entries[k * size + j] = product;
                }
            }
            nonzero.push(j);
        }
        if fit_intercept {
            entries[p * size + p] = 1.0;
        }
        Some(Self { size, entries })
    }

    pub(super) fn size(&self) -> usize {
        self.size
    }

    pub(super) fn row(&self, j: usize) -> &[f64] {
        &self.entries[j * self.size..][..self.size]
    }
}
