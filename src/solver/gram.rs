use lazymatrix::{
    LazyMatrix, MatrixShape, MatrixWrite, RawColumn, RawColumns, VectorView, WeightedGramInto,
    WeightedGramKernel,
};

type ComputeGram<M> = fn(&LazyMatrix<M>, &mut GramOutput<'_>, &lazymatrix::Execution) -> bool;

#[derive(Debug)]
pub(crate) struct GramKernel<M> {
    compute: ComputeGram<M>,
    serial: bool,
}

impl<M> Copy for GramKernel<M> {}

impl<M> Clone for GramKernel<M> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<M> GramKernel<M> {
    pub(crate) fn native() -> Self
    where
        M: WeightedGramKernel<f64>,
    {
        Self {
            compute: native_gram::<M>,
            serial: false,
        }
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn serial(self) -> Self {
        Self {
            serial: true,
            ..self
        }
    }

    fn compute(self, matrix: &LazyMatrix<M>, output: &mut GramOutput<'_>) -> bool {
        let execution = if self.serial {
            lazymatrix::Execution::serial()
        } else {
            lazymatrix::Execution::default()
        };
        (self.compute)(matrix, output, &execution)
    }
}

fn native_gram<M: WeightedGramKernel<f64>>(
    matrix: &LazyMatrix<M>,
    output: &mut GramOutput<'_>,
    execution: &lazymatrix::Execution,
) -> bool {
    let rows = matrix.nrows();
    let weights = AverageWeights {
        rows,
        weight: 1.0 / rows as f64,
    };
    matrix
        .weighted_gram_with_execution(&weights, output, execution)
        .is_ok()
}

struct AverageWeights {
    rows: usize,
    weight: f64,
}

impl VectorView<f64> for AverageWeights {
    fn len(&self) -> usize {
        self.rows
    }

    fn get(&self, _: usize) -> f64 {
        self.weight
    }
}

struct GramOutput<'a> {
    entries: &'a mut [f64],
    features: usize,
    stride: usize,
}

impl MatrixShape for GramOutput<'_> {
    fn nrows(&self) -> usize {
        self.features
    }

    fn ncols(&self) -> usize {
        self.features
    }
}

impl MatrixWrite<f64> for GramOutput<'_> {
    fn set(&mut self, i: usize, j: usize, value: f64) {
        self.entries[i * self.stride + j] = value;
    }
}

/// Averaged cross-products of the normalized features and optional intercept.
pub(super) struct CrossProducts {
    size: usize,
    entries: Vec<f64>,
}

impl CrossProducts {
    pub(super) fn new<M: RawColumns<f64>>(
        matrix: &LazyMatrix<M>,
        selected: Option<&[usize]>,
        fit_intercept: bool,
        kernel: Option<GramKernel<M>>,
        summarize: impl Fn(usize) -> (f64, f64),
    ) -> Option<Self> {
        let p = selected.map_or(matrix.ncols(), <[usize]>::len);
        let source = |j| selected.map_or(j, |selected| selected[j]);
        if p == 0 || (0..p).any(|j| !matrix.column(source(j)).raw().is_dense()) {
            return None;
        }
        let size = p.checked_add(usize::from(fit_intercept))?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(size.checked_mul(size)?).ok()?;
        entries.resize(size * size, 0.0);
        let rows = matrix.nrows();
        let n = rows as f64;
        let native = kernel
            .filter(|_| {
                selected.is_none()
                    && rows >= p
                    && rows.saturating_mul(p).saturating_mul(p) >= 1_500_000
            })
            .is_some_and(|kernel| {
                let ok = kernel.compute(
                    matrix,
                    &mut GramOutput {
                        entries: &mut entries,
                        features: p,
                        stride: size,
                    },
                ) && entries.iter().all(|value| value.is_finite());
                if !ok {
                    entries.fill(0.0);
                }
                ok
            });
        let mut column = if native { Vec::new() } else { vec![0.0; rows] };
        let mut nonzero = Vec::new();
        for j in 0..p {
            let (sum, norm_squared) = summarize(source(j));
            if !sum.is_finite() || !norm_squared.is_finite() {
                return None;
            }
            if fit_intercept {
                let mean = sum / n;
                entries[j * size + p] = mean;
                entries[p * size + j] = mean;
            }
            if native {
                continue;
            }
            entries[j * size + j] = norm_squared / n;
            if norm_squared == 0.0 {
                continue;
            }
            if !nonzero.is_empty() {
                column.fill(0.0);
                // Apply normalization before multiplying to preserve variation
                // around large column centers.
                matrix.column(source(j)).scaled_add_to(1.0 / n, &mut column);
                let sum = column.iter().sum();
                for &k in &nonzero {
                    let product = matrix.column(source(k)).dot_with_sum(&column, sum);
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

#[cfg(all(test, feature = "faer_v0_24"))]
mod tests {
    use super::*;

    #[test]
    fn native_gram_preserves_centered_cross_products_and_intercept() {
        let n = 2048;
        let p = 33;
        let x = faer::Mat::from_fn(n, p, |i, j| 1e12 + ((i * (j + 1)) % 17) as f64);
        let matrix = LazyMatrix::from_column_parts(&x, Some(vec![1e12; p]), Some(vec![4.0; p]));
        let summary = |j| {
            let column = matrix.column(j);
            (column.sum(), column.norm_squared())
        };
        let reference = CrossProducts::new(&matrix, None, true, None, summary).unwrap();
        let gram =
            CrossProducts::new(&matrix, None, true, Some(GramKernel::native()), summary).unwrap();
        assert_eq!(gram.size(), p + 1);
        for j in 0..=p {
            for (&actual, &expected) in gram.row(j).iter().zip(reference.row(j)) {
                assert!((actual - expected).abs() <= 1e-12);
            }
        }
    }

    #[test]
    fn rejected_native_gram_discards_partial_output() {
        let x = faer::Mat::from_fn(2048, 33, |i, j| if j == 0 { i as f64 } else { 0.0 });
        let matrix = LazyMatrix::from_column_parts(&x, None, None);
        let summary = |j| {
            let column = matrix.column(j);
            (column.sum(), column.norm_squared())
        };
        let bad_kernel = GramKernel {
            compute: |_, output, _| {
                output.set(0, 1, f64::NAN);
                true
            },
            serial: false,
        };
        let gram = CrossProducts::new(&matrix, None, false, Some(bad_kernel), summary).unwrap();
        assert_eq!(gram.row(0)[1], 0.0);
    }
}
