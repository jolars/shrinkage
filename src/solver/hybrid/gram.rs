//! A square root of the Gaussian Gram matrix for the existing block sweeps.

use std::convert::Infallible;

use lazymatrix::{LazyMatrix, MatrixErrorType, MatrixShape, RawColumn, RawColumns};

use crate::solver::gram::{CrossProducts, GramKernel};

/// Compact rows have the same averaged cross-products as the original design.
/// The block solver can sum their columns as membership and signs change.
pub(super) struct CompactGaussian {
    columns: Vec<f64>,
    features: Vec<usize>,
    positions: Vec<usize>,
    lower: Vec<f64>,
    anchor: Vec<f64>,
    anchor_intercept: f64,
    anchor_residual: Vec<f64>,
    product: Vec<f64>,
    magnitude: Vec<f64>,
    fit_intercept: bool,
    norm_error_scale: f64,
}

impl CompactGaussian {
    pub(super) fn new<M: RawColumns<f64>>(
        matrix: &LazyMatrix<M>,
        selected: Option<&[usize]>,
        fit_intercept: bool,
        kernel: Option<GramKernel<M>>,
    ) -> Option<Self> {
        let p = selected.map_or(matrix.ncols(), <[usize]>::len);
        let size = p.checked_add(usize::from(fit_intercept))?;
        if size >= matrix.nrows() {
            return None;
        }
        let gram = CrossProducts::new(matrix, selected, fit_intercept, kernel, |j| {
            let column = matrix.column(j);
            (column.sum(), column.norm_squared())
        })?;
        let roundoff = 64.0 * f64::EPSILON * (matrix.nrows() as f64 + size as f64 + 1.0);
        let lower = square_root(&gram, fit_intercept, roundoff)?;
        let trace: f64 = (0..size).map(|i| gram.row(i)[i]).sum();
        if !trace.is_finite() {
            return None;
        }
        let norm_error_scale = roundoff * trace.sqrt();
        let mut columns = Vec::new();
        columns
            .try_reserve_exact(p.checked_add(1)?.checked_mul(size)?)
            .ok()?;
        let scale = (size as f64).sqrt();
        for j in usize::from(fit_intercept)..size {
            let start = columns.len();
            columns.extend(lower[j * size..][..size].iter().map(|&entry| scale * entry));
            if fit_intercept {
                rotate_intercept(&mut columns[start..], scale);
            }
        }
        // The partitions retain original feature indices and penalty masses.
        // Excluded features borrow the same zero column in compact space.
        columns.resize(columns.len() + size, 0.0);
        let features = selected.map_or_else(|| (0..p).collect(), <[usize]>::to_vec);
        let mut positions = vec![p; matrix.ncols()];
        for (index, &feature) in features.iter().enumerate() {
            positions[feature] = index;
        }
        columns.iter().all(|x| x.is_finite()).then(|| Self {
            columns,
            features,
            positions,
            lower,
            anchor: vec![0.0; p],
            anchor_intercept: 0.0,
            anchor_residual: vec![0.0; size],
            product: vec![0.0; size],
            magnitude: vec![0.0; size],
            fit_intercept,
            norm_error_scale,
        })
    }

    pub(super) fn nrows(&self) -> usize {
        self.product.len()
    }

    pub(super) fn covers(&self, selected: &[usize]) -> bool {
        self.features.len() == self.positions.len()
            || selected
                .iter()
                .all(|&j| self.positions[j] < self.features.len())
    }

    pub(super) fn matrix(&self) -> LazyMatrix<Columns<'_>> {
        LazyMatrix::from_column_parts(
            Columns {
                values: &self.columns,
                nrows: self.nrows(),
                positions: &self.positions,
            },
            None,
            None,
        )
    }

    /// Project the refreshed row residual via its exact feature correlations.
    /// Relative to this anchor, updates avoid subtracting two large fitted
    /// gradients near the solution.
    pub(super) fn reanchor(
        &mut self,
        coefficients: &[f64],
        intercept: f64,
        gradient: &[f64],
        intercept_gradient: f64,
    ) -> Option<&[f64]> {
        let size = self.nrows();
        let scale = (size as f64).sqrt();
        let rhs = self
            .fit_intercept
            .then_some(intercept_gradient)
            .into_iter()
            .chain(self.features.iter().map(|&j| gradient[j]));
        // Solve L u = -gradient. The residual in compact rows is sqrt(size) Q u.
        for (i, g) in rhs.enumerate() {
            let row = &self.lower[i * size..][..=i];
            let previous: f64 = row[..i]
                .iter()
                .zip(&self.anchor_residual)
                .map(|(a, b)| a * b)
                .sum();
            self.anchor_residual[i] = (-g - previous) / row[i];
        }
        for value in &mut self.anchor_residual {
            *value *= scale;
        }
        if self.fit_intercept {
            rotate_intercept(&mut self.anchor_residual, scale);
        }
        if self.anchor_residual.iter().any(|r| !r.is_finite()) {
            return None;
        }
        for (value, &j) in self.anchor.iter_mut().zip(&self.features) {
            *value = coefficients[j];
        }
        self.anchor_intercept = intercept;
        self.product.copy_from_slice(&self.anchor_residual);
        Some(&self.product)
    }

    /// Form the residual relative to the anchor. When checking cancellation,
    /// compare each result with the sum of magnitudes of its contributions.
    pub(super) fn refresh_residual<const CHECK: bool>(
        &mut self,
        coefficients: &[f64],
        intercept: f64,
    ) -> bool {
        let size = self.nrows();
        let delta_intercept = intercept - self.anchor_intercept;
        for (r, &base) in self.product.iter_mut().zip(&self.anchor_residual) {
            *r = base - delta_intercept;
        }
        if CHECK {
            for (magnitude, &base) in self.magnitude.iter_mut().zip(&self.anchor_residual) {
                *magnitude = base.abs() + delta_intercept.abs();
            }
        }
        for ((&j, &anchor), column) in self
            .features
            .iter()
            .zip(&self.anchor)
            .zip(self.columns.chunks_exact(size))
        {
            let change = anchor - coefficients[j];
            if CHECK {
                if change != 0.0 {
                    for ((r, magnitude), &entry) in
                        self.product.iter_mut().zip(&mut self.magnitude).zip(column)
                    {
                        let update = change * entry;
                        *r += update;
                        *magnitude += update.abs();
                    }
                }
            } else {
                add_scaled(&mut self.product, column, change);
            }
        }
        let guard = 64.0 * f64::EPSILON.sqrt() * size as f64;
        !CHECK
            || self
                .product
                .iter()
                .zip(&self.magnitude)
                .all(|(&r, &m)| r.is_finite() && m.is_finite() && r.abs() >= guard * m)
    }

    pub(super) fn residual(&self) -> &[f64] {
        &self.product
    }

    pub(super) fn gradient(&self, selected: &[usize], gradient: &mut [f64]) -> f64 {
        debug_assert!(self.covers(selected));
        let matrix = self.matrix();
        let n = self.nrows() as f64;
        gradient.fill(0.0);
        for &j in selected {
            gradient[j] = -matrix.column(j).dot_with_sum(&self.product, 0.0) / n;
        }
        if self.fit_intercept {
            -self.product.iter().map(|r| r / n).sum::<f64>()
        } else {
            0.0
        }
    }

    pub(super) fn accepts(
        &mut self,
        direction: &[f64],
        intercept: f64,
        norm: f64,
        limit: f64,
    ) -> Option<bool> {
        let size = self.nrows();
        self.product.fill(intercept);
        for (&j, column) in self.features.iter().zip(self.columns.chunks_exact(size)) {
            add_scaled(&mut self.product, column, direction[j]);
        }
        let image = self
            .product
            .iter()
            .fold(0.0_f64, |norm, &value| norm.hypot(value))
            / (size as f64).sqrt();
        // Use the original rows for borderline backtracking comparisons.
        let margin = self.norm_error_scale * norm;
        (image.is_finite() && (image - limit).abs() > margin).then_some(image <= limit)
    }
}

fn add_scaled(destination: &mut [f64], column: &[f64], multiplier: f64) {
    if multiplier != 0.0 {
        for (value, &x) in destination.iter_mut().zip(column) {
            *value += multiplier * x;
        }
    }
}

/// Row-major Cholesky factor. When present, the intercept is factored first.
fn square_root(gram: &CrossProducts, fit_intercept: bool, guard: f64) -> Option<Vec<f64>> {
    let size = gram.size();
    let mut lower = Vec::new();
    lower.try_reserve_exact(size * size).ok()?;
    lower.resize(size * size, 0.0);
    let feature = |j| (j + size - usize::from(fit_intercept)) % size;
    for i in 0..size {
        let (previous, current) = lower.split_at_mut(i * size);
        let row = &mut current[..size];
        let entries = gram.row(feature(i));
        for (j, other) in previous.chunks_exact(size).enumerate() {
            let product: f64 = row[..j].iter().zip(other).map(|(a, b)| a * b).sum();
            row[j] = (entries[feature(j)] - product) / other[j];
        }
        let diagonal = entries[feature(i)];
        let pivot = diagonal - row[..i].iter().map(|a| a * a).sum::<f64>();
        if !pivot.is_normal() || pivot <= guard * diagonal {
            return None;
        }
        row[i] = pivot.sqrt();
    }
    // Bound the squared norm of the inverse after scaling by the feature
    // norms. Small pivots alone miss directions that cancel across columns.
    let mut inverse_column = vec![0.0; size];
    let mut inverse_norm_squared = 0.0;
    for j in 0..size {
        let column = feature(j);
        inverse_column[j] = gram.row(column)[column].sqrt() / lower[j * size + j];
        inverse_norm_squared += inverse_column[j] * inverse_column[j];
        for i in j + 1..size {
            let row = &lower[i * size..][..=i];
            let product: f64 = row[j..i]
                .iter()
                .zip(&inverse_column[j..i])
                .map(|(a, b)| a * b)
                .sum();
            let entry = -product / row[i];
            inverse_column[i] = entry;
            inverse_norm_squared += entry * entry;
        }
    }
    let relative_error = guard * size as f64 * inverse_norm_squared;
    (relative_error <= 0.01).then_some(lower)
}

// An orthogonal reflection taking the intercept basis vector to 1 / sqrt(n).
fn rotate_intercept(values: &mut [f64], scale: f64) {
    let component =
        (values[0] + values.iter().map(|value| value / scale).sum::<f64>()) / (1.0 + 1.0 / scale);
    for value in values.iter_mut() {
        *value = component / scale - *value;
    }
    values[0] += component;
}

pub(super) struct Columns<'a> {
    values: &'a [f64],
    nrows: usize,
    positions: &'a [usize],
}

impl MatrixShape for Columns<'_> {
    fn nrows(&self) -> usize {
        self.nrows
    }

    fn ncols(&self) -> usize {
        self.positions.len()
    }
}

impl MatrixErrorType for Columns<'_> {
    type Error = Infallible;
}

impl RawColumns<f64> for Columns<'_> {
    type Column<'a>
        = Column<'a>
    where
        Self: 'a;

    fn raw_column(&self, j: usize) -> Self::Column<'_> {
        Column(&self.values[self.positions[j] * self.nrows..][..self.nrows])
    }
}

pub(super) struct Column<'a>(&'a [f64]);

impl RawColumn<f64> for Column<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn stored_len(&self) -> usize {
        self.len()
    }

    fn dense_values(&self) -> Option<&[f64]> {
        Some(self.0)
    }

    fn for_each_stored(&self, mut f: impl FnMut(usize, f64)) {
        for (i, &value) in self.0.iter().enumerate() {
            f(i, value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_residuals_preserve_normalized_gradients_and_intercept() {
        let values = [0.0, 1.0, 2.0, -2.0, 4.0, 3.0, 1.0, -3.0, 2.0, 5.0];
        let matrix = LazyMatrix::from_column_parts(
            Columns {
                values: &values,
                nrows: 5,
                positions: &[0, 1],
            },
            Some(vec![0.25, -0.5]),
            Some(vec![0.5, 2.0]),
        );
        let y = [2.0, -1.0, 0.3, 5.0, -3.0];
        let columns: [[f64; 5]; 2] = [
            std::array::from_fn(|i| (values[i] - 0.25) / 0.5),
            std::array::from_fn(|i| (values[i + 5] + 0.5) / 2.0),
        ];
        let gradient = |beta: [f64; 2], beta_0: f64| {
            let d: [f64; 5] = std::array::from_fn(|i| {
                (beta_0 + beta[0] * columns[0][i] + beta[1] * columns[1][i] - y[i]) / 5.0
            });
            (
                columns.map(|x| x.iter().zip(d).map(|(x, d)| x * d).sum::<f64>()),
                d.iter().sum::<f64>(),
            )
        };
        let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} != {b}");
        for fit_intercept in [false, true] {
            let mut gram = CompactGaussian::new(&matrix, None, fit_intercept, None).unwrap();
            let anchor = [0.5, -0.2];
            let anchor_intercept = if fit_intercept { 0.7 } else { 0.0 };
            let (g, intercept_gradient) = gradient(anchor, anchor_intercept);
            gram.reanchor(&anchor, anchor_intercept, &g, intercept_gradient)
                .unwrap();
            for (beta, beta_0) in [
                (anchor, anchor_intercept),
                ([-0.3, 0.8], 2.0 * anchor_intercept),
            ] {
                gram.refresh_residual::<false>(&beta, beta_0);
                let mut actual = [0.0; 2];
                let actual_intercept = gram.gradient(&[0, 1], &mut actual);
                let (expected, expected_intercept) = gradient(beta, beta_0);
                actual
                    .into_iter()
                    .zip(expected)
                    .for_each(|(a, b)| close(a, b));
                close(
                    actual_intercept,
                    if fit_intercept {
                        expected_intercept
                    } else {
                        0.0
                    },
                );
            }
        }
    }

    #[test]
    fn rank_deficient_and_nearly_dependent_designs_use_the_original_rows() {
        for perturbation in [0.0, 1e-9] {
            let values = [1.0, 3.0, -1.0, 2.0, 1.0, 3.0 + perturbation, -1.0, 2.0];
            let matrix = LazyMatrix::from_column_parts(
                Columns {
                    values: &values,
                    nrows: 4,
                    positions: &[0, 1],
                },
                None,
                None,
            );
            assert!(CompactGaussian::new(&matrix, None, false, None).is_none());
            assert!(CompactGaussian::new(&matrix, None, true, None).is_none());
        }
    }

    #[cfg(feature = "faer_v0_24")]
    #[test]
    fn native_gram_rejects_nearly_dependent_columns() {
        let rows = 2048;
        let columns = 33;
        let x = faer::Mat::from_fn(rows, columns, |i, j| {
            let feature = if j == 1 { 0 } else { j };
            let value = if i % 64 == feature { 1.0 } else { -1.0 };
            value + if i == 0 && j == 1 { 1e-9 } else { 0.0 }
        });
        let matrix = LazyMatrix::from_column_parts(&x, None, None);
        assert!(CompactGaussian::new(&matrix, None, true, Some(GramKernel::native())).is_none());
    }

    #[test]
    fn rejects_subnormal_pivots() {
        let matrix = LazyMatrix::from_column_parts(
            Columns {
                values: &[3.15e-162; 4],
                nrows: 4,
                positions: &[0],
            },
            None,
            None,
        );
        assert!(CompactGaussian::new(&matrix, None, false, None).is_none());
    }
}
