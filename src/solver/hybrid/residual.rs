//! Residuals for sweeps over dense and sparse aggregate columns.

use super::aggregate::{Sparse, SweepColumn};
use super::quadratic::Weights;
use crate::FitError;
use crate::error::finite;
use crate::sum::CompensatedSum;

#[derive(Default)]
struct Moments {
    mean: CompensatedSum,
    max_abs: f64,
}

impl Moments {
    fn shifted_offset(&self, offset: f64, change: f64) -> Option<f64> {
        let next = offset - change;
        let applied = offset - next;
        // Check the uniform part before touching any stored rows.
        ((self.max_abs + next.abs()).is_finite()
            && (applied != 0.0 || change == 0.0)
            && accurately_represents(applied, change))
        .then_some(next)
    }
}

fn accurately_represents(actual: f64, expected: f64) -> bool {
    (actual - expected).abs() <= 64.0 * f64::EPSILON * expected.abs().max(1.0)
}

/// A Gaussian sparse sweep represents the residual as `base + offset`.
/// Dense and weighted updates use the existing row-wise kernels.
pub(super) struct Residual {
    base: Vec<f64>,
    offset: f64,
    moments: Option<Moments>,
}

impl Residual {
    pub(super) fn new(n: usize) -> Self {
        Self {
            base: vec![0.0; n],
            offset: 0.0,
            moments: None,
        }
    }

    pub(super) fn reset(&mut self, values: &[f64]) {
        self.base.copy_from_slice(values);
        self.offset = 0.0;
        self.moments = None;
    }

    pub(super) fn len(&self) -> usize {
        self.base.len()
    }

    pub(super) fn iter(&self) -> impl Iterator<Item = f64> + '_ {
        self.base.iter().map(|base| base + self.offset)
    }

    #[cfg(test)]
    pub(super) fn base(&self) -> &[f64] {
        &self.base
    }

    fn prepare_moments(&mut self) {
        self.moments.get_or_insert_with(|| {
            let inverse_n = 1.0 / self.base.len() as f64;
            let mut moments = Moments::default();
            for &value in &self.base {
                moments.mean.add(value * inverse_n);
                moments.max_abs = moments.max_abs.max(value.abs());
            }
            moments
        });
    }

    fn materialize<E>(&mut self, iteration: usize) -> Result<(), FitError<E>> {
        if self.offset != 0.0 {
            for value in &mut self.base {
                *value = finite(
                    *value + self.offset,
                    "materializing a hybrid residual",
                    iteration,
                )?;
            }
            self.offset = 0.0;
            self.moments = None;
        }
        Ok(())
    }

    pub(super) fn linear<E>(
        &mut self,
        column: &SweepColumn<'_>,
        weights: &Weights,
        value: f64,
        iteration: usize,
    ) -> Result<f64, FitError<E>> {
        let sparse = match column {
            SweepColumn::Dense(column) => {
                self.materialize(iteration)?;
                return weights.linear(column, &self.base, value, iteration);
            }
            SweepColumn::Sparse(column) => column,
        };
        let inverse_n = 1.0 / self.len() as f64;
        self.prepare_moments();
        let mut implicit_mean = self.moments.as_ref().unwrap().mean;
        let mut linear = 0.0;
        for &(row, a) in &sparse.entries {
            let base = self.base[row];
            implicit_mean.add(-base * inverse_n);
            linear += a * (base + self.offset + a * value) * inverse_n;
        }
        if sparse.background != 0.0 {
            let fraction = (self.len() - sparse.entries.len()) as f64 * inverse_n;
            implicit_mean.add(fraction * (self.offset + sparse.background * value));
            linear += sparse.background * implicit_mean.total();
        }
        if !linear.is_finite() {
            // Grouping the implicit rows can overflow outside the range of
            // the direct row-wise calculation.
            let n = self.len() as f64;
            linear = sparse
                .values(self.len())
                .zip(self.iter())
                .map(|(a, r)| a * (r + a * value) / n)
                .sum();
        }
        Ok(finite(
            linear,
            "forming a sparse cluster linear term",
            iteration,
        )?)
    }

    pub(super) fn subtract<E>(
        &mut self,
        column: &SweepColumn<'_>,
        weights: &Weights,
        delta: f64,
        iteration: usize,
    ) -> Result<(), FitError<E>> {
        match column {
            SweepColumn::Sparse(column) => {
                if self.subtract_sparse(column, delta) {
                    return Ok(());
                }
                self.materialize(iteration)?;
                self.moments = None;
                let n = self.base.len();
                for (value, a) in self.base.iter_mut().zip(column.values(n)) {
                    *value = finite(*value - a * delta, "updating cluster residuals", iteration)?;
                }
                Ok(())
            }
            SweepColumn::Dense(column) => {
                self.materialize(iteration)?;
                self.moments = None;
                weights.subtract(column, &mut self.base, delta, iteration)
            }
        }
    }

    fn subtract_sparse(&mut self, column: &Sparse, delta: f64) -> bool {
        self.prepare_moments();
        let inverse_n = 1.0 / self.base.len() as f64;
        let moments = self.moments.as_mut().unwrap();
        let offset = self.offset;
        let Some(next_offset) = moments.shifted_offset(offset, column.background * delta) else {
            return false;
        };
        let update = |base: f64, a: f64| (base + offset) - a * delta;
        let representable = column.entries.iter().all(|&(row, a)| {
            let updated = update(self.base[row], a);
            let base = updated - next_offset;
            // A large common shift can erase a small residual at a stored row.
            base.is_finite() && accurately_represents(base + next_offset, updated)
        });
        if !representable {
            return false;
        }
        for &(row, a) in &column.entries {
            let base = &mut self.base[row];
            moments.mean.add(-*base * inverse_n);
            *base = update(*base, a) - next_offset;
            moments.mean.add(*base * inverse_n);
            moments.max_abs = moments.max_abs.max(base.abs());
        }
        self.offset = next_offset;
        true
    }

    pub(super) fn update_intercept<E>(
        &mut self,
        weights: &Weights,
        intercept: &mut f64,
        iteration: usize,
    ) -> Result<(), FitError<E>> {
        if let Some(moments) = &self.moments {
            let mut mean = moments.mean;
            mean.add(self.offset);
            let delta = mean.total();
            if let Some(next_offset) = moments.shifted_offset(self.offset, delta) {
                *intercept = finite(
                    *intercept + delta,
                    "updating the hybrid intercept",
                    iteration,
                )?;
                self.offset = next_offset;
                return Ok(());
            }
        }
        self.materialize(iteration)?;
        self.moments = None;
        weights.update_intercept(&mut self.base, intercept, iteration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::convert::Infallible;

    #[test]
    fn sparse_linear_term_keeps_small_implicit_contributions() {
        let sparse = Sparse {
            background: 1.0,
            entries: vec![(1, 0.0)],
        };
        let mut residual = Residual::new(4);
        residual.reset(&[1.0, 1e20, 3.0, -2.0]);
        let linear = residual
            .linear::<Infallible>(&SweepColumn::Sparse(&sparse), &Weights::default(), 0.0, 0)
            .unwrap();
        assert_eq!(linear, 0.5);
    }

    #[test]
    fn large_offset_updates_preserve_small_stored_residuals() {
        let sparse = Sparse {
            background: 1.0,
            entries: vec![(1, 0.0)],
        };
        let weights = Weights::default();
        let mut residual = Residual::new(4);
        residual.reset(&[1e20, 1.0, 1e20, 1e20]);
        residual
            .subtract::<Infallible>(&SweepColumn::Sparse(&sparse), &weights, 1e20, 0)
            .unwrap();
        assert_eq!(residual.iter().collect::<Vec<_>>(), [0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn small_uniform_updates_survive_a_large_residual_offset() {
        let sparse = Sparse {
            background: 1.0,
            entries: Vec::new(),
        };
        let column = SweepColumn::Sparse(&sparse);
        let weights = Weights::default();
        let mut residual = Residual::new(4);
        residual.reset(&[1e20; 4]);
        residual
            .subtract::<Infallible>(&column, &weights, 1e20, 0)
            .unwrap();
        residual
            .subtract::<Infallible>(&column, &weights, 1.0, 0)
            .unwrap();
        assert_eq!(residual.iter().collect::<Vec<_>>(), [-1.0; 4]);
    }

    #[test]
    fn sparse_and_dense_updates_keep_residuals_and_intercept_in_sync() {
        let sparse = Sparse {
            background: 0.5,
            entries: vec![(0, 2.0), (3, -1.0)],
        };
        let dense = [1.0, -1.0, 2.0, 2.0];
        let expanded = [2.0, 0.5, 0.5, -1.0];
        let weights = Weights::default();
        let mut reference = [0.0, 1.0, -4.0, 2.0];
        let mut residual = Residual::new(4);
        residual.reset(&reference);
        for (column, reference_column) in [
            (SweepColumn::Sparse(&sparse), &expanded),
            (SweepColumn::Dense(&dense), &dense),
            (SweepColumn::Sparse(&sparse), &expanded),
        ] {
            let actual = residual
                .linear::<Infallible>(&column, &weights, -0.5, 0)
                .unwrap();
            let expected = weights
                .linear::<Infallible>(reference_column, &reference, -0.5, 0)
                .unwrap();
            assert_eq!(actual, expected);
            residual
                .subtract::<Infallible>(&column, &weights, 0.25, 0)
                .unwrap();
            weights
                .subtract::<Infallible>(reference_column, &mut reference, 0.25, 0)
                .unwrap();
            assert_eq!(residual.iter().collect::<Vec<_>>(), reference);
        }
        let mut intercept = 0.5;
        let mut expected = intercept;
        residual
            .update_intercept::<Infallible>(&weights, &mut intercept, 0)
            .unwrap();
        weights
            .update_intercept::<Infallible>(&mut reference, &mut expected, 0)
            .unwrap();
        assert_eq!(intercept, expected);
        assert_eq!(residual.iter().collect::<Vec<_>>(), reference);
    }
}
