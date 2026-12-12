use std::cmp::Ordering;

use lazymatrix::{LazyColumn, LazyMatrix, RawColumn, RawColumns};

use super::quadratic::{Weights, checked_curvature};
use crate::FitError;
use crate::error::finite;

pub(super) fn has_sparse_columns<M: RawColumns<f64>>(matrix: &LazyMatrix<M>) -> bool {
    let rows = matrix.nrows();
    (0..matrix.ncols()).any(|j| matrix.column(j).raw().stored_len() < rows)
}

pub(super) enum Aggregate {
    Dense(Vec<f64>),
    Sparse(Sparse),
}

impl Default for Aggregate {
    fn default() -> Self {
        Self::Dense(Vec::new())
    }
}

pub(super) struct Sparse {
    pub(super) background: f64,
    pub(super) entries: Vec<(usize, f64)>,
}

pub(super) enum SweepColumn<'a> {
    Dense(&'a [f64]),
    Sparse(&'a Sparse),
}

impl Sparse {
    pub(super) fn values(&self, n: usize) -> impl Iterator<Item = f64> + '_ {
        let mut entries = self.entries.iter().peekable();
        (0..n).map(move |row| match entries.peek() {
            Some(&&(index, value)) if index == row => {
                entries.next();
                value
            }
            _ => self.background,
        })
    }

    fn materialize_into(&self, buffer: &mut Vec<f64>, n: usize) {
        buffer.resize(n, self.background);
        buffer.fill(self.background);
        for &(row, value) in &self.entries {
            buffer[row] = value;
        }
    }

    fn merge(&mut self, other: &Self) {
        let mut entries = Vec::with_capacity(self.entries.len() + other.entries.len());
        let mut left = self.entries.iter().copied().peekable();
        let mut right = other.entries.iter().copied().peekable();
        while let (Some(&(i, a)), Some(&(j, b))) = (left.peek(), right.peek()) {
            match i.cmp(&j) {
                Ordering::Less => {
                    left.next();
                    entries.push((i, a + other.background));
                }
                Ordering::Equal => {
                    left.next();
                    right.next();
                    entries.push((i, a + b));
                }
                Ordering::Greater => {
                    right.next();
                    entries.push((j, self.background + b));
                }
            }
        }
        entries.extend(left.map(|(i, a)| (i, a + other.background)));
        entries.extend(right.map(|(j, b)| (j, self.background + b)));
        self.background += other.background;
        self.entries = entries;
    }
}

fn sparse_limit(n: usize) -> usize {
    n / (size_of::<(usize, f64)>() / size_of::<f64>())
}

impl Aggregate {
    pub(super) fn rebuild<C: RawColumn<f64>>(
        &mut self,
        columns: impl Iterator<Item = (LazyColumn<C, f64>, f64)> + Clone,
        n: usize,
        sparse_design: bool,
    ) {
        if sparse_design {
            let stored = columns
                .clone()
                .map(|(column, _)| column.raw().stored_len())
                .fold(0, usize::saturating_add);
            if stored <= sparse_limit(n) {
                self.rebuild_sparse(columns, stored);
                return;
            }
        }

        if !matches!(self, Self::Dense(_)) {
            *self = Self::default();
        }
        let Self::Dense(aggregate) = self else {
            unreachable!();
        };
        aggregate.resize(n, 0.0);
        aggregate.fill(0.0);
        for (column, sign) in columns {
            column.scaled_add_to(sign, aggregate);
        }
    }

    fn rebuild_sparse<C: RawColumn<f64>>(
        &mut self,
        columns: impl Iterator<Item = (LazyColumn<C, f64>, f64)>,
        stored: usize,
    ) {
        if !matches!(self, Self::Sparse(_)) {
            *self = Self::Sparse(Sparse {
                background: 0.0,
                entries: Vec::new(),
            });
        }
        let Self::Sparse(aggregate) = self else {
            unreachable!();
        };
        aggregate.background = 0.0;
        aggregate.entries.clear();
        if aggregate.entries.capacity() > 2 * stored {
            // A buffer reused for a smaller block must fit the new support.
            aggregate.entries = Vec::new();
        }
        aggregate.entries.reserve_exact(stored);
        for (column, sign) in columns {
            aggregate.background += -sign * column.center() / column.scale();
            let multiplier = sign / column.scale();
            column.raw().for_each_stored(|row, value| {
                aggregate.entries.push((row, multiplier * value));
            });
        }
        // Preserve the addition order of features and duplicate raw entries.
        aggregate.entries.sort_by_key(|&(row, _)| row);
        aggregate.entries.dedup_by(|later, first| {
            if later.0 == first.0 {
                first.1 += later.1;
                true
            } else {
                false
            }
        });
        for (_, value) in &mut aggregate.entries {
            *value += aggregate.background;
        }
    }

    pub(super) fn curvature<E>(
        &self,
        weights: &Weights,
        buffer: &mut Vec<f64>,
        n: usize,
        iteration: usize,
    ) -> Result<f64, FitError<E>> {
        match self {
            Self::Sparse(column) if weights.unweighted() => {
                let background =
                    finite(column.background, "forming a cluster aggregate", iteration)?;
                let absent = (n - column.entries.len()) as f64;
                let n = n as f64;
                let mut curvature = absent * (background * background / n);
                let mut nonzero = background != 0.0;
                for &(_, value) in &column.entries {
                    finite(value, "forming a cluster aggregate", iteration)?;
                    curvature += value * value / n;
                    nonzero |= value != 0.0;
                }
                checked_curvature(curvature, nonzero, iteration)
            }
            _ => weights.curvature(self.as_slice(buffer, n), iteration),
        }
    }

    pub(super) fn as_slice<'a>(&'a self, buffer: &'a mut Vec<f64>, n: usize) -> &'a [f64] {
        match self {
            Self::Dense(column) => column,
            Self::Sparse(column) => {
                column.materialize_into(buffer, n);
                buffer
            }
        }
    }

    pub(super) fn for_sweep<'a>(
        &'a self,
        weights: &Weights,
        buffer: &'a mut Vec<f64>,
        n: usize,
    ) -> SweepColumn<'a> {
        match self {
            Self::Sparse(column) if weights.unweighted() => SweepColumn::Sparse(column),
            _ => SweepColumn::Dense(self.as_slice(buffer, n)),
        }
    }

    pub(super) fn negate(&mut self) {
        match self {
            Self::Dense(values) => {
                for value in values {
                    *value = -*value;
                }
            }
            Self::Sparse(column) => {
                column.background = -column.background;
                for (_, value) in &mut column.entries {
                    *value = -*value;
                }
            }
        }
    }

    pub(super) fn merge(&mut self, other: &mut Self, buffer: &mut Vec<f64>, n: usize) {
        if matches!(self, Self::Sparse(_)) && matches!(other, Self::Dense(_)) {
            std::mem::swap(self, other);
        }
        if let Self::Sparse(left) = self {
            if let Self::Sparse(right) = other {
                if left.entries.len() + right.entries.len() <= sparse_limit(n) {
                    left.merge(right);
                    return;
                }
            }
            let mut dense = Vec::new();
            left.materialize_into(&mut dense, n);
            *self = Self::Dense(dense);
        }
        let Self::Dense(destination) = self else {
            unreachable!();
        };
        for (a, b) in destination.iter_mut().zip(other.as_slice(buffer, n)) {
            *a += b;
        }
    }

    #[cfg(test)]
    pub(super) fn capacity_bytes(&self) -> usize {
        match self {
            Self::Dense(values) => values.capacity() * size_of::<f64>(),
            Self::Sparse(column) => column.entries.capacity() * size_of::<(usize, f64)>(),
        }
    }
}
