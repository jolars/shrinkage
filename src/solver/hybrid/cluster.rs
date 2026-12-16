//! Exact signed blocks and scalar restrictions of the averaged objective.

use lazymatrix::{LazyMatrix, RawColumns};
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
use std::cmp::Ordering;

use super::aggregate::{Aggregate, has_sparse_columns};
use super::quadratic::Weights;
use super::residual::Residual;
use crate::error::finite;
use crate::solver::observer::notify_inner;
pub(super) use crate::sum::CompensatedSum as Sum;
use crate::{ClusteredLasso, FitError};
use crate::{SolverObserver, StepKind};

#[derive(Default)]
pub(super) struct Block<C = Vec<f64>> {
    id: usize,
    pub(super) members: Vec<usize>,
    pub(super) value: f64,
    pub(super) column: C,
    pub(super) curvature: f64,
}

#[cfg(test)]
impl Block<Aggregate> {
    pub(super) fn column<'a>(&'a self, buffer: &'a mut Vec<f64>, n: usize) -> &'a [f64] {
        self.column.as_slice(buffer, n)
    }
}

pub(super) struct BlockLevel {
    pub(super) value: f64,
    pub(super) block: usize,
}

impl PartialEq for BlockLevel {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for BlockLevel {}

impl PartialOrd for BlockLevel {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for BlockLevel {
    fn cmp(&self, other: &Self) -> Ordering {
        self.value
            .total_cmp(&other.value)
            .then(self.block.cmp(&other.block))
    }
}

fn numerical<E>(operation: &'static str, iteration: usize) -> FitError<E> {
    FitError::NumericalFailure {
        operation,
        iteration,
    }
}

impl super::Partition<ClusteredLasso> for State {
    fn new(n: usize, p: usize) -> Self {
        Self::new(n, p)
    }

    fn set_weights(&mut self, weights: &[f64]) {
        self.weights.set(weights);
    }

    fn set_screened(&mut self, zeroed: &[bool]) {
        self.screened.clear();
        self.screened.extend_from_slice(zeroed);
    }

    fn reset_residual(&mut self, residual: &[f64]) {
        self.residual.reset(residual);
    }

    fn rebuild<M: RawColumns<f64> + lazymatrix::MatrixErrorType>(
        &mut self,
        matrix: &LazyMatrix<M>,
        coefficients: &[f64],
        residual: &[f64],
        _: &ClusteredLasso,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        self.rebuild(matrix, coefficients, residual, iteration)
    }

    fn sweep_observed<E, T: SolverObserver + ?Sized>(
        &mut self,
        coefficients: &mut [f64],
        intercept: &mut f64,
        fit_intercept: bool,
        penalty: &ClusteredLasso,
        iteration: usize,
        observer: &mut T,
    ) -> Result<(), FitError<E>> {
        self.sweep_observed(
            coefficients,
            intercept,
            fit_intercept,
            penalty,
            iteration,
            observer,
        )
    }

    fn sweep_visits(&self) -> (usize, usize) {
        self.visits
    }

    fn labels(&self) -> &[usize] {
        &self.labels
    }

    fn values(&self) -> Vec<f64> {
        self.blocks.iter().map(|block| block.value).collect()
    }
}

fn validate_scalar(q: f64, b: f64, iteration: usize) -> Result<(), FitError> {
    if !q.is_finite() || q < 0.0 || !b.is_finite() || (q == 0.0 && b != 0.0) {
        return Err(numerical("forming a cluster scalar subproblem", iteration));
    }
    Ok(())
}

/// Minimize the original scalar restriction, retaining median intervals.
pub(super) fn scalar_minimum(
    q: f64,
    b: f64,
    current: f64,
    knots: &mut Vec<(f64, f64)>,
    iteration: usize,
) -> Result<f64, FitError> {
    validate_scalar(q, b, iteration)?;
    for &(knot, weight) in knots.iter() {
        finite(knot, "forming cluster knots", iteration)?;
        finite(weight, "forming cluster knot weights", iteration)?;
    }
    knots.retain(|&(_, w)| w > 0.0);
    let mut count = 0;
    let mut weight = Sum::default();
    for index in 0..knots.len() {
        let (knot, w) = knots[index];
        if count > 0 && knots[count - 1].0 == knot {
            weight.add(w);
            knots[count - 1].1 = weight.total();
        } else {
            weight = Sum::default();
            weight.add(w);
            knots[count] = (knot, w);
            count += 1;
        }
    }
    knots.truncate(count);
    let mut total = Sum::default();
    for &(_, weight) in knots.iter() {
        total.add(weight);
    }
    let total = finite(total.total(), "summing cluster knot weights", iteration)?;
    let mut prefix = Sum::default();
    if q == 0.0 {
        if total == 0.0 {
            return Ok(current);
        }
        for (index, &(knot, weight)) in knots.iter().enumerate() {
            prefix.add(weight);
            if prefix.total() > total / 2.0 {
                return Ok(knot);
            }
            if prefix.total() == total / 2.0 {
                return Ok(current.clamp(knot, knots[index + 1].0));
            }
        }
        return Err(numerical("locating a cluster weighted median", iteration));
    }
    for &(knot, weight) in knots.iter() {
        let root = finite(
            (b + total - 2.0 * prefix.total()) / q,
            "minimizing a cluster coordinate",
            iteration,
        )?;
        if root <= knot {
            return Ok(root);
        }
        prefix.add(weight);
        let right = finite(
            q * knot - b + 2.0 * prefix.total() - total,
            "checking a cluster knot derivative",
            iteration,
        )?;
        if right >= 0.0 {
            return Ok(knot);
        }
    }
    Ok(finite(
        (b - total) / q,
        "minimizing a cluster coordinate",
        iteration,
    )?)
}

/// Minimize a quadratic plus the weighted distances to intervals.
/// Each pair of consecutive jumps holds the two endpoints of one interval
/// and its weight. A zero-width interval represents an absolute deviation.
pub(super) fn scalar_minimum_with_jumps(
    q: f64,
    b: f64,
    current: f64,
    jumps: &mut [(f64, f64)],
    iteration: usize,
) -> Result<f64, FitError> {
    validate_scalar(q, b, iteration)?;
    let mut slope = Sum::default();
    for interval in jumps.chunks_exact(2) {
        slope.add(-interval[0].1);
    }
    // Both extreme slopes are bounded by the sum of the weights plus |b|.
    // Accumulate exactly when that bound cannot be kept below binary64's limit.
    let bound = slope.total().abs() + b.abs();
    if !bound.is_finite() || bound == f64::MAX {
        return wide_scalar_minimum(q, b, current, jumps, iteration);
    }
    jumps.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    slope.add(-b);
    let initial = -slope.total();
    let right_coefficients = jumps.chunk_by(|a, b| a.0 == b.0).map(|tied| {
        for &(_, jump) in tied {
            slope.add(jump);
        }
        (tied[0].0, -slope.total())
    });
    if q > 0.0 {
        return scalar_root(q, initial, right_coefficients, iteration);
    }
    if jumps.is_empty() {
        return Ok(current);
    }
    let mut right_coefficients = right_coefficients.peekable();
    while let Some((point, right)) = right_coefficients.next() {
        let right = finite(right, "checking a cluster knot derivative", iteration)?;
        if right < 0.0 {
            return Ok(point);
        }
        if right == 0.0 {
            let upper = right_coefficients.peek().map_or(point, |&(next, _)| next);
            return Ok(current.clamp(point, upper));
        }
    }
    Err(numerical(
        "locating a cluster minimizing interval",
        iteration,
    ))
}

fn wide_scalar_minimum(
    q: f64,
    b: f64,
    current: f64,
    jumps: &mut [(f64, f64)],
    iteration: usize,
) -> Result<f64, FitError> {
    let rational = |value| BigRational::from_float(value).expect("finite scalar restriction");
    let mut slope = -rational(b);
    for interval in jumps.chunks_exact(2) {
        slope -= rational(interval[0].1);
    }
    let curvature = rational(q);
    let root = |slope: BigRational| {
        let value = (-slope / &curvature).to_f64().unwrap_or(f64::NAN);
        Ok(finite(value, "minimizing a cluster coordinate", iteration)?)
    };

    jumps.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let mut knots = jumps.chunk_by(|a, b| a.0 == b.0).peekable();
    while let Some(tied) = knots.next() {
        let point = tied[0].0;
        let quadratic = &curvature * rational(point);
        if q > 0.0 && quadratic >= -&slope {
            return root(slope);
        }
        for &(_, weight) in tied {
            slope += rational(weight);
        }
        let derivative = quadratic + &slope;
        if derivative.is_positive() || (q > 0.0 && derivative.is_zero()) {
            return Ok(point);
        }
        if derivative.is_zero() {
            let upper = knots.peek().map_or(point, |next| next[0].0);
            return Ok(current.clamp(point, upper));
        }
    }
    if q == 0.0 {
        return Ok(current);
    }
    root(slope)
}

fn scalar_root(
    q: f64,
    initial: f64,
    right_coefficients: impl Iterator<Item = (f64, f64)>,
    iteration: usize,
) -> Result<f64, FitError> {
    let checked = |value| finite(value, "checking a cluster knot derivative", iteration);
    let root = |linear: f64| {
        finite(linear / q, "minimizing a cluster coordinate", iteration).map_err(FitError::from)
    };
    let mut linear = checked(initial)?;
    for (point, right) in right_coefficients {
        if q.mul_add(point, -linear).is_sign_positive() {
            return root(linear);
        }
        linear = checked(right)?;
        if q.mul_add(point, -linear).is_sign_positive() {
            return Ok(point);
        }
    }
    root(linear)
}

pub(super) struct State {
    pub(super) blocks: Vec<Block<Aggregate>>,
    pub(super) labels: Vec<usize>,
    pub(super) residual: Residual,
    weights: Weights,
    positions: Vec<usize>,
    order: Vec<usize>,
    sweep_order: Vec<usize>,
    knots: Vec<(f64, f64)>,
    spare: Vec<Block<Aggregate>>,
    sparse_design: bool,
    aggregate_buffer: Vec<f64>,
    screened: Vec<bool>,
    visits: (usize, usize),
}

impl State {
    #[cfg(test)]
    pub(super) fn aggregate_capacity_bytes(&self) -> usize {
        self.blocks
            .iter()
            .chain(&self.spare)
            .map(|block| block.column.capacity_bytes())
            .sum()
    }

    pub(super) fn new(n: usize, p: usize) -> Self {
        Self {
            visits: (0, 0),
            blocks: Vec::new(),
            labels: vec![usize::MAX; p],
            residual: Residual::new(n),
            weights: Weights::default(),
            positions: vec![usize::MAX; p],
            order: Vec::with_capacity(p),
            sweep_order: Vec::with_capacity(p),
            knots: Vec::with_capacity(p + 1),
            spare: Vec::new(),
            sparse_design: false,
            aggregate_buffer: Vec::new(),
            screened: vec![false; p],
        }
    }

    pub(super) fn rebuild<M: RawColumns<f64> + lazymatrix::MatrixErrorType>(
        &mut self,
        matrix: &LazyMatrix<M>,
        coefficients: &[f64],
        residual: &[f64],
        iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        self.spare.append(&mut self.blocks);
        self.positions.fill(usize::MAX);
        self.order.clear();
        self.order.extend(0..coefficients.len());
        self.order.sort_unstable_by(|&a, &b| {
            let left = if coefficients[a] == 0.0 {
                0.0
            } else {
                coefficients[a]
            };
            let right = if coefficients[b] == 0.0 {
                0.0
            } else {
                coefficients[b]
            };
            left.total_cmp(&right).then(a.cmp(&b))
        });
        for &member in &self.order {
            let value = if coefficients[member] == 0.0 {
                0.0
            } else {
                coefficients[member]
            };
            if self.blocks.last().is_none_or(|block| block.value != value) {
                let mut block = self.spare.pop().unwrap_or_default();
                block.id = self.blocks.len();
                block.value = value;
                block.members.clear();
                self.positions[block.id] = self.blocks.len();
                self.blocks.push(block);
            }
            let label = self.blocks.len() - 1;
            self.blocks[label].members.push(member);
            self.labels[member] = label;
        }
        let n = residual.len();
        self.sparse_design = has_sparse_columns(matrix);
        for block in &mut self.blocks {
            if self.sparse_design {
                block.members.shrink_to(2 * block.members.len().max(8));
            }
            // Rebuilding in canonical feature order discards the arithmetic
            // history of earlier crossings and merges.
            let columns = block
                .members
                .iter()
                .copied()
                .filter(|&j| !self.screened.get(j).copied().unwrap_or(false))
                .map(|j| (matrix.column(j), 1.0));
            block.column.rebuild(columns, n, self.sparse_design);
            block.curvature =
                block
                    .column
                    .curvature(&self.weights, &mut self.aggregate_buffer, n, iteration)?;
        }
        for block in &mut self.spare {
            block.members.clear();
            // Retired large memberships must not accumulate across changing
            // partitions; small buffers remain useful for future singletons.
            block.members.shrink_to(8);
            if self.sparse_design {
                block.column = Aggregate::default();
            }
        }
        self.residual.reset(residual);
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn sweep<E>(
        &mut self,
        coefficients: &mut [f64],
        intercept: &mut f64,
        fit_intercept: bool,
        penalty: &ClusteredLasso,
        iteration: usize,
    ) -> Result<(), FitError<E>> {
        self.sweep_observed(
            coefficients,
            intercept,
            fit_intercept,
            penalty,
            iteration,
            &mut crate::solver::observer::NoObserver,
        )
    }

    pub(super) fn sweep_observed<E, T: SolverObserver + ?Sized>(
        &mut self,
        coefficients: &mut [f64],
        intercept: &mut f64,
        fit_intercept: bool,
        penalty: &ClusteredLasso,
        iteration: usize,
        observer: &mut T,
    ) -> Result<(), FitError<E>> {
        self.visits = (0, 0);
        self.sweep_order.clear();
        self.sweep_order
            .extend(self.blocks.iter().map(|block| block.id));
        for visit in 0..self.sweep_order.len() {
            let index = self.positions[self.sweep_order[visit]];
            if index == usize::MAX {
                continue;
            }
            let block = &self.blocks[index];
            // A full PG transition can split ordinary zeros away from a
            // certified zero block without moving its fixed members.
            if block
                .members
                .iter()
                .any(|&j| self.screened.get(j).copied().unwrap_or(false))
            {
                continue;
            }
            self.visits.0 += block.members.len();
            self.visits.1 += 1;
            let column = block.column.for_sweep(
                &self.weights,
                &mut self.aggregate_buffer,
                self.residual.len(),
            );
            let b = self
                .residual
                .linear(&column, &self.weights, block.value, iteration)?;
            self.knots.clear();
            let mass = block.members.len() as f64;
            let mut inserted_zero = false;
            for (other_index, other) in self.blocks.iter().enumerate() {
                if other_index == index {
                    continue;
                }
                if !inserted_zero && other.value >= 0.0 {
                    self.knots.push((0.0, penalty.l1() * mass));
                    inserted_zero = true;
                }
                self.knots.push((
                    other.value,
                    penalty.fusion() * mass * other.members.len() as f64,
                ));
            }
            if !inserted_zero {
                self.knots.push((0.0, penalty.l1() * mass));
            }
            let value = scalar_minimum(block.curvature, b, block.value, &mut self.knots, iteration)
                .map_err(|error| FitError::from_component(error, iteration))?;
            let value = if value == 0.0 { 0.0 } else { value };
            let delta = finite(
                value - block.value,
                "moving a cluster coordinate",
                iteration,
            )?;
            if delta == 0.0 {
                continue;
            }
            self.residual
                .subtract(&column, &self.weights, delta, iteration)?;
            for &j in &block.members {
                coefficients[j] = value;
            }
            self.move_block(index, value, iteration)?;
            notify_inner(
                observer,
                coefficients,
                *intercept,
                iteration + 1,
                visit + 1,
                StepKind::Block { index: visit },
            );
        }
        if fit_intercept {
            let previous = *intercept;
            self.residual
                .update_intercept(&self.weights, intercept, iteration)?;
            if *intercept != previous {
                notify_inner(
                    observer,
                    coefficients,
                    *intercept,
                    iteration + 1,
                    self.sweep_order.len() + 1,
                    StepKind::Intercept,
                );
            }
        }
        Ok(())
    }

    fn move_block<E>(
        &mut self,
        index: usize,
        value: f64,
        iteration: usize,
    ) -> Result<(), FitError<E>> {
        let mut moved = self.blocks.remove(index);
        moved.value = value;
        let position = self.blocks.partition_point(|block| block.value < value);
        if self
            .blocks
            .get(position)
            .is_some_and(|block| block.value == value)
        {
            let mut other = self.blocks.remove(position);
            self.positions[other.id] = usize::MAX;
            if other.members.capacity() > moved.members.capacity() {
                std::mem::swap(&mut moved.members, &mut other.members);
            }
            moved.members.extend_from_slice(&other.members);
            moved.members.sort_unstable();
            let n = self.residual.len();
            moved
                .column
                .merge(&mut other.column, &mut self.aggregate_buffer, n);
            moved.curvature =
                moved
                    .column
                    .curvature(&self.weights, &mut self.aggregate_buffer, n, iteration)?;
            other.members.clear();
            other.members.shrink_to(8);
            if self.sparse_design {
                other.column = Aggregate::default();
            }
            self.spare.push(other);
        }
        self.blocks.insert(position, moved);
        for (label, block) in self.blocks.iter().enumerate().skip(index.min(position)) {
            self.positions[block.id] = label;
            for &j in &block.members {
                self.labels[j] = label;
            }
        }
        Ok(())
    }
}
