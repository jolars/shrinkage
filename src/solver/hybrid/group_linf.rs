//! Exact signed-block sweeps for overlapping group infinity penalties.

use lazymatrix::{LazyMatrix, MatrixErrorType, RawColumns};
use std::collections::BTreeSet;

use super::{
    Partition,
    cluster::{Block, BlockLevel, scalar_minimum_with_jumps},
    quadratic::Weights,
};
use crate::error::finite;
use crate::solver::observer::notify_inner;
use crate::{FitError, GroupLinf, SolverObserver, StepKind};

#[derive(Default)]
struct Group {
    levels: BTreeSet<BlockLevel>,
    mass: f64,
}

impl Group {
    fn outside_maximum(&self, block: usize) -> f64 {
        self.levels
            .iter()
            .rfind(|level| level.block != block)
            .map_or(0.0, |level| level.value)
    }

    fn move_block(&mut self, block: usize, old: f64, value: f64) {
        let removed = self.levels.remove(&BlockLevel { value: old, block });
        debug_assert!(removed);
        self.levels.insert(BlockLevel { value, block });
    }
}

pub(super) struct State {
    blocks: Vec<Block>,
    spare: Vec<Block>,
    labels: Vec<usize>,
    signs: Vec<f64>,
    order: Vec<usize>,
    groups: Vec<Group>,
    incidence: Vec<Vec<usize>>,
    weights: Weights,
    residual: Vec<f64>,
    jumps: Vec<(f64, f64)>,
    dirty: bool,
    visits: (usize, usize),
}

impl State {
    fn rebuild_partition<M: RawColumns<f64> + MatrixErrorType>(
        &mut self,
        matrix: &LazyMatrix<M>,
        coefficients: &[f64],
        penalty: &GroupLinf,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        self.spare.append(&mut self.blocks);
        self.order.clear();
        self.order.extend(0..coefficients.len());
        self.order.sort_unstable_by(|&a, &b| {
            coefficients[a]
                .abs()
                .total_cmp(&coefficients[b].abs())
                .then(a.cmp(&b))
        });
        for &j in &self.order {
            let magnitude = coefficients[j].abs();
            if self
                .blocks
                .last()
                .is_none_or(|block| block.value != magnitude)
            {
                let mut block = self.spare.pop().unwrap_or_default();
                block.value = magnitude;
                block.members.clear();
                block.column.clear();
                block.curvature = 0.0;
                if magnitude != 0.0 {
                    block.column.resize(self.residual.len(), 0.0);
                }
                self.blocks.push(block);
            }
            self.labels[j] = self.blocks.len() - 1;
            let block = self.blocks.last_mut().unwrap();
            block.members.push(j);
            self.signs[j] = if magnitude == 0.0 {
                0.0
            } else {
                let sign = coefficients[j].signum();
                matrix.column(j).scaled_add_to(sign, &mut block.column);
                sign
            };
        }
        for block in &mut self.blocks {
            if block.value != 0.0 {
                block.curvature = self.weights.curvature(&block.column, iteration)?;
            }
        }
        for block in &mut self.spare {
            block.members.clear();
            block.members.shrink_to(8);
        }

        self.incidence.resize_with(self.blocks.len(), Vec::new);
        self.incidence.iter_mut().for_each(Vec::clear);
        let groups = penalty.effective();
        self.groups.resize_with(groups.len(), Group::default);
        for (index, ((members, mass), group)) in groups.zip(&mut self.groups).enumerate() {
            group.mass = mass;
            group.levels.clear();
            for &j in members {
                let block = self.labels[j];
                let value = self.blocks[block].value;
                if value != 0.0 && group.levels.insert(BlockLevel { value, block }) {
                    self.incidence[block].push(index);
                }
            }
        }
        self.dirty = false;
        Ok(())
    }
}

impl Partition<GroupLinf> for State {
    fn new(n: usize, p: usize) -> Self {
        Self {
            blocks: Vec::new(),
            spare: Vec::new(),
            labels: vec![usize::MAX; p],
            signs: vec![0.0; p],
            order: Vec::with_capacity(p),
            groups: Vec::new(),
            incidence: Vec::new(),
            weights: Weights::default(),
            residual: vec![0.0; n],
            jumps: Vec::new(),
            dirty: false,
            visits: (0, 0),
        }
    }

    fn set_weights(&mut self, weights: &[f64]) {
        self.weights.set(weights);
    }

    fn set_screened(&mut self, _: &[bool]) {
        // Sweeps hold the entire zero block fixed.
    }

    fn reset_residual(&mut self, residual: &[f64]) {
        self.residual.copy_from_slice(residual);
    }

    fn rebuild<M: RawColumns<f64> + MatrixErrorType>(
        &mut self,
        matrix: &LazyMatrix<M>,
        coefficients: &[f64],
        residual: &[f64],
        penalty: &GroupLinf,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        self.reset_residual(residual);
        self.rebuild_partition(matrix, coefficients, penalty, iteration)
    }

    fn prepare_sweep<M: RawColumns<f64> + MatrixErrorType>(
        &mut self,
        matrix: &LazyMatrix<M>,
        coefficients: &[f64],
        penalty: &GroupLinf,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        if self.dirty {
            self.rebuild_partition(matrix, coefficients, penalty, iteration)?;
        }
        Ok(())
    }

    fn sweep_observed<E, T: SolverObserver + ?Sized>(
        &mut self,
        coefficients: &mut [f64],
        intercept: &mut f64,
        fit_intercept: bool,
        _: &GroupLinf,
        iteration: usize,
        observer: &mut T,
    ) -> Result<(), FitError<E>> {
        self.visits = (0, 0);
        for (index, incident) in self.incidence.iter().enumerate() {
            let block = &self.blocks[index];
            if block.value == 0.0 {
                continue;
            }
            self.visits.0 += block.members.len();
            self.visits.1 += 1;
            let linear =
                self.weights
                    .linear(&block.column, &self.residual, block.value, iteration)?;
            self.jumps.clear();
            for &g in incident {
                let group = &self.groups[g];
                let maximum = group.outside_maximum(index);
                // max(|z|, maximum) differs from the distance to this
                // interval by a constant.
                self.jumps
                    .extend([(-maximum, group.mass), (maximum, group.mass)]);
            }
            let value = scalar_minimum_with_jumps(
                block.curvature,
                linear,
                block.value,
                &mut self.jumps,
                iteration,
            )
            .map_err(|error| FitError::from_component(error, iteration))?;
            let delta = finite(
                value - block.value,
                "moving a group infinity block",
                iteration,
            )?;
            if delta == 0.0 {
                continue;
            }
            self.weights
                .subtract(&block.column, &mut self.residual, delta, iteration)?;
            for &j in &block.members {
                coefficients[j] = self.signs[j] * value + 0.0;
            }
            let old = block.value.abs();
            let magnitude = value.abs();
            if old != magnitude {
                for &g in incident {
                    self.groups[g].move_block(index, old, magnitude);
                }
            }
            // Keep the original aggregate orientation until the sweep ends.
            self.blocks[index].value = value;
            self.dirty = true;
            notify_inner(
                observer,
                coefficients,
                *intercept,
                iteration + 1,
                index + 1,
                StepKind::Block { index },
            );
        }
        if fit_intercept {
            let previous = *intercept;
            self.weights
                .update_intercept(&mut self.residual, intercept, iteration)?;
            if *intercept != previous {
                notify_inner(
                    observer,
                    coefficients,
                    *intercept,
                    iteration + 1,
                    self.blocks.len() + 1,
                    StepKind::Intercept,
                );
            }
        }
        Ok(())
    }

    fn sweep_visits(&self) -> (usize, usize) {
        self.visits
    }

    fn labels(&self) -> &[usize] {
        &self.labels
    }

    fn values(&self) -> Vec<f64> {
        self.blocks.iter().map(|block| block.value.abs()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::hybrid::tests::matrix::Matrix;
    use std::convert::Infallible;

    #[test]
    fn a_flipped_block_updates_later_maxima_and_merges_exact_ties() {
        let design = Matrix::from_rows(&[
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0, 1.0],
        ]);
        let matrix = LazyMatrix::from_column_parts(&design, None, None);
        let penalty = GroupLinf::new(4, 0.25, vec![(vec![0, 1, 2], 1.0)]).unwrap();
        let mut state = State::new(4, 4);
        let mut beta = [1.0, -1.0, 2.0, 0.0];
        let response = [-5.0, 5.0, 4.5, 10.0];
        let residual = std::array::from_fn::<_, 4, _>(|j| response[j] - beta[j]);
        state
            .rebuild(&matrix, &beta, &residual, &penalty, 0)
            .unwrap();
        state
            .sweep::<Infallible>(&mut beta, &mut 0.0, false, &penalty, 0)
            .unwrap();
        assert_eq!(beta, [-4.5, 4.5, 4.5, 0.0]);
        assert_eq!(state.residual, [-0.5, 0.5, 0.0, 10.0]);
        assert_eq!(state.sweep_visits(), (3, 2));
        state.prepare_sweep(&matrix, &beta, &penalty, 1).unwrap();
        assert_eq!(state.labels(), &[1, 1, 1, 0]);
        assert_eq!(state.values(), [0.0, 4.5]);
        assert_eq!(state.signs, [-1.0, 1.0, 1.0, 0.0]);
        state
            .sweep::<Infallible>(&mut beta, &mut 0.0, false, &penalty, 1)
            .unwrap();
        assert_eq!(beta, [-4.5, 4.5, 4.5, 0.0]);
        assert_eq!(state.sweep_visits(), (3, 1));
    }

    #[test]
    fn a_zero_curvature_block_moves_to_the_nearest_minimizing_magnitude() {
        let design = Matrix::from_rows(&[&[1.0, 1.0, 1.0], &[2.0, 2.0, 1.0]]);
        let matrix = LazyMatrix::from_column_parts(&design, None, None);
        let penalty = GroupLinf::new(3, 1.0, vec![(vec![0, 1, 2], 1.0)]).unwrap();
        let mut beta = [2.0, -2.0, 0.5];
        let mut state = State::new(2, 3);
        state
            .rebuild(&matrix, &beta, &[0.0; 2], &penalty, 0)
            .unwrap();
        assert_eq!(state.blocks[1].curvature, 0.0);
        state
            .sweep::<Infallible>(&mut beta, &mut 0.0, false, &penalty, 0)
            .unwrap();
        assert_eq!(beta, [0.5, -0.5, 0.5]);
        assert_eq!(state.residual, [0.0; 2]);
    }
}
