//! Coordinate sweeps over components joined at hyperedge extrema.

use lazymatrix::{LazyMatrix, MatrixErrorType, RawColumns};
use std::{cmp::Ordering, collections::BTreeSet};

use super::{
    Partition,
    cluster::{Block, scalar_minimum_with_jumps},
    quadratic::Weights,
};
use crate::error::finite;
use crate::penalty::fusion::root;
use crate::solver::observer::notify_inner;
use crate::{FitError, HypergraphTotalVariation, SolverObserver, StepKind};

struct BlockLevel {
    value: f64,
    block: usize,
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

#[derive(Default)]
struct Boundary {
    levels: BTreeSet<BlockLevel>,
    mass: f64,
}

impl Boundary {
    fn outside(&self, block: usize) -> (f64, f64) {
        let mut levels = self.levels.iter();
        // Each end skips at most the single entry for the moving block.
        let lo = levels
            .clone()
            .find(|level| level.block != block)
            .unwrap()
            .value;
        let hi = levels.rfind(|level| level.block != block).unwrap().value;
        (lo, hi)
    }

    fn move_block(&mut self, block: usize, old: f64, value: f64) {
        let removed = self.levels.remove(&BlockLevel { value: old, block });
        debug_assert!(removed);
        self.levels.insert(BlockLevel { value, block });
    }
}

pub(super) struct State {
    blocks: Vec<Block>,
    labels: Vec<usize>,
    next_labels: Vec<usize>,
    parent: Vec<usize>,
    boundaries: Vec<Boundary>,
    incidence: Vec<Vec<usize>>,
    residual: Vec<f64>,
    weights: Weights,
    zeroed: Vec<bool>,
    jumps: Vec<(f64, f64)>,
    dirty: bool,
    visits: (usize, usize),
}

impl State {
    fn label_extrema(&mut self, coefficients: &[f64], penalty: &HypergraphTotalVariation) -> usize {
        for (j, parent) in self.parent.iter_mut().enumerate() {
            *parent = j;
        }
        for (members, _) in penalty.effective() {
            let mut min = members[0];
            let mut max = min;
            for &j in &members[1..] {
                if coefficients[j] < coefficients[min] {
                    min = j;
                }
                if coefficients[j] > coefficients[max] {
                    max = j;
                }
            }
            for &j in members {
                let representative = if coefficients[j] == coefficients[min] {
                    min
                } else if coefficients[j] == coefficients[max] {
                    max
                } else {
                    continue;
                };
                let a = root(&mut self.parent, representative);
                let b = root(&mut self.parent, j);
                self.parent[a.max(b)] = a.min(b);
            }
        }
        let mut count = 0;
        for j in 0..coefficients.len() {
            let first = root(&mut self.parent, j);
            self.next_labels[j] = if first == j {
                count += 1;
                count - 1
            } else {
                self.next_labels[first]
            };
        }
        count
    }

    fn rebuild_partition<M: RawColumns<f64> + MatrixErrorType>(
        &mut self,
        matrix: &LazyMatrix<M>,
        coefficients: &[f64],
        penalty: &HypergraphTotalVariation,
        force: bool,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        let count = self.label_extrema(coefficients, penalty);
        self.dirty = false;
        if !force && self.labels == self.next_labels {
            return Ok(());
        }
        std::mem::swap(&mut self.labels, &mut self.next_labels);
        self.blocks.resize_with(count, Block::default);
        for block in &mut self.blocks {
            block.members.clear();
        }
        for (j, &label) in self.labels.iter().enumerate() {
            self.blocks[label].members.push(j);
        }
        for block in &mut self.blocks {
            block.value = coefficients[block.members[0]] + 0.0;
            if block.members.iter().any(|&j| self.zeroed[j]) {
                block.column = Vec::new();
                continue;
            }
            block.column.resize(self.residual.len(), 0.0);
            block.column.fill(0.0);
            for &j in &block.members {
                matrix.column(j).scaled_add_to(1.0, &mut block.column);
            }
            block.curvature = self.weights.curvature(&block.column, iteration)?;
        }

        self.incidence.resize_with(count, Vec::new);
        self.incidence.iter_mut().for_each(Vec::clear);
        let edges = penalty.effective();
        self.boundaries.resize_with(edges.len(), Boundary::default);
        for (edge, ((members, mass), boundary)) in edges.zip(&mut self.boundaries).enumerate() {
            boundary.mass = mass;
            boundary.levels.clear();
            let first = self.labels[members[0]];
            if members.iter().all(|&j| self.labels[j] == first) {
                continue;
            }
            boundary.levels.extend(members.iter().map(|&j| {
                let block = self.labels[j];
                BlockLevel {
                    value: self.blocks[block].value,
                    block,
                }
            }));
            for level in &boundary.levels {
                self.incidence[level.block].push(edge);
            }
        }
        Ok(())
    }
}

impl Partition<HypergraphTotalVariation> for State {
    fn new(n: usize, p: usize) -> Self {
        Self {
            blocks: Vec::new(),
            labels: vec![usize::MAX; p],
            next_labels: vec![usize::MAX; p],
            parent: vec![0; p],
            boundaries: Vec::new(),
            incidence: Vec::new(),
            residual: vec![0.0; n],
            weights: Weights::default(),
            zeroed: vec![false; p],
            jumps: Vec::new(),
            dirty: false,
            visits: (0, 0),
        }
    }

    fn set_weights(&mut self, weights: &[f64]) {
        self.weights.set(weights);
    }

    fn set_screened(&mut self, zeroed: &[bool]) {
        self.zeroed.copy_from_slice(zeroed);
    }

    fn rebuild<M: RawColumns<f64> + MatrixErrorType>(
        &mut self,
        matrix: &LazyMatrix<M>,
        coefficients: &[f64],
        residual: &[f64],
        penalty: &HypergraphTotalVariation,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        self.residual.copy_from_slice(residual);
        self.rebuild_partition(matrix, coefficients, penalty, true, iteration)
    }

    fn prepare_sweep<M: RawColumns<f64> + MatrixErrorType>(
        &mut self,
        matrix: &LazyMatrix<M>,
        coefficients: &[f64],
        penalty: &HypergraphTotalVariation,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        if self.dirty {
            self.rebuild_partition(matrix, coefficients, penalty, false, iteration)?;
        }
        Ok(())
    }

    fn sweep_observed<E, T: SolverObserver + ?Sized>(
        &mut self,
        coefficients: &mut [f64],
        intercept: &mut f64,
        fit_intercept: bool,
        penalty: &HypergraphTotalVariation,
        iteration: usize,
        observer: &mut T,
    ) -> Result<(), FitError<E>> {
        self.visits = (0, 0);
        // Membership stays fixed during a sweep. Every restriction uses the
        // latest levels of the other blocks, including the fixed zeros.
        for (k, incident) in self.incidence.iter().enumerate() {
            let block = &self.blocks[k];
            if block.members.iter().any(|&j| self.zeroed[j]) {
                continue;
            }
            self.visits.0 += block.members.len();
            self.visits.1 += 1;
            let linear =
                self.weights
                    .linear(&block.column, &self.residual, block.value, iteration)?;
            let l1 = finite(
                penalty.l1() * block.members.len() as f64,
                "forming the hypergraph block L1 weight",
                iteration,
            )?;
            self.jumps.clear();
            if l1 > 0.0 {
                self.jumps.extend([(0.0, l1), (0.0, l1)]);
            }
            for &edge in incident {
                let boundary = &self.boundaries[edge];
                let (lo, hi) = boundary.outside(k);
                self.jumps
                    .extend([(lo, boundary.mass), (hi, boundary.mass)]);
            }
            let value = scalar_minimum_with_jumps(
                block.curvature,
                linear,
                block.value,
                &mut self.jumps,
                iteration,
            )
            .map_err(|error| FitError::from_component(error, iteration))?
                + 0.0;
            let delta = finite(value - block.value, "moving a hypergraph block", iteration)?;
            if delta == 0.0 {
                continue;
            }
            self.weights
                .subtract(&block.column, &mut self.residual, delta, iteration)?;
            for &j in &block.members {
                coefficients[j] = value;
            }
            for &edge in incident {
                self.boundaries[edge].move_block(k, block.value, value);
            }
            self.blocks[k].value = value;
            self.dirty = true;
            notify_inner(
                observer,
                coefficients,
                *intercept,
                iteration + 1,
                k + 1,
                StepKind::Block { index: k },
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
        self.blocks.iter().map(|block| block.value).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::hybrid::tests::matrix::Matrix;

    #[test]
    fn cached_extrema_follow_moves_and_exclude_only_the_moving_block() {
        let mut edge = Boundary {
            levels: [(0.0, 0), (0.0, 1), (1.0, 2), (2.0, 3)]
                .into_iter()
                .map(|(value, block)| BlockLevel { value, block })
                .collect(),
            mass: 1.0,
        };
        assert_eq!(edge.outside(0), (0.0, 2.0));
        assert_eq!(edge.outside(3), (0.0, 1.0));
        edge.move_block(0, 0.0, 3.0);
        edge.move_block(1, 0.0, 1.0);
        assert_eq!(edge.outside(0), (1.0, 2.0));
        assert_eq!(edge.outside(2), (1.0, 3.0));
        edge.move_block(0, 3.0, 1.0);
        assert_eq!(edge.outside(3), (1.0, 1.0));
    }

    #[test]
    fn refreshing_after_a_crossing_unlinks_former_extrema() {
        let design = Matrix::from_rows(&[
            &[1.0, 0.0, 0.0, 0.0],
            &[0.0, 1.0, 0.0, 0.0],
            &[0.0, 0.0, 1.0, 0.0],
            &[0.0, 0.0, 0.0, 1.0],
        ]);
        let matrix = LazyMatrix::from_column_parts(&design, None, None);
        let penalty =
            HypergraphTotalVariation::new(4, 0.0, 1.0, vec![(vec![0, 1, 2, 3], 0.25)]).unwrap();
        let mut state = State::new(4, 4);
        let mut beta = [0.0, 1.0, 1.0, 0.5];
        let response = [-1.0, 1.0, 2.0, 3.0];
        let residual = std::array::from_fn::<_, 4, _>(|j| response[j] - beta[j]);
        state
            .rebuild(&matrix, &beta, &residual, &penalty, 0)
            .unwrap();
        assert_eq!(state.labels(), &[0, 1, 1, 2]);
        state
            .sweep::<std::convert::Infallible>(&mut beta, &mut 0.0, false, &penalty, 0)
            .unwrap();
        assert_eq!(beta, [0.0, 1.0, 1.0, 2.0]);
        assert_eq!(state.labels(), &[0, 1, 1, 2]);
        state.prepare_sweep(&matrix, &beta, &penalty, 1).unwrap();
        assert_eq!(state.labels(), &[0, 1, 2, 3]);
        state
            .sweep::<std::convert::Infallible>(&mut beta, &mut 0.0, false, &penalty, 1)
            .unwrap();
        assert_eq!(beta, [0.0, 1.0, 2.0, 2.0]);
        assert_eq!(
            state.residual,
            std::array::from_fn::<_, 4, _>(|j| response[j] - beta[j])
        );
        state.prepare_sweep(&matrix, &beta, &penalty, 2).unwrap();
        assert_eq!(state.labels(), &[0, 1, 2, 2]);
    }

    #[test]
    fn fixed_components_store_labels_without_dense_aggregates() {
        let design = Matrix::from_rows(&[&[1.0, 2.0, 3.0, 4.0]]);
        let matrix = LazyMatrix::from_column_parts(&design, None, None);
        let penalty =
            HypergraphTotalVariation::new(4, 0.0, 1.0, vec![(vec![0, 1, 2], 0.25)]).unwrap();
        let mut state = State::new(1, 4);
        state.set_screened(&[false, false, true, false]);
        state
            .rebuild(&matrix, &[0.0; 4], &[0.0], &penalty, 0)
            .unwrap();
        assert_eq!(state.labels(), &[0, 0, 0, 1]);
        assert_eq!(state.blocks[0].column.capacity(), 0);
        assert_eq!(state.blocks[1].column, [4.0]);
    }

    #[test]
    fn sweeps_with_large_total_slopes_reach_the_minimizing_knot() {
        let design = Matrix::from_rows(&[&[1.0, 0.0, 0.0]]);
        let matrix = LazyMatrix::from_column_parts(&design, None, None);
        let penalty =
            HypergraphTotalVariation::new(3, 0.0, 1.0, vec![(vec![0, 1, 2], 1e308); 2]).unwrap();
        let mut state = State::new(1, 3);
        let mut beta = [-0.4, 0.4, 0.4];
        state.rebuild(&matrix, &beta, &[0.4], &penalty, 0).unwrap();
        state
            .sweep::<std::convert::Infallible>(&mut beta, &mut 0.0, false, &penalty, 0)
            .unwrap();
        assert_eq!(beta, [0.4; 3]);
        assert_eq!(state.residual, [-0.4]);
    }

    #[test]
    fn slope_sign_is_preserved_when_its_magnitude_underflows() {
        let weight = f64::from_bits(1);
        let result =
            scalar_minimum_with_jumps(weight, 0.0, 0.0, &mut [(0.875, weight), (2.0, weight)], 0)
                .unwrap();
        assert_eq!(result, 0.875);
    }

    #[test]
    fn full_jumps_preserve_subnormal_weights_in_flat_minima() {
        let weight = f64::from_bits(1);
        for (current, expected) in [(0.0, 1.0), (1.5, 1.5), (3.0, 2.0)] {
            let result = scalar_minimum_with_jumps(
                0.0,
                0.0,
                current,
                &mut [(1.0, weight), (2.0, weight)],
                0,
            )
            .unwrap();
            assert_eq!(result, expected);
        }
    }
}
