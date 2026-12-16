use lazymatrix::{LazyMatrix, RawColumns};

use super::{Partition, cluster::scalar_minimum, quadratic::Weights};
use crate::solver::observer::notify_inner;
use crate::{FitError, GraphFusedLasso, SolverObserver, StepKind, error::finite};

#[derive(Default)]
struct Block {
    members: Vec<usize>,
    column: Vec<f64>,
    value: f64,
    curvature: f64,
}

pub(super) struct State {
    blocks: Vec<Block>,
    owner: Vec<usize>,
    labels: Vec<usize>,
    order: Vec<usize>,
    values: Vec<f64>,
    residual: Vec<f64>,
    weights: Weights,
    zeroed: Vec<bool>,
    knots: Vec<(f64, f64)>,
    neighbors: Vec<usize>,
    visits: (usize, usize),
}

fn root(parent: &mut [usize], mut j: usize) -> usize {
    while parent[j] != j {
        parent[j] = parent[parent[j]];
        j = parent[j];
    }
    j
}

impl State {
    fn summarize(&mut self) {
        self.order.clear();
        self.values.clear();
        for (j, &id) in self.owner.iter().enumerate() {
            if self.blocks[id].members[0] == j {
                self.order.push(id);
                self.values.push(self.blocks[id].value);
            }
        }
        for (label, &id) in self.order.iter().enumerate() {
            for &j in &self.blocks[id].members {
                self.labels[j] = label;
            }
        }
    }
}

impl Partition<GraphFusedLasso> for State {
    fn new(n: usize, p: usize) -> Self {
        Self {
            blocks: (0..p).map(|_| Block::default()).collect(),
            owner: vec![0; p],
            labels: vec![0; p],
            order: Vec::new(),
            values: Vec::new(),
            residual: vec![0.0; n],
            weights: Weights::default(),
            zeroed: vec![false; p],
            knots: Vec::new(),
            neighbors: Vec::new(),
            visits: (0, 0),
        }
    }

    fn set_weights(&mut self, weights: &[f64]) {
        self.weights.set(weights);
    }

    fn set_screened(&mut self, zeroed: &[bool]) {
        self.zeroed.copy_from_slice(zeroed);
    }

    fn reset_residual(&mut self, residual: &[f64]) {
        self.residual.copy_from_slice(residual);
    }

    fn rebuild<M: RawColumns<f64> + lazymatrix::MatrixErrorType>(
        &mut self,
        matrix: &LazyMatrix<M>,
        coefficients: &[f64],
        residual: &[f64],
        penalty: &GraphFusedLasso,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        for (j, (id, block)) in self.owner.iter_mut().zip(&mut self.blocks).enumerate() {
            *id = j;
            block.members.clear();
        }
        for &(i, j, _) in penalty.effective() {
            if coefficients[i] == coefficients[j] {
                let a = root(&mut self.owner, i);
                let b = root(&mut self.owner, j);
                self.owner[a.max(b)] = a.min(b);
            }
        }
        for (j, &value) in coefficients.iter().enumerate() {
            let id = root(&mut self.owner, j);
            self.owner[j] = id;
            let block = &mut self.blocks[id];
            if block.members.is_empty() {
                block.value = value + 0.0;
            }
            block.members.push(j);
        }
        for block in &mut self.blocks {
            if block.members.is_empty() || block.members.iter().any(|&j| self.zeroed[j]) {
                block.column = Vec::new();
                continue;
            }
            block.column.resize(residual.len(), 0.0);
            block.column.fill(0.0);
            for &j in &block.members {
                matrix.column(j).scaled_add_to(1.0, &mut block.column);
            }
            block.curvature = self.weights.curvature(&block.column, iteration)?;
        }
        self.reset_residual(residual);
        self.summarize();
        Ok(())
    }

    fn sweep_observed<E, T: SolverObserver + ?Sized>(
        &mut self,
        coefficients: &mut [f64],
        intercept: &mut f64,
        fit_intercept: bool,
        penalty: &GraphFusedLasso,
        iteration: usize,
        observer: &mut T,
    ) -> Result<(), FitError<E>> {
        self.visits = (0, 0);
        for (visit, &id) in self.order.iter().enumerate() {
            let block = &self.blocks[id];
            if block.members.is_empty() || block.members.iter().any(|&j| self.zeroed[j]) {
                continue;
            }
            self.visits.0 += block.members.len();
            self.visits.1 += 1;
            let linear =
                self.weights
                    .linear(&block.column, &self.residual, block.value, iteration)?;
            self.knots.clear();
            self.neighbors.clear();
            self.knots
                .push((0.0, penalty.l1() * block.members.len() as f64));
            for &j in &block.members {
                for &edge in penalty.incident(j) {
                    let (a, b, weight) = penalty.effective()[edge];
                    let other = self.owner[if a == j { b } else { a }];
                    if other != id {
                        self.knots.push((self.blocks[other].value, weight));
                        self.neighbors.push(other);
                    }
                }
            }
            self.knots.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
            let value = scalar_minimum(
                block.curvature,
                linear,
                block.value,
                &mut self.knots,
                iteration,
            )
            .map_err(|error| FitError::from_component(error, iteration))?
                + 0.0;
            let delta = finite(value - block.value, "moving a graph component", iteration)?;
            if delta == 0.0 {
                continue;
            }
            self.weights
                .subtract(&block.column, &mut self.residual, delta, iteration)?;
            for &j in &block.members {
                coefficients[j] = value;
            }
            let mut moving = std::mem::take(&mut self.blocks[id]);
            moving.value = value;
            let mut merged = false;
            for &other in &self.neighbors {
                let block = &mut self.blocks[other];
                if block.value == value && !block.members.is_empty() {
                    for &j in &block.members {
                        self.owner[j] = id;
                    }
                    moving.members.append(&mut block.members);
                    for (left, &right) in moving.column.iter_mut().zip(&block.column) {
                        *left += right;
                    }
                    block.column = Vec::new();
                    merged = true;
                }
            }
            if merged {
                moving.members.sort_unstable();
                if moving.members.iter().any(|&j| self.zeroed[j]) {
                    moving.column = Vec::new();
                } else {
                    moving.curvature = self.weights.curvature(&moving.column, iteration)?;
                }
            }
            self.blocks[id] = moving;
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
            self.weights
                .update_intercept(&mut self.residual, intercept, iteration)?;
            if previous != *intercept {
                notify_inner(
                    observer,
                    coefficients,
                    *intercept,
                    iteration + 1,
                    self.order.len() + 1,
                    StepKind::Intercept,
                );
            }
        }
        self.summarize();
        Ok(())
    }

    fn sweep_visits(&self) -> (usize, usize) {
        self.visits
    }
    fn labels(&self) -> &[usize] {
        &self.labels
    }
    fn values(&self) -> Vec<f64> {
        self.values.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::solver::hybrid::tests::matrix::Matrix;

    #[test]
    fn sweeps_merge_ties_and_rebuild_can_split_them() {
        let design = Matrix::from_rows(&[&[1.0, 0.0, 0.0], &[0.0, 1.0, 0.0], &[0.0, 0.0, 1.0]]);
        let matrix = LazyMatrix::from_column_parts(&design, None, None);
        let penalty =
            GraphFusedLasso::new(3, 0.0, 1.0, vec![(0, 1, 0.5), (0, 2, 0.5), (1, 2, 0.5)]).unwrap();
        let mut state = State::new(3, 3);
        let mut beta = [0.0, 1.0, 1.0];
        state
            .rebuild(&matrix, &beta, &[1.0, 0.0, 0.0], &penalty, 0)
            .unwrap();
        assert_eq!(state.labels(), &[0, 1, 1]);
        state
            .sweep::<std::convert::Infallible>(&mut beta, &mut 0.0, false, &penalty, 0)
            .unwrap();
        assert_eq!(state.labels(), &[0, 0, 0]);
        assert_eq!(state.sweep_visits(), (1, 1));
        assert_eq!(beta, [1.0; 3]);
        assert_eq!(state.residual, [0.0; 3]);
        assert_eq!(state.blocks[state.owner[0]].curvature, 1.0);

        state
            .rebuild(&matrix, &[0.0, 2.0, 2.0], &[1.0, -1.0, -1.0], &penalty, 1)
            .unwrap();
        assert_eq!(state.labels(), &[0, 1, 1]);
        assert_eq!(state.values(), [0.0, 2.0]);
    }

    #[test]
    fn frozen_components_keep_labels_without_allocating_columns() {
        let design = Matrix::from_rows(&[&[1.0, 2.0, 3.0, 4.0]]);
        let matrix = LazyMatrix::from_column_parts(&design, None, None);
        let penalty = GraphFusedLasso::new(4, 0.0, 1.0, vec![(0, 1, 0.5)]).unwrap();
        let mut state = State::new(1, 4);
        state.set_screened(&[false, true, true, false]);
        state
            .rebuild(&matrix, &[0.0; 4], &[0.0], &penalty, 0)
            .unwrap();
        assert_eq!(state.labels(), &[0, 0, 1, 2]);
        for j in [0, 1, 2] {
            assert_eq!(state.blocks[state.owner[j]].column.capacity(), 0);
        }
        assert_eq!(state.blocks[state.owner[3]].column, [4.0]);
    }

    #[test]
    fn merging_into_a_frozen_component_releases_the_aggregate() {
        let design = Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 1.0]]);
        let matrix = LazyMatrix::from_column_parts(&design, None, None);
        let penalty = GraphFusedLasso::new(2, 0.0, 1.0, vec![(0, 1, 1.0)]).unwrap();
        let mut state = State::new(2, 2);
        state.set_screened(&[false, true]);
        let mut beta = [1.0, 0.0];
        let residual = [-1.0, 0.0];
        state
            .rebuild(&matrix, &beta, &residual, &penalty, 0)
            .unwrap();
        state
            .sweep::<std::convert::Infallible>(&mut beta, &mut 0.0, false, &penalty, 0)
            .unwrap();
        assert_eq!(beta, [0.0, 0.0]);
        assert_eq!(state.labels(), &[0, 0]);
        assert_eq!(state.blocks[state.owner[0]].column.capacity(), 0);

        state.set_screened(&[false, false]);
        state
            .rebuild(&matrix, &beta, &[0.0; 2], &penalty, 1)
            .unwrap();
        assert_eq!(state.blocks[state.owner[0]].column, [1.0, 1.0]);
    }

    #[test]
    fn zero_curvature_uses_the_penalty_minimizer() {
        let design = Matrix::from_rows(&[&[1.0, -1.0]]);
        let matrix = LazyMatrix::from_column_parts(&design, None, None);
        let penalty = GraphFusedLasso::new(2, 0.5, 1.0, vec![(0, 1, 1.0)]).unwrap();
        let mut state = State::new(1, 2);
        let mut beta = [1.0, 1.0];
        state.rebuild(&matrix, &beta, &[2.0], &penalty, 0).unwrap();
        state
            .sweep::<std::convert::Infallible>(&mut beta, &mut 0.0, false, &penalty, 0)
            .unwrap();
        assert_eq!(beta, [0.0; 2]);
        assert_eq!(state.residual, [2.0]);
    }
}
