//! Strong candidates and reusable storage for checks on their union with the working set.

use super::working_set::{WorkingSetPolicy, Workspace as WorkingSet};
use crate::{Penalty, path::PathPoint};

#[derive(Default)]
pub(super) struct StrongSet {
    candidates: Vec<usize>,
    pub(super) active: Vec<usize>,
    pub(super) zeroed: Vec<bool>,
}

impl StrongSet {
    pub(super) fn begin<P: Penalty + ?Sized>(
        &mut self,
        point: &PathPoint<'_, P>,
        policy: WorkingSetPolicy,
        gradient: &[f64],
    ) {
        self.candidates.clear();
        if policy == WorkingSetPolicy::EverActive {
            if let (Some(rule), Some(previous)) = (
                point.penalty.strong_rule(),
                point.previous.and_then(Penalty::strong_rule),
            ) {
                rule.candidates(previous, gradient, &mut self.candidates);
            }
        }
    }

    pub(super) fn first_eligible(&self, screened: &[bool]) -> Option<usize> {
        self.candidates
            .iter()
            .copied()
            .find(|&j| !screened.get(j).copied().unwrap_or(false))
    }

    pub(super) fn prepare_additions(
        &mut self,
        working: &WorkingSet,
        screened: &[bool],
        eligible: usize,
    ) -> bool {
        self.active.clear();
        self.active.extend(
            self.candidates
                .iter()
                .copied()
                .filter(|&j| !screened.get(j).copied().unwrap_or(false) && !working.selected[j]),
        );
        // Skip the preliminary check when it cannot add features or would
        // cover every remaining feature.
        !self.active.is_empty() && self.active.len() + working.active.len() < eligible
    }

    pub(super) fn prepare_check(
        &mut self,
        working: &WorkingSet,
        screened: &[bool],
        eligible: usize,
    ) -> bool {
        if !self.prepare_additions(working, screened, eligible) {
            return false;
        }

        self.active.extend_from_slice(&working.active);
        self.active.sort_unstable();
        self.zeroed.resize(working.selected.len(), true);
        self.zeroed.fill(true);
        for &j in &self.active {
            self.zeroed[j] = false;
        }
        true
    }
}
