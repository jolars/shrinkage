//! Sequential SLOPE candidates for a warm regularization path.

use super::WorkingSet;
use crate::screening::ScreeningWorkspace;

#[derive(Default)]
pub(super) struct StrongSet {
    previous_weights: Vec<f64>,
    candidates: Vec<usize>,
    pub(super) active: Vec<usize>,
    pub(super) zeroed: Vec<bool>,
}

impl StrongSet {
    pub(super) fn begin(&mut self, weights: &[f64], gradient: &[f64]) {
        self.candidates.clear();
        let previous = &self.previous_weights;
        if weights.first().is_none_or(|&weight| weight == 0.0)
            || previous.len() != weights.len()
            || previous.as_slice() == weights
            || previous.iter().zip(weights).any(|(&old, &new)| new > old)
            || previous
                .iter()
                .zip(weights)
                .all(|(&old, &new)| old - new >= new)
        {
            return;
        }

        self.candidates.extend(0..gradient.len());
        self.candidates.sort_unstable_by(|&a, &b| {
            gradient[b]
                .abs()
                .total_cmp(&gradient[a].abs())
                .then(a.cmp(&b))
        });
        // Larsson, Bogdan, and Wallin's prefix rule with the preceding
        // gradient and effective rank weights 2 * new - old.
        let (mut sum, mut end) = (0.0, 0);
        for (rank, (&j, (&old, &new))) in self
            .candidates
            .iter()
            .zip(previous.iter().zip(weights))
            .enumerate()
        {
            sum += (gradient[j].abs() - new) + (old - new);
            if !sum.is_finite() {
                self.candidates.clear();
                return;
            }
            if sum >= 0.0 {
                end = rank + 1;
                sum = 0.0;
            }
        }
        self.candidates
            .truncate(if end == gradient.len() { 0 } else { end });
    }

    pub(super) fn remember(&mut self, weights: &[f64], converged: bool) {
        self.previous_weights.clear();
        if converged {
            self.previous_weights.extend_from_slice(weights);
        }
    }

    pub(super) fn first_eligible(&self, screened: &[bool]) -> Option<usize> {
        self.candidates.iter().copied().find(|&j| !screened[j])
    }

    pub(super) fn prepare_check(
        &mut self,
        working: &WorkingSet,
        screening: &ScreeningWorkspace,
    ) -> bool {
        self.active.clear();
        self.active.extend(
            self.candidates
                .iter()
                .copied()
                .filter(|&j| !screening.zeroed[j] && !working.selected[j]),
        );
        // Skip the preliminary check when it cannot add features or would
        // cover every remaining feature.
        if self.active.is_empty()
            || self.active.len() + working.active.len() == screening.active.len()
        {
            return false;
        }

        self.active.extend_from_slice(&working.active);
        self.active.sort_unstable();
        self.zeroed.resize(screening.zeroed.len(), true);
        self.zeroed.fill(true);
        for &j in &self.active {
            self.zeroed[j] = false;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sequential_rule_admits_complete_prefix_groups() {
        let mut strong = StrongSet::default();
        let previous = [3.0, 2.4, 1.8, 1.5, 1.2];
        let weights = [2.5, 2.0, 1.5, 1.3, 1.0];
        let gradient = [0.45, -1.45, 2.4, 0.3, -1.55];
        strong.remember(&previous, true);
        strong.begin(&weights, &gradient);
        assert_eq!(strong.candidates, [2, 4, 1]);
        assert_eq!(
            strong.first_eligible(&[false, false, true, false, false]),
            Some(4)
        );

        strong.begin(&previous, &gradient);
        assert!(strong.candidates.is_empty());
        strong.begin(&[0.5; 5], &gradient);
        assert!(strong.candidates.is_empty());
        strong.remember(&previous, false);
        strong.begin(&weights, &gradient);
        assert!(strong.candidates.is_empty());
    }
}
