/// Penalty settings for an optional sequential strong rule.
///
/// The rule proposes candidates from the gradient at the preceding converged
/// point. Final optimality checks cover the complete penalty.
#[derive(Clone, Copy, Debug)]
pub enum StrongRule<'a> {
    /// Lasso or elastic net with a positive L1 component and fixed mixing.
    L1 {
        /// Strength of the L1 component.
        strength: f64,
        /// Elastic-net mixing parameter. Lasso uses one.
        mixing: f64,
    },
    /// SLOPE with one weight per coefficient rank.
    Slope(&'a [f64]),
}

impl StrongRule<'_> {
    pub(crate) fn candidates(self, previous: Self, gradient: &[f64], output: &mut Vec<usize>) {
        output.clear();
        match (self, previous) {
            (
                Self::L1 { strength, mixing },
                Self::L1 {
                    strength: old,
                    mixing: old_mixing,
                },
            ) if mixing == old_mixing && old > strength && old - strength < strength => {
                let cutoff = strength - (old - strength);
                let mut largest = 0.0;
                let mut seed = 0;
                for (j, g) in gradient.iter().enumerate() {
                    let magnitude = g.abs();
                    if magnitude >= cutoff {
                        if magnitude > largest {
                            seed = output.len();
                            largest = magnitude;
                        }
                        output.push(j);
                    }
                }
                if output.len() == gradient.len() {
                    output.clear();
                } else if !output.is_empty() {
                    output.swap(0, seed);
                }
            }
            (Self::Slope(weights), Self::Slope(previous)) => {
                slope_candidates(weights, previous, gradient, output);
            }
            _ => {}
        }
    }
}

fn slope_candidates(weights: &[f64], previous: &[f64], gradient: &[f64], output: &mut Vec<usize>) {
    if weights.first().is_none_or(|&weight| weight == 0.0)
        || weights.len() != gradient.len()
        || previous.len() != weights.len()
        || previous == weights
        || previous.iter().zip(weights).any(|(&old, &new)| new > old)
        || previous
            .iter()
            .zip(weights)
            .all(|(&old, &new)| old - new >= new)
    {
        return;
    }

    output.extend(0..gradient.len());
    output.sort_unstable_by(|&a, &b| {
        gradient[b]
            .abs()
            .total_cmp(&gradient[a].abs())
            .then(a.cmp(&b))
    });
    // The SLOPE prefix rule uses the effective rank weights 2 * new - old.
    let (mut sum, mut end) = (0.0, 0);
    for (rank, (&j, (&old, &new))) in output.iter().zip(previous.iter().zip(weights)).enumerate() {
        sum += (gradient[j].abs() - new) + (old - new);
        if !sum.is_finite() {
            output.clear();
            return;
        }
        if sum >= 0.0 {
            end = rank + 1;
            sum = 0.0;
        }
    }
    output.truncate(if end == gradient.len() { 0 } else { end });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_admits_complete_prefix_groups() {
        let previous = [3.0, 2.4, 1.8, 1.5, 1.2];
        let weights = [2.5, 2.0, 1.5, 1.3, 1.0];
        let gradient = [0.45, -1.45, 2.4, 0.3, -1.55];
        let mut candidates = Vec::new();
        StrongRule::Slope(&weights).candidates(
            StrongRule::Slope(&previous),
            &gradient,
            &mut candidates,
        );
        assert_eq!(candidates, [2, 4, 1]);
        StrongRule::Slope(&previous).candidates(
            StrongRule::Slope(&weights),
            &gradient,
            &mut candidates,
        );
        assert!(candidates.is_empty());
    }

    #[test]
    fn lasso_and_elastic_net_use_a_positive_cutoff_and_fixed_mixing() {
        let mut candidates = Vec::new();
        let rule = |strength, mixing| StrongRule::L1 { strength, mixing };
        let gradient = [1.0, -2.0, 1.5];
        rule(1.8, 0.5).candidates(rule(2.5, 0.5), &gradient, &mut candidates);
        assert_eq!(candidates, [1, 2]);
        rule(1.2, 0.5).candidates(rule(2.5, 0.5), &gradient, &mut candidates);
        assert!(candidates.is_empty());
        rule(1.8, 0.5).candidates(rule(2.5, 0.4), &gradient, &mut candidates);
        assert!(candidates.is_empty());
    }
}
