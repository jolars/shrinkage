//! Weighted group infinity norms on possibly overlapping groups.

use std::cell::RefCell;

use crate::error::{finite, invalid};
use crate::sum::CompensatedSum;
use crate::{FitError, GapSafePenalty, Penalty, ProximalPenalty};

use super::fusion::{Flow, checked_mass, coverage_feasible, threshold, validate_errors};

/// Weighted sum of maximum coefficient magnitudes over groups that may overlap.
///
/// Each group contributes `strength * weight * max(abs(beta[j]))` over its
/// members. The penalty uses optimization-scale coefficients. The intercept
/// is free.
///
/// Supports proximal gradient and typed Gaussian and binomial
/// [`crate::HybridCoordinateDescent`] fits, including explicit penalty grids.
///
/// ```
/// use shrinkage::{GroupLinf, Penalty};
/// let penalty = GroupLinf::new(4, 0.5, vec![(vec![0, 1], 2.0), (vec![1, 2], 1.0)])?;
/// assert_eq!(penalty.value(&[1.0, -2.0, 3.0, 4.0])?, 3.5);
/// # Ok::<(), shrinkage::FitError>(())
/// ```
#[derive(Clone, Debug)]
pub struct GroupLinf {
    nfeatures: usize,
    strength: f64,
    groups: Vec<(Vec<usize>, f64)>,
    effective: Vec<(usize, f64)>,
    covered: Vec<bool>,
    singleton_bounds: Vec<f64>,
    proximal: RefCell<threshold::Workspace>,
    dual_flow: RefCell<Flow<u128>>,
}

impl GroupLinf {
    /// Build a penalty on exactly `nfeatures` indexed coefficients.
    ///
    /// Members are sorted and deduplicated. Repeated groups add, zero weights
    /// contribute zero, and coefficients outside the positive-weight groups
    /// are unpenalized.
    ///
    /// # Errors
    /// Reject empty groups, out-of-range members, invalid strengths or
    /// weights, and unrepresentable positive effective weights.
    pub fn new(
        nfeatures: usize,
        strength: f64,
        mut groups: Vec<(Vec<usize>, f64)>,
    ) -> Result<Self, FitError> {
        if !strength.is_finite() || strength < 0.0 {
            return Err(invalid("group strength must be finite and nonnegative"));
        }
        let mut effective = Vec::new();
        let mut covered = vec![false; nfeatures];
        let mut singleton_bounds = vec![0.0_f64; nfeatures];
        for (index, (members, weight)) in groups.iter_mut().enumerate() {
            if members.is_empty()
                || members.iter().any(|&j| j >= nfeatures)
                || !weight.is_finite()
                || *weight < 0.0
            {
                return Err(invalid(format!("invalid infinity group {index}")));
            }
            members.sort_unstable();
            members.dedup();
            let mass = checked_mass(strength, *weight)?;
            if mass == 0.0 {
                continue;
            }
            effective.push((index, mass));
            for &j in members.iter() {
                covered[j] = true;
            }
            if let [j] = members[..] {
                let previous = singleton_bounds[j];
                // Round the accumulated lower bound downward, including
                // when the sum of singleton weights exceeds binary64.
                let lower = f64::from_bits((previous + mass).to_bits() - 1);
                singleton_bounds[j] = lower.max(previous).max(mass);
            }
        }
        Ok(Self {
            nfeatures,
            strength,
            groups,
            effective,
            covered,
            singleton_bounds,
            proximal: RefCell::default(),
            dual_flow: RefCell::new(Flow::new()),
        })
    }

    /// Configured number of features.
    pub fn nfeatures(&self) -> usize {
        self.nfeatures
    }

    /// Configured multiplier of the group weights.
    pub fn strength(&self) -> f64 {
        self.strength
    }

    /// Groups in caller order, with sorted unique members and original weights.
    pub fn groups(&self) -> &[(Vec<usize>, f64)] {
        &self.groups
    }

    pub(crate) fn effective(&self) -> impl ExactSizeIterator<Item = (&[usize], f64)> + '_ {
        self.effective
            .iter()
            .map(|&(group, mass)| (self.groups[group].0.as_slice(), mass))
    }

    fn prox_impl(
        &self,
        input: &[f64],
        zeroed: &[bool],
        step: f64,
        output: &mut [f64],
    ) -> Result<(), FitError> {
        self.validate_input(input)?;
        if output.len() != input.len() {
            return Err(invalid("group infinity proximal dimensions must match"));
        }
        if !step.is_finite() || step <= 0.0 {
            return Err(invalid("proximal step must be finite and positive"));
        }
        if self.effective.is_empty() {
            output.copy_from_slice(input);
            for (value, &fixed) in output.iter_mut().zip(zeroed) {
                if fixed {
                    *value = 0.0;
                }
            }
            return Ok(());
        }
        self.proximal.borrow_mut().prox(
            input,
            zeroed,
            step,
            threshold::Form::MaxMagnitude,
            self.effective(),
            output,
        )
    }

    pub(crate) fn covers_gradient(&self, gradient: &[f64]) -> bool {
        self.covered
            .iter()
            .zip(gradient)
            .all(|(&covered, &g)| covered || g == 0.0)
    }

    fn has_uncovered_demand(&self, correlations: &[f64], errors: &[f64]) -> bool {
        self.covered.iter().zip(correlations).zip(errors).any(
            |((&covered, &correlation), &error)| !covered && (correlation != 0.0 || error != 0.0),
        )
    }
}

impl Penalty for GroupLinf {
    type Error = FitError;

    fn validate_input(&self, beta: &[f64]) -> Result<(), FitError> {
        if beta.len() != self.nfeatures || beta.iter().any(|value| !value.is_finite()) {
            return Err(invalid(
                "expected a finite vector matching the infinity group feature count",
            ));
        }
        Ok(())
    }

    fn value(&self, beta: &[f64]) -> Result<f64, FitError> {
        self.validate_input(beta)?;
        let mut sum = CompensatedSum::default();
        for (members, mass) in self.effective() {
            let maximum = members.iter().map(|&j| beta[j].abs()).fold(0.0, f64::max);
            sum.add(mass * maximum);
        }
        Ok(finite(
            sum.total(),
            "computing the group infinity penalty",
            0,
        )?)
    }
}

impl ProximalPenalty for GroupLinf {
    fn fixed_zero(&self) -> Option<&dyn crate::FixedZeroPenalty> {
        Some(self)
    }

    fn gap_safe(&self) -> Option<&dyn GapSafePenalty> {
        Some(self)
    }

    fn prox(&self, input: &[f64], step: f64, output: &mut [f64]) -> Result<(), FitError> {
        self.prox_impl(input, &[], step, output)
    }
}

impl GapSafePenalty for GroupLinf {
    fn has_sparsity(&self) -> bool {
        !self.effective.is_empty()
    }

    fn dual_feasible(&self, correlations: &[f64], errors: &[f64]) -> Result<bool, FitError> {
        self.validate_input(correlations)?;
        validate_errors(self.nfeatures, errors)?;
        Ok(!self.has_uncovered_demand(correlations, errors)
            && coverage_feasible(
                correlations,
                errors,
                self.effective(),
                &mut self.dual_flow.borrow_mut(),
            ))
    }

    fn dual_scaling(&self, correlations: &[f64], errors: &[f64]) -> Result<Option<f64>, FitError> {
        self.validate_input(correlations)?;
        validate_errors(self.nfeatures, errors)?;
        // Scaling by a finite factor cannot make an uncovered demand zero.
        Ok((self.has_uncovered_demand(correlations, errors)
            || errors.iter().any(|error| !error.is_finite()))
        .then_some(f64::INFINITY))
    }

    fn screen_zeros(
        &self,
        correlations: &[f64],
        errors: &[f64],
        zeroed: &mut [bool],
    ) -> Result<(), FitError> {
        self.validate_input(correlations)?;
        validate_errors(self.nfeatures, errors)?;
        if zeroed.len() != self.nfeatures {
            return Err(invalid("group infinity zero mask length must match"));
        }
        for (((zero, &correlation), &error), &singleton) in zeroed
            .iter_mut()
            .zip(correlations)
            .zip(errors)
            .zip(&self.singleton_bounds)
        {
            // At a nonzero coefficient, incident groups can only increase
            // the absolute correlation required by the singleton terms.
            *zero |= correlation.abs() + error < singleton;
        }
        Ok(())
    }
}

impl crate::FixedZeroPenalty for GroupLinf {
    fn prox_zeroed(
        &self,
        input: &[f64],
        zeroed: &[bool],
        step: f64,
        output: &mut [f64],
    ) -> Result<(), FitError> {
        if zeroed.len() != self.nfeatures {
            return Err(invalid("group infinity zero mask length must match"));
        }
        self.prox_impl(input, zeroed, step, output)
    }
}
