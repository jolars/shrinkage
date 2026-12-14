//! Weighted ranges over sets of coefficients.

use std::cell::RefCell;

use crate::error::{finite, invalid};
use crate::sum::CompensatedSum;
use crate::{FitError, GapSafePenalty, Penalty, ProximalPenalty};

use super::fusion::threshold;
use super::fusion::{Flow, checked_mass, cut_feasible, screen_zeros, validate_errors};
use super::pdhg;

type Hyperedge = (Vec<usize>, f64);

/// L1 plus the weighted sum of coefficient ranges over a hypergraph.
///
/// An edge `(members, weight)` contributes `fusion * weight` times the
/// difference between the largest and smallest optimization-scale coefficients
/// in `members`. The penalty excludes the intercept.
///
/// Supports proximal gradient and typed Gaussian and binomial
/// [`crate::HybridCoordinateDescent`] fits, including explicit penalty grids.
///
/// ```
/// use shrinkage::{HypergraphTotalVariation, Penalty};
/// let penalty = HypergraphTotalVariation::new(4, 0.125, 0.5,
///     vec![(vec![0, 1, 2], 2.0), (vec![1, 2, 3], 0.5)])?;
/// assert_eq!(penalty.value(&[1.0, 0.0, -1.0, 2.0])?, 3.25);
/// # Ok::<(), shrinkage::FitError>(())
/// ```
#[derive(Clone, Debug)]
pub struct HypergraphTotalVariation {
    nfeatures: usize,
    l1: f64,
    fusion: f64,
    hyperedges: Vec<Hyperedge>,
    effective: Vec<(usize, f64)>,
    incident: Vec<Vec<usize>>,
    proximal: RefCell<threshold::Workspace>,
    pdhg: Option<pdhg::Prox>,
    dual_flow: RefCell<Flow<u128>>,
}

impl HypergraphTotalVariation {
    /// Build a weighted hypergraph on exactly `nfeatures` vertices.
    ///
    /// Members are sorted and deduplicated. Singleton and zero-weight
    /// hyperedges contribute zero. Repeated hyperedges add.
    ///
    /// # Errors
    /// Reject empty hyperedges, out-of-range vertices, invalid strengths or
    /// weights, and unrepresentable positive effective weights.
    pub fn new(
        nfeatures: usize,
        l1: f64,
        fusion: f64,
        mut hyperedges: Vec<(Vec<usize>, f64)>,
    ) -> Result<Self, FitError> {
        if [l1, fusion].iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(invalid(
                "hypergraph strengths must be finite and nonnegative",
            ));
        }
        let mut effective = Vec::new();
        let mut incident = vec![Vec::new(); nfeatures];
        for (index, (members, weight)) in hyperedges.iter_mut().enumerate() {
            if members.is_empty()
                || members.iter().any(|&j| j >= nfeatures)
                || !weight.is_finite()
                || *weight < 0.0
            {
                return Err(invalid(format!("invalid hyperedge {index}")));
            }
            members.sort_unstable();
            members.dedup();
            if members.len() > 1 {
                let mass = checked_mass(fusion, *weight)?;
                if mass > 0.0 {
                    for &j in members.iter() {
                        incident[j].push(effective.len());
                    }
                    effective.push((index, mass));
                }
            }
        }
        Ok(Self {
            nfeatures,
            l1,
            fusion,
            hyperedges,
            effective,
            incident,
            proximal: RefCell::default(),
            pdhg: None,
            dual_flow: RefCell::new(Flow::new()),
        })
    }

    /// Configured number of features.
    pub fn nfeatures(&self) -> usize {
        self.nfeatures
    }

    /// Configured L1 strength.
    pub fn l1(&self) -> f64 {
        self.l1
    }

    /// Configured multiplier of the hyperedge weights.
    pub fn fusion(&self) -> f64 {
        self.fusion
    }

    /// Hyperedges in caller order, with sorted unique members and original weights.
    pub fn hyperedges(&self) -> &[(Vec<usize>, f64)] {
        &self.hyperedges
    }

    /// Use primal–dual hybrid gradient for approximate solver updates.
    ///
    /// Proximal gradient and hybrid coordinate descent try up to
    /// `max_iterations` PDHG iterations per trial. They use the exact map
    /// if the proximal gap is too large relative to the update. Convergence
    /// checks and direct calls to [`ProximalPenalty::prox`] use the exact map.
    /// Set the budget to zero to use exact updates throughout (the default).
    pub fn with_pdhg_prox(mut self, max_iterations: usize) -> Self {
        self.pdhg = pdhg::Prox::new(max_iterations, &self.incident);
        self
    }

    pub(crate) fn rescale(&self, lambda: f64) -> Result<Self, FitError> {
        let penalty = Self::new(
            self.nfeatures,
            checked_mass(lambda, self.l1)?,
            checked_mass(lambda, self.fusion)?,
            self.hyperedges.clone(),
        )?;
        Ok(match &self.pdhg {
            Some(prox) => penalty.with_pdhg_prox(prox.max_iterations()),
            None => penalty,
        })
    }

    pub(crate) fn effective(&self) -> impl ExactSizeIterator<Item = (&[usize], f64)> + '_ {
        self.effective
            .iter()
            .map(|&(edge, mass)| (self.hyperedges[edge].0.as_slice(), mass))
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
            return Err(invalid("hypergraph proximal dimensions must match"));
        }
        if !step.is_finite() || step <= 0.0 {
            return Err(invalid("proximal step must be finite and positive"));
        }
        self.proximal.borrow_mut().prox(
            input,
            zeroed,
            step,
            threshold::Form::Range { l1: self.l1 },
            self.effective(),
            output,
        )
    }
}

impl Penalty for HypergraphTotalVariation {
    type Error = FitError;

    fn validate_input(&self, beta: &[f64]) -> Result<(), FitError> {
        if beta.len() != self.nfeatures || beta.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "expected a finite vector matching the hypergraph feature count",
            ));
        }
        Ok(())
    }

    fn value(&self, beta: &[f64]) -> Result<f64, FitError> {
        self.validate_input(beta)?;
        let mut value = CompensatedSum::default();
        for b in beta {
            value.add(self.l1 * b.abs());
        }
        for (members, mass) in self.effective() {
            let first = beta[members[0]];
            let (lo, hi) = members[1..]
                .iter()
                .map(|&j| beta[j])
                .fold((first, first), |(lo, hi), b| (lo.min(b), hi.max(b)));
            let width = hi - lo;
            value.add(if width.is_finite() {
                width * mass
            } else {
                hi * mass - lo * mass
            });
        }
        Ok(finite(
            value.total(),
            "computing the hypergraph penalty",
            0,
        )?)
    }
}

impl ProximalPenalty for HypergraphTotalVariation {
    fn fixed_zero(&self) -> Option<&dyn crate::FixedZeroPenalty> {
        Some(self)
    }

    fn prox(&self, input: &[f64], step: f64, output: &mut [f64]) -> Result<(), FitError> {
        self.prox_impl(input, &[], step, output)
    }

    fn gap_safe(&self) -> Option<&dyn GapSafePenalty> {
        Some(self)
    }

    fn try_approximate_prox(
        &self,
        input: &[f64],
        current: &[f64],
        zeroed: &[bool],
        step: f64,
        output: &mut [f64],
    ) -> bool {
        self.pdhg.as_ref().is_some_and(|pdhg| {
            input.len() == self.nfeatures
                && pdhg.hypergraph(
                    pdhg::Trial {
                        input,
                        current,
                        zeroed,
                        step,
                        output,
                    },
                    self.l1,
                    &self.hyperedges,
                    &self.effective,
                )
        })
    }
}

impl GapSafePenalty for HypergraphTotalVariation {
    fn has_sparsity(&self) -> bool {
        self.l1 > 0.0
    }

    fn dual_feasible(&self, correlations: &[f64], errors: &[f64]) -> Result<bool, FitError> {
        self.validate_input(correlations)?;
        validate_errors(self.nfeatures, errors)?;
        let auxiliary = 2 * self
            .effective()
            .filter(|(members, _)| members.len() > 2)
            .count();
        Ok(cut_feasible(
            correlations,
            errors,
            self.l1,
            auxiliary,
            &mut self.dual_flow.borrow_mut(),
            |flow, grid| {
                let mut next_auxiliary = self.nfeatures + 2;
                for (members, mass) in self.effective() {
                    flow.range(
                        members.iter().copied(),
                        &mut next_auxiliary,
                        grid.capacity(mass),
                    );
                }
            },
        ))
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
            return Err(invalid("hypergraph zero mask length must match"));
        }
        screen_zeros(self.l1, correlations, errors, zeroed, |j| {
            self.incident[j].iter().map(|&edge| self.effective[edge].1)
        });
        Ok(())
    }
}

impl crate::FixedZeroPenalty for HypergraphTotalVariation {
    fn prox_zeroed(
        &self,
        input: &[f64],
        zeroed: &[bool],
        step: f64,
        output: &mut [f64],
    ) -> Result<(), FitError> {
        if zeroed.len() != self.nfeatures {
            return Err(invalid("hypergraph zero mask length must match"));
        }
        self.prox_impl(input, zeroed, step, output)
    }
}
