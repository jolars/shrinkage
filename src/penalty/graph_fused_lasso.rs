//! Weighted undirected coefficient fusion.

mod tv;

use std::cell::RefCell;

use crate::error::{finite, invalid};
use crate::{FitError, GapSafePenalty, Penalty, ProximalPenalty};

use super::fusion::{Flow, checked_mass, cut_feasible, screen_zeros, validate_errors};

type Edge = (usize, usize, f64);

/// L1 plus weighted absolute coefficient differences on an undirected graph.
///
/// Each edge contributes `fusion * weight * |beta[i] - beta[j]|` once.
/// Vertices address optimization-scale coefficients. The intercept is free.
///
/// ```
/// use shrinkage::{GraphFusedLasso, Penalty};
/// let penalty = GraphFusedLasso::new(3, 0.25, 0.5, vec![(2, 0, 2.0)])?;
/// assert_eq!(penalty.value(&[1.0, 0.0, -1.0])?, 2.5);
/// # Ok::<(), shrinkage::FitError>(())
/// ```
#[derive(Clone, Debug)]
pub struct GraphFusedLasso {
    nfeatures: usize,
    l1: f64,
    fusion: f64,
    edges: Vec<Edge>,
    effective: Vec<Edge>,
    incident: Vec<Vec<usize>>,
    proximal: RefCell<tv::Workspace>,
    dual_flow: RefCell<Flow<u128>>,
}

impl GraphFusedLasso {
    /// Build a graph on exactly `nfeatures` vertices. Repeated edges add.
    ///
    /// # Errors
    /// Reject invalid endpoints, loops, strengths, weights, or effective masses.
    pub fn new(
        nfeatures: usize,
        l1: f64,
        fusion: f64,
        edges: Vec<(usize, usize, f64)>,
    ) -> Result<Self, FitError> {
        if [l1, fusion].iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(invalid("graph strengths must be finite and nonnegative"));
        }
        let mut effective = Vec::new();
        let mut incident = vec![Vec::new(); nfeatures];
        for (index, &(i, j, weight)) in edges.iter().enumerate() {
            if i >= nfeatures || j >= nfeatures || i == j || !weight.is_finite() || weight < 0.0 {
                return Err(invalid(format!("invalid graph edge {index}")));
            }
            let mass = checked_mass(fusion, weight)?;
            if mass > 0.0 {
                incident[i].push(effective.len());
                incident[j].push(effective.len());
                effective.push((i, j, mass));
            }
        }
        Ok(Self {
            nfeatures,
            l1,
            fusion,
            edges,
            effective,
            incident,
            proximal: RefCell::new(tv::Workspace::default()),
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
    /// Configured fusion multiplier.
    pub fn fusion(&self) -> f64 {
        self.fusion
    }
    /// Original weighted edges in caller order.
    pub fn edges(&self) -> &[(usize, usize, f64)] {
        &self.edges
    }
    pub(crate) fn effective(&self) -> &[Edge] {
        &self.effective
    }
    pub(crate) fn incident(&self, feature: usize) -> &[usize] {
        &self.incident[feature]
    }

    fn prox_impl(
        &self,
        input: &[f64],
        zeroed: &[bool],
        step: f64,
        output: &mut [f64],
    ) -> Result<(), FitError> {
        self.validate_input(input)?;
        if output.len() != input.len() || (!zeroed.is_empty() && zeroed.len() != input.len()) {
            return Err(invalid("graph proximal dimensions must match"));
        }
        if !step.is_finite() || step <= 0.0 {
            return Err(invalid("proximal step must be finite and positive"));
        }
        self.proximal
            .borrow_mut()
            .prox(input, zeroed, step, self.l1, &self.effective, output)
    }
}

impl Penalty for GraphFusedLasso {
    type Error = FitError;

    fn validate_input(&self, beta: &[f64]) -> Result<(), FitError> {
        if beta.len() != self.nfeatures || beta.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "expected a finite vector matching the graph feature count",
            ));
        }
        Ok(())
    }

    fn value(&self, beta: &[f64]) -> Result<f64, FitError> {
        self.validate_input(beta)?;
        let value = beta.iter().map(|b| self.l1 * b.abs()).sum::<f64>()
            + self
                .effective
                .iter()
                .map(|&(i, j, w)| w * (beta[i] - beta[j]).abs())
                .sum::<f64>();
        Ok(finite(value, "computing the graph penalty", 0)?)
    }
}

impl ProximalPenalty for GraphFusedLasso {
    fn prox(&self, input: &[f64], step: f64, output: &mut [f64]) -> Result<(), FitError> {
        self.prox_impl(input, &[], step, output)
    }

    fn gap_safe(&self) -> Option<&dyn GapSafePenalty> {
        Some(self)
    }
}

impl GapSafePenalty for GraphFusedLasso {
    fn has_sparsity(&self) -> bool {
        self.l1 > 0.0
    }

    fn dual_feasible(&self, correlations: &[f64], errors: &[f64]) -> Result<bool, FitError> {
        self.validate_input(correlations)?;
        validate_errors(self.nfeatures, errors)?;
        Ok(cut_feasible(
            correlations,
            errors,
            self.l1,
            0,
            &mut self.dual_flow.borrow_mut(),
            |flow, grid| {
                for &(i, j, mass) in &self.effective {
                    flow.pair(i, j, grid.capacity(mass));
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
            return Err(invalid("graph zero mask length must match"));
        }
        screen_zeros(self.l1, correlations, errors, zeroed, |j| {
            self.incident(j).iter().map(|&edge| self.effective[edge].2)
        });
        Ok(())
    }

    fn prox_zeroed(
        &self,
        input: &[f64],
        zeroed: &[bool],
        step: f64,
        output: &mut [f64],
    ) -> Result<(), FitError> {
        if zeroed.len() != self.nfeatures {
            return Err(invalid("graph zero mask length must match"));
        }
        self.prox_impl(input, zeroed, step, output)
    }
}
