//! Weighted undirected coefficient fusion.

mod flow;
mod tv;

use std::cell::RefCell;

use crate::error::{finite, invalid};
use crate::{FitError, GapSafePenalty, Penalty, ProximalPenalty};

use flow::Flow;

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

fn checked_mass(a: f64, b: f64) -> Result<f64, FitError> {
    let mass = finite(a * b, "scaling a graph penalty weight", 0)?;
    if a > 0.0 && b > 0.0 && mass == 0.0 {
        return Err(FitError::NumericalFailure {
            operation: "scaling a graph penalty weight without underflow",
            iteration: 0,
        });
    }
    Ok(mass)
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

// Encode binary64 terms on a common binary grid without first rounding a
// subtraction. Overflow is clamped only for capacity bounds.
fn binary(value: f64) -> (u128, i32) {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 2047) as i32;
    let fraction = bits & ((1 << 52) - 1);
    if exponent == 0 {
        (fraction.into(), -1074)
    } else {
        ((fraction | (1 << 52)).into(), exponent - 1075)
    }
}

fn grid(mantissa: u128, exponent: i32, unit: i32, round_up: bool) -> u128 {
    if mantissa == 0 {
        return 0;
    }
    let shift = exponent - unit;
    if shift >= 0 {
        let shift = shift as u32;
        return if shift < mantissa.leading_zeros() + 1 && shift < 128 {
            mantissa << shift
        } else {
            u128::MAX
        };
    }
    let shift = shift.unsigned_abs();
    if shift >= 128 {
        return u128::from(round_up);
    }
    let floor = mantissa >> shift;
    floor + u128::from(round_up && (floor << shift) != mantissa)
}

impl GapSafePenalty for GraphFusedLasso {
    fn has_sparsity(&self) -> bool {
        self.l1 > 0.0
    }

    fn dual_feasible(&self, correlations: &[f64], errors: &[f64]) -> Result<bool, FitError> {
        self.validate_input(correlations)?;
        self.validate_errors(errors)?;
        if errors.iter().any(|e| !e.is_finite()) {
            return Ok(false);
        }
        let n = self.nfeatures;
        let size_bits = usize::BITS - n.leading_zeros();
        let (l1, l1_exp) = binary(self.l1);
        let peak = correlations
            .iter()
            .chain(errors)
            .map(|g| g.abs())
            .fold(self.l1, f64::max);
        let (mantissa, exponent) = binary(peak);
        let unit = exponent + (128 - mantissa.leading_zeros()) as i32 + size_bits as i32 - 123;
        let allowance = grid(l1, l1_exp, unit, false) as i128;
        let mut flow = self.dual_flow.borrow_mut();
        for sign in [-1.0, 1.0] {
            flow.reset(n + 2);
            let mut supply = 0;
            for (j, (&g, &error)) in correlations.iter().zip(errors).enumerate() {
                let signed = sign * g;
                let (g, exp) = binary(signed);
                let (error, error_exp) = binary(error);
                let bound = grid(g, exp, unit, signed >= 0.0) as i128;
                let demand = if signed < 0.0 { -bound } else { bound };
                let demand = demand + grid(error, error_exp, unit, true) as i128 - allowance;
                if demand > 0 {
                    supply += demand as u128;
                    flow.edge(n, j, demand as u128);
                } else if demand < 0 {
                    flow.edge(j, n + 1, demand.unsigned_abs());
                }
            }
            for &(i, j, mass) in &self.effective {
                let (mantissa, exp) = binary(mass);
                let capacity = grid(mantissa, exp, unit, false).min(supply);
                flow.edge(i, j, capacity);
                flow.edge(j, i, capacity);
            }
            flow.cut(n, n + 1);
            if !flow.saturated(n) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn screen_zeros(
        &self,
        correlations: &[f64],
        errors: &[f64],
        zeroed: &mut [bool],
    ) -> Result<(), FitError> {
        self.validate_input(correlations)?;
        self.validate_errors(errors)?;
        if zeroed.len() != self.nfeatures {
            return Err(invalid("graph zero mask length must match"));
        }
        if self.l1 > 0.0 {
            // A one-coordinate cut cannot certify a zero. The bound sums the
            // maximum possible contribution of every incident subgradient.
            let up = |value: f64| {
                if value.is_finite() {
                    f64::from_bits(value.to_bits() + 1)
                } else {
                    value
                }
            };
            for (j, zero) in zeroed.iter_mut().enumerate() {
                let mut bound = up(correlations[j].abs() + errors[j]);
                for &edge in self.incident(j) {
                    bound = up(bound + up(self.effective[edge].2));
                }
                *zero |= bound < self.l1;
            }
        }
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

impl GraphFusedLasso {
    fn validate_errors(&self, errors: &[f64]) -> Result<(), FitError> {
        if errors.len() != self.nfeatures || errors.iter().any(|&e| e.is_nan() || e < 0.0) {
            return Err(invalid("expected nonnegative graph correlation errors"));
        }
        Ok(())
    }
}
