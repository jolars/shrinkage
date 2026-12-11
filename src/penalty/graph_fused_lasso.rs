//! Weighted undirected coefficient fusion.

mod flow;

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
    flow: RefCell<Flow<f64>>,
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
            flow: RefCell::new(Flow::new()),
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
        let threshold = checked_mass(self.l1, step)?;
        let fixed = |j| zeroed.get(j).copied().unwrap_or(false);
        let mut unary = vec![threshold; input.len()];
        let mut edges = Vec::with_capacity(self.effective.len());
        for &(i, j, mass) in &self.effective {
            let capacity = checked_mass(mass, step)?;
            match (fixed(i), fixed(j)) {
                (false, false) => edges.push((i, j, capacity)),
                (true, false) => {
                    unary[j] = finite(unary[j] + capacity, "forming graph unary weights", 0)?
                }
                (false, true) => {
                    unary[i] = finite(unary[i] + capacity, "forming graph unary weights", 0)?
                }
                (true, true) => (),
            }
        }
        if unary.iter().all(|&weight| weight == threshold) {
            tv(input, edges, output, &mut self.flow.borrow_mut())?;
            for value in output.iter_mut() {
                *value = (value.abs() - threshold).max(0.0).copysign(*value) + 0.0;
            }
        } else {
            // The threshold cuts on either side of zero have different unary terms.
            let shifted = |sign: f64| {
                input
                    .iter()
                    .zip(&unary)
                    .map(|(&v, &w)| {
                        finite(v + sign * w, "shifting graph proximal input", 0)
                            .map_err(FitError::from)
                    })
                    .collect::<Result<Vec<_>, FitError>>()
            };
            let mut negative = vec![0.0; input.len()];
            let mut flow = self.flow.borrow_mut();
            tv(&shifted(-1.0)?, edges.clone(), output, &mut flow)?;
            tv(&shifted(1.0)?, edges, &mut negative, &mut flow)?;
            for (value, neg) in output.iter_mut().zip(negative) {
                *value = value.max(0.0) + neg.min(0.0);
            }
        }
        for (j, value) in output.iter_mut().enumerate() {
            if fixed(j) {
                *value = 0.0;
            }
        }
        Ok(())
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

fn tv(
    values: &[f64],
    edges: Vec<Edge>,
    output: &mut [f64],
    flow: &mut Flow<f64>,
) -> Result<(), FitError> {
    output.copy_from_slice(values);
    let mut adjusted = values.to_vec();
    let mut local = vec![0; values.len()];
    let mut parent: Vec<_> = (0..values.len()).collect();
    for &(i, j, _) in &edges {
        let a = root(&mut parent, i);
        let b = root(&mut parent, j);
        parent[a.max(b)] = a.min(b);
    }
    let mut components = vec![(Vec::new(), Vec::new()); values.len()];
    for j in 0..values.len() {
        let id = root(&mut parent, j);
        components[id].0.push(j);
    }
    for (i, j, weight) in edges {
        let id = root(&mut parent, i);
        components[id].1.push((i, j, weight));
    }
    let mut stack: Vec<_> = components
        .into_iter()
        .filter(|(_, edges)| !edges.is_empty())
        .collect();
    let mut demands = Vec::new();
    while let Some((vertices, edges)) = stack.pop() {
        if edges.is_empty() {
            for j in vertices {
                output[j] = adjusted[j];
            }
            continue;
        }
        let size = vertices.len();
        let scale = vertices
            .iter()
            .map(|&j| adjusted[j].abs())
            .fold(0.0, f64::max);
        if scale == 0.0 {
            for j in vertices {
                output[j] = 0.0;
            }
            continue;
        }
        let sum = compensated_sum(vertices.iter().map(|&j| adjusted[j]));
        let pooled = if sum.is_finite() {
            sum / size as f64
        } else {
            let mean = compensated_sum(vertices.iter().map(|&j| adjusted[j] / scale)) / size as f64;
            mean.clamp(-1.0, 1.0) * scale
        };
        let mean = pooled / scale;
        flow.reset(size + 2);
        demands.clear();
        for (index, &j) in vertices.iter().enumerate() {
            local[j] = index;
            let demand = adjusted[j] / scale - mean;
            demands.push(demand);
            if demand > 0.0 {
                flow.edge(size, index, demand);
            }
            if demand < 0.0 {
                flow.edge(index, size + 1, -demand);
            }
        }
        for &(i, j, w) in &edges {
            let cap = (w / scale).min(4.0 * size as f64);
            flow.edge(local[i], local[j], cap);
            flow.edge(local[j], local[i], cap);
        }
        flow.cut(size, size + 1);
        let mut high = Vec::new();
        let mut low = Vec::new();
        for &j in &vertices {
            if flow.reached(local[j]) {
                high.push(j);
            } else {
                low.push(j);
            }
        }
        let gain = compensated_sum(high.iter().map(|&j| demands[local[j]]))
            - edges
                .iter()
                .filter(|&&(i, j, _)| flow.reached(local[i]) != flow.reached(local[j]))
                .map(|&(_, _, w)| w / scale)
                .sum::<f64>();
        if high.is_empty() || low.is_empty() || gain <= 0.0 {
            let pooled = finite(pooled, "computing a pooled graph level", 0)?;
            for j in vertices {
                output[j] = pooled;
            }
            continue;
        }
        let mut high_edges = Vec::new();
        let mut low_edges = Vec::new();
        for (i, j, w) in edges {
            match (flow.reached(local[i]), flow.reached(local[j])) {
                (true, true) => high_edges.push((i, j, w)),
                (false, false) => low_edges.push((i, j, w)),
                (first, _) => {
                    let (upper, lower) = if first { (i, j) } else { (j, i) };
                    adjusted[upper] =
                        finite(adjusted[upper] - w, "splitting graph proximal levels", 0)?;
                    adjusted[lower] =
                        finite(adjusted[lower] + w, "splitting graph proximal levels", 0)?;
                }
            }
        }
        stack.push((high, high_edges));
        stack.push((low, low_edges));
    }
    Ok(())
}

fn root(parent: &mut [usize], mut j: usize) -> usize {
    while parent[j] != j {
        parent[j] = parent[parent[j]];
        j = parent[j];
    }
    j
}

fn compensated_sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut sum, mut correction) = (0.0_f64, 0.0);
    for value in values {
        let next = sum + value;
        correction += if sum.abs() >= value.abs() {
            (sum - next) + value
        } else {
            (value - next) + sum
        };
        sum = next;
    }
    sum + correction
}

// Encode binary64 terms on a common binary grid without first rounding a
// subtraction or a product. Overflow is clamped only for capacity bounds.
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
        let (fusion, fusion_exp) = binary(self.fusion);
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
            for &(i, j, weight) in &self.edges {
                let (weight, exp) = binary(weight);
                let capacity = grid(fusion * weight, fusion_exp + exp, unit, false).min(supply);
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
