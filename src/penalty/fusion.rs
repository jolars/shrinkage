//! Shared arithmetic and minimum cuts for fusion and group penalties.

mod flow;
pub(super) mod threshold;

pub(super) use flow::Flow;
use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};
use std::ops::{AddAssign, SubAssign};

use crate::FitError;
use crate::error::{finite, invalid};

pub(super) fn checked_mass(a: f64, b: f64) -> Result<f64, FitError> {
    let mass = finite(a * b, "scaling a penalty weight", 0)?;
    if a > 0.0 && b > 0.0 && mass == 0.0 {
        return Err(FitError::NumericalFailure {
            operation: "scaling a penalty weight without underflow",
            iteration: 0,
        });
    }
    Ok(mass)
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

#[derive(Clone, Copy)]
pub(super) struct Dyadic {
    mantissa: i128,
    exponent: i32,
}

impl Dyadic {
    pub(super) fn product(value: f64, multiplier: f64) -> Self {
        let (mantissa, exponent) = binary(value);
        let (factor, factor_exponent) = binary(multiplier);
        let product = mantissa * factor;
        if product == 0 {
            return Self {
                mantissa: 0,
                exponent: 0,
            };
        }
        let zeros = product.trailing_zeros();
        let magnitude = (product >> zeros) as i128;
        Self {
            mantissa: if value.is_sign_negative() {
                -magnitude
            } else {
                magnitude
            },
            exponent: exponent + factor_exponent + zeros as i32,
        }
    }

    fn width(self, unit: i32) -> u32 {
        if self.mantissa == 0 {
            0
        } else {
            u128::BITS - self.mantissa.unsigned_abs().leading_zeros()
                + (self.exponent - unit) as u32
        }
    }

    pub(super) fn encode<T: From<i128> + std::ops::Shl<usize, Output = T>>(self, unit: i32) -> T {
        if self.mantissa == 0 {
            T::from(0)
        } else {
            T::from(self.mantissa) << (self.exponent - unit) as usize
        }
    }
}

pub(super) trait Capacity:
    Clone
    + Default
    + Ord
    + Signed
    + From<i128>
    + Into<BigInt>
    + std::ops::Shl<usize, Output = Self>
    + for<'a> AddAssign<&'a Self>
    + for<'a> SubAssign<&'a Self>
{
}

impl Capacity for i128 {}
impl Capacity for BigInt {}

pub(crate) fn root(parent: &mut [usize], mut j: usize) -> usize {
    while parent[j] != j {
        parent[j] = parent[parent[j]];
        j = parent[j];
    }
    j
}

// Pure fusion leaves one constant direction unpenalized per component.
pub(crate) fn balanced_components(
    gradient: &[f64],
    edges: impl Iterator<Item = impl IntoIterator<Item = usize>>,
) -> bool {
    let mut parent: Vec<_> = (0..gradient.len()).collect();
    for edge in edges {
        let mut members = edge.into_iter();
        if let Some(first) = members.next() {
            for j in members {
                let a = root(&mut parent, first);
                let b = root(&mut parent, j);
                parent[a.max(b)] = a.min(b);
            }
        }
    }
    let mut sums = vec![BigInt::default(); gradient.len()];
    for (j, &g) in gradient.iter().enumerate() {
        sums[root(&mut parent, j)] += Dyadic::product(g, 1.0).encode::<BigInt>(-1074);
    }
    sums.iter().all(|sum| *sum == BigInt::default())
}

pub(super) fn level(mut numerator: BigInt, size: usize, unit: i32) -> Result<f64, FitError> {
    let mut denominator = BigInt::from(size);
    if unit < 0 {
        denominator <<= unit.unsigned_abs() as usize;
    } else {
        numerator <<= unit as usize;
    }
    let value = BigRational::new_raw(numerator, denominator)
        .to_f64()
        .unwrap_or(f64::NAN);
    Ok(finite(value, "rounding a fusion proximal level", 0)? + 0.0)
}

pub(super) fn cut_scale(
    terms: impl Iterator<Item = Dyadic> + Clone,
    vertices: usize,
    edges: usize,
) -> (i32, bool) {
    let unit = terms
        .clone()
        .filter(|term| term.mantissa != 0)
        .map(|term| term.exponent)
        .min()
        .unwrap_or(0);
    let width = terms.map(|term| term.width(unit)).max().unwrap_or(0);
    let count_bits = |count: usize| usize::BITS - count.leading_zeros();
    // An adjusted input can include every edge mass. Terminal demands
    // multiply that bound by the block size and subtract the block sum.
    let bound = width + count_bits(edges) + count_bits(vertices) + 3;
    (unit, bound < i128::BITS)
}

pub(super) struct CutGrid {
    unit: i32,
    supply: u128,
}

impl CutGrid {
    pub(super) fn capacity(&self, mass: f64) -> u128 {
        let (mantissa, exponent) = binary(mass);
        grid(mantissa, exponent, self.unit, false).min(self.supply)
    }
}

fn correlation_grid(correlations: &[f64], errors: &[f64], l1: f64) -> i32 {
    let size_bits = usize::BITS - correlations.len().leading_zeros();
    let peak = correlations
        .iter()
        .chain(errors)
        .map(|g| g.abs())
        .fold(l1, f64::max);
    let (mantissa, exponent) = binary(peak);
    exponent + (128 - mantissa.leading_zeros()) as i32 + size_bits as i32 - 123
}

/// Check the signed subset inequalities on a conservative integer grid.
pub(super) fn cut_feasible(
    correlations: &[f64],
    errors: &[f64],
    l1: f64,
    auxiliary: usize,
    flow: &mut Flow<u128>,
    mut add_edges: impl FnMut(&mut Flow<u128>, CutGrid),
) -> bool {
    if errors.iter().any(|e| !e.is_finite()) {
        return false;
    }
    let n = correlations.len();
    let unit = correlation_grid(correlations, errors, l1);
    let (mantissa, exponent) = binary(l1);
    let allowance = grid(mantissa, exponent, unit, false) as i128;
    for sign in [-1.0, 1.0] {
        flow.reset(n + 2 + auxiliary);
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
        add_edges(flow, CutGrid { unit, supply });
        flow.cut(n, n + 1);
        if !flow.saturated(n) {
            return false;
        }
    }
    true
}

/// Allocate absolute correlation demands to the incident group budgets.
pub(super) fn coverage_feasible<'a>(
    correlations: &[f64],
    errors: &[f64],
    groups: impl ExactSizeIterator<Item = (&'a [usize], f64)>,
    flow: &mut Flow<u128>,
) -> bool {
    if errors.iter().any(|e| !e.is_finite()) {
        return false;
    }
    let unit = correlation_grid(correlations, errors, 0.0);
    let source = correlations.len();
    let sink = source + 1;
    let first_group = sink + 1;
    flow.reset(first_group + groups.len());
    let mut supply = 0;
    for (j, (&correlation, &error)) in correlations.iter().zip(errors).enumerate() {
        let (g, exp) = binary(correlation.abs());
        let (e, error_exp) = binary(error);
        let demand = grid(g, exp, unit, true) + grid(e, error_exp, unit, true);
        if demand > 0 {
            flow.edge(source, j, demand);
            supply += demand;
        }
    }
    let grid = CutGrid { unit, supply };
    for ((members, mass), group) in groups.zip(first_group..) {
        let capacity = grid.capacity(mass);
        if capacity > 0 {
            flow.edge(group, sink, capacity);
            for &j in members {
                flow.edge(j, group, capacity);
            }
        }
    }
    flow.cut(source, sink);
    flow.saturated(source)
}

pub(super) fn validate_errors(nfeatures: usize, errors: &[f64]) -> Result<(), FitError> {
    if errors.len() != nfeatures || errors.iter().any(|&e| e.is_nan() || e < 0.0) {
        return Err(invalid(
            "expected nonnegative correlation errors matching the feature count",
        ));
    }
    Ok(())
}

pub(super) fn screen_zeros<I: IntoIterator<Item = f64>>(
    l1: f64,
    correlations: &[f64],
    errors: &[f64],
    zeroed: &mut [bool],
    weights: impl Fn(usize) -> I,
) {
    if l1 == 0.0 {
        return;
    }
    // Each incident edge term contributes a subgradient bounded by its mass.
    let up = |value: f64| {
        if value.is_finite() {
            f64::from_bits(value.to_bits() + 1)
        } else {
            value
        }
    };
    for (j, zero) in zeroed.iter_mut().enumerate() {
        let mut bound = up(correlations[j].abs() + errors[j]);
        for weight in weights(j) {
            bound = up(bound + up(weight));
        }
        *zero |= bound < l1;
    }
}
