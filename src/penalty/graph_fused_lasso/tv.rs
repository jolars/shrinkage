//! Exact dyadic capacities for recursive graph total variation cuts.

use std::ops::{AddAssign, SubAssign};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive};

use crate::FitError;
use crate::error::finite;

use super::{Edge, binary, flow::Flow};

#[derive(Clone, Debug)]
pub(super) struct Workspace {
    small: Flow<i128>,
    wide: Flow<BigInt>,
}

impl Default for Workspace {
    fn default() -> Self {
        Self {
            small: Flow::new(),
            wide: Flow::new(),
        }
    }
}

#[derive(Clone, Copy)]
struct Dyadic {
    mantissa: i128,
    exponent: i32,
}

impl Dyadic {
    fn product(value: f64, multiplier: f64) -> Self {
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

    fn encode<T: From<i128> + std::ops::Shl<usize, Output = T>>(self, unit: i32) -> T {
        if self.mantissa == 0 {
            T::from(0)
        } else {
            T::from(self.mantissa) << (self.exponent - unit) as usize
        }
    }
}

impl Workspace {
    pub(super) fn prox(
        &mut self,
        input: &[f64],
        zeroed: &[bool],
        step: f64,
        l1: f64,
        edges: &[Edge],
        output: &mut [f64],
    ) -> Result<(), FitError> {
        let fixed = |j| zeroed.get(j).copied().unwrap_or(false);
        let inputs: Vec<_> = input
            .iter()
            .enumerate()
            .map(|(j, &value)| Dyadic::product(if fixed(j) { 0.0 } else { value }, 1.0))
            .collect();
        let threshold = Dyadic::product(l1, step);
        let edges: Vec<_> = edges
            .iter()
            .filter(|&&(i, j, _)| !fixed(i) || !fixed(j))
            .map(|&(i, j, mass)| (i, j, Dyadic::product(mass, step)))
            .collect();
        let terms = || {
            inputs
                .iter()
                .copied()
                .chain([threshold])
                .chain(edges.iter().map(|edge| edge.2))
        };
        let unit = terms()
            .filter(|value| value.mantissa != 0)
            .map(|value| value.exponent)
            .min()
            .unwrap_or(0);
        let width = terms().map(|value| value.width(unit)).max().unwrap_or(0);
        let count_bits = |count: usize| usize::BITS - count.leading_zeros();
        // An adjusted input can include every edge mass. Terminal demands
        // multiply that bound by the block size and subtract the block sum.
        let bound = width + count_bits(edges.len()) + count_bits(input.len()) + 3;
        let problem = Problem {
            inputs: &inputs,
            edges: &edges,
            threshold,
            zeroed,
            unit,
        };
        if bound < i128::BITS {
            problem.solve(&mut self.small, output)
        } else {
            problem.solve(&mut self.wide, output)
        }
    }
}

struct Problem<'a> {
    inputs: &'a [Dyadic],
    edges: &'a [(usize, usize, Dyadic)],
    threshold: Dyadic,
    zeroed: &'a [bool],
    unit: i32,
}

trait Capacity:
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

impl Problem<'_> {
    fn solve<T: Capacity>(&self, flow: &mut Flow<T>, output: &mut [f64]) -> Result<(), FitError> {
        let fixed = |j| self.zeroed.get(j).copied().unwrap_or(false);
        let values: Vec<T> = self
            .inputs
            .iter()
            .map(|value| value.encode(self.unit))
            .collect();
        let threshold: T = self.threshold.encode(self.unit);
        let mut unary = vec![threshold.clone(); values.len()];
        let mut edges = Vec::new();
        let mut has_boundary = false;
        for &(i, j, mass) in self.edges {
            let mass = mass.encode(self.unit);
            if fixed(i) || fixed(j) {
                unary[if fixed(i) { j } else { i }] += &mass;
                has_boundary = true;
            } else {
                edges.push((i, j, mass));
            }
        }
        let mut write = |vertices: &[usize], numerator: T, size: usize, add: bool| {
            let value = level(numerator.into(), size, self.unit)?;
            for &j in vertices {
                if !fixed(j) {
                    if add {
                        output[j] += value;
                    } else {
                        output[j] = value;
                    }
                }
            }
            Ok(())
        };
        if has_boundary {
            let positive = values
                .iter()
                .cloned()
                .zip(&unary)
                .enumerate()
                .map(|(j, (mut v, w))| {
                    if !fixed(j) {
                        v -= w;
                    }
                    v
                })
                .collect();
            total_variation(positive, &edges, flow, |vertices, numerator, size| {
                write(vertices, numerator.max(T::zero()), size, false)
            })?;
            let negative = values
                .into_iter()
                .zip(&unary)
                .enumerate()
                .map(|(j, (mut v, w))| {
                    if !fixed(j) {
                        v += w;
                    }
                    v
                })
                .collect();
            total_variation(negative, &edges, flow, |vertices, numerator, size| {
                write(vertices, numerator.min(T::zero()), size, true)
            })?;
        } else {
            total_variation(values, &edges, flow, |vertices, numerator, size| {
                let shrinkage = threshold.clone() * T::from(size as i128);
                let shrunk = (numerator.abs() - shrinkage).max(T::zero()) * numerator.signum();
                write(vertices, shrunk, size, false)
            })?;
        }

        for (j, value) in output.iter_mut().enumerate() {
            if fixed(j) {
                *value = 0.0;
            }
        }
        Ok(())
    }
}

fn total_variation<T: Capacity>(
    mut adjusted: Vec<T>,
    edges: &[(usize, usize, T)],
    flow: &mut Flow<T>,
    mut write: impl FnMut(&[usize], T, usize) -> Result<(), FitError>,
) -> Result<(), FitError> {
    let n = adjusted.len();
    let mut local = vec![0; n];
    let mut parent: Vec<_> = (0..n).collect();
    for &(i, j, _) in edges {
        let a = root(&mut parent, i);
        let b = root(&mut parent, j);
        parent[a.max(b)] = a.min(b);
    }
    let mut components = vec![(Vec::new(), Vec::new()); n];
    for j in 0..n {
        let id = root(&mut parent, j);
        components[id].0.push(j);
    }
    for (edge, &(i, _, _)) in edges.iter().enumerate() {
        let id = root(&mut parent, i);
        components[id].1.push(edge);
    }
    while let Some((vertices, internal)) = components.pop() {
        if internal.is_empty() {
            for j in vertices {
                write(&[j], adjusted[j].clone(), 1)?;
            }
            continue;
        }
        let size = vertices.len();
        let count = T::from(size as i128);
        let mut sum = T::zero();
        for &j in &vertices {
            sum += &adjusted[j];
        }
        flow.reset(size + 2);
        // Multiply by the block size so the cut at its exact mean has
        // integer capacities and the terminal demands sum to exactly zero.
        for (index, &j) in vertices.iter().enumerate() {
            local[j] = index;
            let demand = adjusted[j].clone() * count.clone() - sum.clone();
            if demand.is_positive() {
                flow.edge(size, index, demand);
            } else if demand.is_negative() {
                flow.edge(index, size + 1, -demand);
            }
        }
        for &edge in &internal {
            let (i, j, mass) = &edges[edge];
            let capacity = mass.clone() * count.clone();
            flow.edge(local[*i], local[*j], capacity.clone());
            flow.edge(local[*j], local[*i], capacity);
        }
        flow.cut(size, size + 1);
        if flow.saturated(size) {
            write(&vertices, sum, size)?;
            continue;
        }

        let (high, low): (Vec<_>, Vec<_>) =
            vertices.into_iter().partition(|&j| flow.reached(local[j]));
        // With balanced demands, an unsaturated flow implies a strictly
        // improving cut. Both trivial cuts have zero improvement.
        debug_assert!(!high.is_empty() && !low.is_empty());
        let mut high_edges = Vec::new();
        let mut low_edges = Vec::new();
        for edge in internal {
            let (i, j, mass) = &edges[edge];
            match (flow.reached(local[*i]), flow.reached(local[*j])) {
                (true, true) => high_edges.push(edge),
                (false, false) => low_edges.push(edge),
                (first, _) => {
                    let (upper, lower) = if first { (*i, *j) } else { (*j, *i) };
                    adjusted[upper] -= mass;
                    adjusted[lower] += mass;
                }
            }
        }
        components.push((high, high_edges));
        components.push((low, low_edges));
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

fn level(mut numerator: BigInt, size: usize, unit: i32) -> Result<f64, FitError> {
    let mut denominator = BigInt::from(size);
    if unit < 0 {
        denominator <<= unit.unsigned_abs() as usize;
    } else {
        numerator <<= unit as usize;
    }
    let value = BigRational::new_raw(numerator, denominator)
        .to_f64()
        .unwrap_or(f64::NAN);
    Ok(finite(value, "rounding a graph proximal level", 0)? + 0.0)
}
