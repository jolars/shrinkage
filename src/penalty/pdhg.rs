//! Inexact TV subproblems for proximal-gradient transitions.

use std::cell::RefCell;

const ROUNDING: f64 = 4.0 * f64::EPSILON;

#[derive(Clone, Debug)]
pub(super) struct Prox {
    max_iterations: usize,
    degree: usize,
    work: RefCell<Workspace>,
}

pub(super) struct Trial<'a> {
    pub input: &'a [f64],
    pub current: &'a [f64],
    pub zeroed: &'a [bool],
    pub step: f64,
    pub output: &'a mut [f64],
}

#[derive(Clone, Debug, Default)]
struct Workspace {
    primal: Primal,
    capacities: Vec<f64>,
    flows: Vec<f64>,
    normalization: Vec<(f64, f64)>,
    sorted: Vec<f64>,
}

impl Prox {
    pub(super) fn new(max_iterations: usize, incidence: &[Vec<usize>]) -> Option<Self> {
        let degree = incidence.iter().map(Vec::len).max().unwrap_or(0);
        (max_iterations > 0 && degree > 0).then(|| Self {
            max_iterations,
            degree,
            work: RefCell::default(),
        })
    }

    pub(super) fn max_iterations(&self) -> usize {
        self.max_iterations
    }

    pub(super) fn graph(&self, trial: Trial<'_>, l1: f64, edges: &[(usize, usize, f64)]) -> bool {
        let Workspace {
            primal,
            capacities,
            flows,
            ..
        } = &mut *self.work.borrow_mut();
        let Some(max_mass) = scale_masses(edges.iter().map(|edge| edge.2), trial.step, capacities)
        else {
            return false;
        };
        flows.clear();
        flows.resize(edges.len(), 0.0);
        primal.run(
            trial,
            self,
            l1,
            max_mass,
            Graph {
                edges,
                capacities,
                flows,
            },
        )
    }

    pub(super) fn hypergraph(
        &self,
        trial: Trial<'_>,
        l1: f64,
        hyperedges: &[(Vec<usize>, f64)],
        effective: &[(usize, f64)],
    ) -> bool {
        let Workspace {
            primal,
            capacities,
            flows,
            normalization,
            sorted,
        } = &mut *self.work.borrow_mut();
        let Some(max_mass) =
            scale_masses(effective.iter().map(|edge| edge.1), trial.step, capacities)
        else {
            return false;
        };
        let Some(incidences) = effective.iter().try_fold(0usize, |count, &(edge, _)| {
            count.checked_add(hyperedges[edge].0.len())
        }) else {
            return false;
        };
        let Some(flow_count) = incidences.checked_mul(2) else {
            return false;
        };
        flows.clear();
        flows.resize(flow_count, 0.0);
        normalization.resize(effective.len(), (0.0, 0.0));
        primal.run(
            trial,
            self,
            l1,
            max_mass,
            Hypergraph {
                hyperedges,
                effective,
                capacities,
                flows,
                normalization,
                sorted,
            },
        )
    }
}

fn scale_masses(
    masses: impl Iterator<Item = f64>,
    step: f64,
    capacities: &mut Vec<f64>,
) -> Option<f64> {
    let mut max_mass: f64 = 0.0;
    capacities.clear();
    for mass in masses {
        let scaled = step * mass;
        if !scaled.is_normal() || scaled < 0.0 {
            return None;
        }
        // Use an inner approximation of the capacity for the dual updates.
        // The complementarity check also accounts for the product rounding.
        capacities.push(f64::from_bits(scaled.to_bits() - 1));
        max_mass = max_mass.max(scaled);
    }
    Some(max_mass)
}

#[derive(Clone, Debug, Default)]
struct Primal {
    extrapolated: Vec<f64>,
    divergence: Vec<f64>,
}

impl Primal {
    fn run(
        &mut self,
        trial: Trial<'_>,
        options: &Prox,
        l1: f64,
        max_mass: f64,
        mut dual: impl Dual,
    ) -> bool {
        let Trial {
            input,
            current,
            zeroed,
            step,
            output,
        } = trial;
        let alpha = step * l1;
        if input.len() != current.len()
            || input.len() != output.len()
            || (!zeroed.is_empty() && input.len() != zeroed.len())
            || !alpha.is_finite()
            || (l1 > 0.0 && !alpha.is_normal())
        {
            return false;
        }
        self.divergence.resize(input.len(), 0.0);
        let max_dual = options.degree as f64 * max_mass;
        let mut magnitude = max_dual.max(alpha);
        for (j, z) in output.iter_mut().enumerate() {
            let fixed = zeroed.get(j) == Some(&true);
            if !input[j].is_finite() || !current[j].is_finite() || (fixed && current[j] != 0.0) {
                return false;
            }
            *z = if fixed { 0.0 } else { shrink(input[j], alpha) };
            if !fixed {
                magnitude = magnitude.max(input[j].abs());
            }
        }
        self.extrapolated.resize(input.len(), 0.0);
        self.extrapolated.copy_from_slice(output);
        // Bound the scale of roundoff from projection and divergence sums by
        // the longest hyperedge and the largest number of terms at a vertex.
        let error =
            magnitude * (16.0 * f64::EPSILON * (options.degree as f64 + dual.width() as f64 + 1.0));
        if !error.is_finite() {
            return false;
        }
        // Both incidence operators have squared norm at most twice the max
        // vertex degree. The quadratic makes the primal term 1-strongly convex.
        let mut tau = 0.99 / (2.0 * options.degree as f64).sqrt();
        let mut sigma = tau;
        for iteration in 1..=options.max_iterations {
            self.divergence.fill(0.0);
            dual.update(&self.extrapolated, sigma, &mut self.divergence);
            let theta = 1.0 / (1.0 + 2.0 * tau).sqrt();
            let weight = tau / (1.0 + tau);
            for (j, z) in output.iter_mut().enumerate() {
                if zeroed.get(j) != Some(&true) {
                    let center = input[j] - self.divergence[j];
                    let next = shrink((1.0 - weight) * *z + weight * center, weight * alpha);
                    self.extrapolated[j] = next + theta * (next - *z);
                    *z = next;
                }
            }
            if iteration == 1 || iteration % 5 == 0 || iteration == options.max_iterations {
                let mut gap = dual.slack(output);
                let mut displacement = 0.0;
                for (j, &z) in output.iter().enumerate() {
                    if zeroed.get(j) != Some(&true) {
                        let center = input[j] - self.divergence[j];
                        // The Fenchel gap is convex in the dual argument.
                        // Evaluate both ends of its roundoff interval.
                        gap += fenchel_gap(z, center - error, alpha).max(fenchel_gap(
                            z,
                            center + error,
                            alpha,
                        )) + ROUNDING * alpha * (z.abs() + center.abs());
                        displacement += (z - current[j]).powi(2);
                    }
                }
                if !gap.is_finite() || !displacement.is_finite() {
                    return false;
                }
                // This gap bounds half the squared error from the exact
                // minimizer. An error below a quarter of the displacement
                // gives sufficient decrease of the proximal quadratic model.
                if displacement.is_normal() && gap <= displacement / 32.0 {
                    return true;
                }
            }
            tau *= theta;
            sigma /= theta;
        }
        false
    }
}

fn shrink(value: f64, alpha: f64) -> f64 {
    let magnitude = value.abs() - alpha;
    if magnitude < 0.0 {
        0.0
    } else {
        magnitude.copysign(value)
    }
}

fn fenchel_gap(z: f64, center: f64, alpha: f64) -> f64 {
    let slope = center.clamp(-alpha, alpha);
    0.5 * (z - shrink(center, alpha)).powi(2) + (alpha - slope * z.signum()) * z.abs()
}

trait Dual {
    fn width(&self) -> usize;
    fn update(&mut self, point: &[f64], sigma: f64, divergence: &mut [f64]);
    fn slack(&self, point: &[f64]) -> f64;
}

struct Graph<'a> {
    edges: &'a [(usize, usize, f64)],
    capacities: &'a [f64],
    flows: &'a mut [f64],
}

impl Dual for Graph<'_> {
    fn width(&self) -> usize {
        2
    }

    fn update(&mut self, point: &[f64], sigma: f64, divergence: &mut [f64]) {
        for ((&(i, j, _), &mass), y) in self.edges.iter().zip(self.capacities).zip(&mut *self.flows)
        {
            *y = (*y + sigma * (point[i] - point[j])).clamp(-mass, mass);
            divergence[i] += *y;
            divergence[j] -= *y;
        }
    }

    fn slack(&self, point: &[f64]) -> f64 {
        self.edges
            .iter()
            .zip(self.capacities)
            .zip(&*self.flows)
            .map(|((&(i, j, _), &mass), &y)| {
                let diff = point[i] - point[j];
                (mass - y * diff.signum() + ROUNDING * mass) * diff.abs()
            })
            .sum()
    }
}

struct Hypergraph<'a> {
    hyperedges: &'a [(Vec<usize>, f64)],
    effective: &'a [(usize, f64)],
    capacities: &'a [f64],
    flows: &'a mut [f64],
    normalization: &'a mut [(f64, f64)],
    sorted: &'a mut Vec<f64>,
}

impl Dual for Hypergraph<'_> {
    fn width(&self) -> usize {
        self.effective
            .iter()
            .map(|&(edge, _)| self.hyperedges[edge].0.len())
            .max()
            .unwrap_or(0)
    }

    fn update(&mut self, point: &[f64], sigma: f64, divergence: &mut [f64]) {
        let mut flows = &mut *self.flows;
        for ((&(edge, _), &mass), norm) in self
            .effective
            .iter()
            .zip(self.capacities)
            .zip(&mut *self.normalization)
        {
            let vertices = &self.hyperedges[edge].0;
            let (positive, rest) = flows.split_at_mut(vertices.len());
            let (negative, rest) = rest.split_at_mut(vertices.len());
            flows = rest;
            let origin = point[vertices[0]];
            for ((p, n), &j) in positive.iter_mut().zip(&mut *negative).zip(vertices) {
                let update = sigma * (point[j] - origin);
                *p += update;
                *n -= update;
            }
            *norm = (
                project_simplex(positive, mass, self.sorted),
                project_simplex(negative, mass, self.sorted),
            );
            for ((&p, &n), &j) in positive.iter().zip(&*negative).zip(vertices) {
                divergence[j] += norm.0 * p - norm.1 * n;
            }
        }
    }

    fn slack(&self, point: &[f64]) -> f64 {
        let mut flows = &*self.flows;
        let mut slack = 0.0;
        for ((&(edge, _), &mass), &(pos_scale, neg_scale)) in self
            .effective
            .iter()
            .zip(self.capacities)
            .zip(&*self.normalization)
        {
            let vertices = &self.hyperedges[edge].0;
            let (positive, rest) = flows.split_at(vertices.len());
            let (negative, rest) = rest.split_at(vertices.len());
            flows = rest;
            let (min, max) = vertices
                .iter()
                .map(|&j| point[j])
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), value| {
                    (lo.min(value), hi.max(value))
                });
            for ((&p, &n), &j) in positive.iter().zip(negative).zip(vertices) {
                slack += pos_scale * p * (max - point[j]) + neg_scale * n * (point[j] - min);
            }
            slack += ROUNDING * mass * (max - min);
        }
        slack
    }
}

// Project onto a nonnegative simplex. The normalization represents feasible
// weights mass * values[i] / sum(values), including after floating-point
// rounding of the projection. Centering at the maximum keeps the threshold
// accurate when the entries are clustered far from zero.
fn project_simplex(values: &mut [f64], mass: f64, sorted: &mut Vec<f64>) -> f64 {
    sorted.clear();
    sorted.extend_from_slice(values);
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let max = sorted[0];
    let mut sum = 0.0;
    let mut threshold = -mass;
    for (i, &v) in sorted.iter().enumerate() {
        let shifted = v - max;
        if shifted <= threshold {
            break;
        }
        sum += shifted;
        threshold = (sum - mass) / (i + 1) as f64;
    }
    let mut total = 0.0;
    for v in values {
        *v = ((*v - max) - threshold).max(0.0);
        total += *v;
    }
    mass / total
}
