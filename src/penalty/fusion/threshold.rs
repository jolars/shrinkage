//! Recursive threshold cuts with exact integer capacities.

use num_bigint::BigInt;

use crate::FitError;

use super::{Capacity, Dyadic, Flow, cut_scale, level, root};

#[derive(Clone, Debug)]
pub(in crate::penalty) struct Workspace {
    small: Flow<i128>,
    wide: Flow<BigInt>,
}

pub(in crate::penalty) enum Form {
    Range { l1: f64 },
    MaxMagnitude,
}

impl Default for Workspace {
    fn default() -> Self {
        Self {
            small: Flow::new(),
            wide: Flow::new(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Range,
    Maximum,
    NegativeMinimum,
}

#[derive(Clone)]
struct Term {
    members: Vec<usize>,
    mass: usize,
    kind: Kind,
}

impl Term {
    fn auxiliary(&self) -> usize {
        match self.kind {
            Kind::Range => 2 * usize::from(self.members.len() > 2),
            Kind::Maximum | Kind::NegativeMinimum => 1,
        }
    }

    fn add_cut<T: Capacity>(
        &self,
        flow: &mut Flow<T>,
        local: &[usize],
        source: usize,
        next: &mut usize,
        capacity: T,
    ) {
        let vertices = self.members.iter().map(|&j| local[j]);
        match self.kind {
            Kind::Range => flow.range(vertices, next, capacity),
            Kind::Maximum => {
                let sink = source + 1;
                flow.edge(*next, sink, capacity.clone());
                for j in vertices {
                    flow.edge(j, *next, capacity.clone());
                }
                *next += 1;
            }
            Kind::NegativeMinimum => {
                // A constant offset of one capacity represents the negative
                // minimum by charging every cut except an all-selected edge.
                flow.edge(source, *next, capacity.clone());
                for j in vertices {
                    flow.edge(*next, j, capacity.clone());
                }
                *next += 1;
            }
        }
    }

    fn split(self, high: impl Fn(usize) -> bool, upper: &mut Vec<Self>, lower: &mut Vec<Self>) {
        let (hi, lo): (Vec<_>, Vec<_>) = self.members.into_iter().partition(|&j| high(j));
        if lo.is_empty() {
            upper.push(Self {
                members: hi,
                ..self
            });
        } else if hi.is_empty() {
            lower.push(Self {
                members: lo,
                ..self
            });
        } else {
            if self.kind != Kind::NegativeMinimum {
                upper.push(Self {
                    members: hi,
                    mass: self.mass,
                    kind: Kind::Maximum,
                });
            }
            if self.kind != Kind::Maximum {
                lower.push(Self {
                    members: lo,
                    mass: self.mass,
                    kind: Kind::NegativeMinimum,
                });
            }
        }
    }
}

impl Workspace {
    pub(in crate::penalty) fn prox<'a>(
        &mut self,
        input: &[f64],
        zeroed: &[bool],
        step: f64,
        form: Form,
        groups: impl ExactSizeIterator<Item = (&'a [usize], f64)>,
        output: &mut [f64],
    ) -> Result<(), FitError> {
        let (l1, magnitudes) = match form {
            Form::Range { l1 } => (l1, false),
            Form::MaxMagnitude => (0.0, true),
        };
        let fixed = |j| zeroed.get(j).copied().unwrap_or(false);
        let mut free = Vec::with_capacity(input.len());
        let mut position = vec![0; input.len()];
        let mut values = Vec::with_capacity(input.len());
        for (j, &value) in input.iter().enumerate() {
            if !fixed(j) {
                position[j] = free.len();
                free.push(j);
                let level = if magnitudes { value.abs() } else { value };
                values.push(Dyadic::product(level, 1.0));
            }
        }
        output.fill(0.0);
        if free.is_empty() {
            return Ok(());
        }
        let mut masses = Vec::with_capacity(groups.len());
        let mut terms = Vec::with_capacity(groups.len());
        let mut has_boundary = false;
        for (members, weight) in groups {
            let active: Vec<_> = members
                .iter()
                .copied()
                .filter(|&j| !fixed(j))
                .map(|j| position[j])
                .collect();
            if active.is_empty() {
                continue;
            }
            let mixed = active.len() != members.len();
            has_boundary |= mixed;
            terms.push(Term {
                members: active,
                mass: masses.len(),
                kind: if magnitudes || mixed {
                    Kind::Maximum
                } else {
                    Kind::Range
                },
            });
            masses.push(Dyadic::product(weight, step));
        }
        let threshold = Dyadic::product(l1, step);
        let dyadics = values
            .iter()
            .copied()
            .chain([threshold])
            .chain(masses.iter().copied());
        let (unit, fits_i128) = cut_scale(dyadics, values.len(), masses.len());
        let domain = if magnitudes {
            Domain::Magnitude
        } else if has_boundary {
            Domain::GroundedRange
        } else {
            Domain::SignedRange
        };
        let problem = Problem {
            values,
            masses,
            terms,
            free,
            threshold,
            domain,
            unit,
        };
        if fits_i128 {
            problem.solve(&mut self.small, input, output)
        } else {
            problem.solve(&mut self.wide, input, output)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Domain {
    SignedRange,
    GroundedRange,
    Magnitude,
}

struct Problem {
    values: Vec<Dyadic>,
    masses: Vec<Dyadic>,
    terms: Vec<Term>,
    free: Vec<usize>,
    threshold: Dyadic,
    domain: Domain,
    unit: i32,
}

impl Problem {
    fn solve<T: Capacity>(
        self,
        flow: &mut Flow<T>,
        input: &[f64],
        output: &mut [f64],
    ) -> Result<(), FitError> {
        let values: Vec<T> = self.values.iter().map(|x| x.encode(self.unit)).collect();
        let masses: Vec<T> = self.masses.iter().map(|x| x.encode(self.unit)).collect();
        let threshold: T = self.threshold.encode(self.unit);
        let mut write = |vertices: &[usize], numerator: T, count| {
            let value = level(numerator.into(), count, self.unit)?;
            for &j in vertices {
                let feature = self.free[j];
                output[feature] += if self.domain == Domain::Magnitude {
                    value.copysign(input[feature])
                } else {
                    value
                };
            }
            Ok(())
        };
        match self.domain {
            Domain::Magnitude => threshold_cuts(
                values,
                self.terms,
                &masses,
                flow,
                |vertices, numerator, count| write(vertices, numerator.max(T::zero()), count),
            ),
            Domain::GroundedRange => {
                // At positive thresholds a fixed zero is on the sink side. A
                // mixed edge then charges its mass if any free member is selected.
                let positive = values
                    .iter()
                    .map(|v| v.clone() - threshold.clone())
                    .collect();
                threshold_cuts(
                    positive,
                    self.terms.clone(),
                    &masses,
                    flow,
                    |vertices, numerator, count| write(vertices, numerator.max(T::zero()), count),
                )?;
                let reflected = values.into_iter().map(|v| -v - threshold.clone()).collect();
                threshold_cuts(
                    reflected,
                    self.terms,
                    &masses,
                    flow,
                    |vertices, numerator, count| write(vertices, -numerator.max(T::zero()), count),
                )
            }
            Domain::SignedRange => threshold_cuts(
                values,
                self.terms,
                &masses,
                flow,
                |vertices, numerator, count| {
                    let shrinkage = threshold.clone() * T::from(count as i128);
                    let shrunk = (numerator.abs() - shrinkage).max(T::zero()) * numerator.signum();
                    write(vertices, shrunk, count)
                },
            ),
        }
    }
}

#[derive(Default)]
struct Component {
    vertices: Vec<usize>,
    terms: Vec<Term>,
}

fn components(n: usize, terms: Vec<Term>) -> Vec<Component> {
    let mut parent: Vec<_> = (0..n).collect();
    for term in &terms {
        let first = term.members[0];
        for &j in &term.members[1..] {
            let a = root(&mut parent, first);
            let b = root(&mut parent, j);
            parent[a.max(b)] = a.min(b);
        }
    }
    let mut components: Vec<_> = (0..n).map(|_| Component::default()).collect();
    for j in 0..n {
        components[root(&mut parent, j)].vertices.push(j);
    }
    for term in terms {
        let id = root(&mut parent, term.members[0]);
        components[id].terms.push(term);
    }
    components.retain(|component| !component.vertices.is_empty());
    components
}

fn threshold_cuts<T: Capacity>(
    mut adjusted: Vec<T>,
    terms: Vec<Term>,
    masses: &[T],
    flow: &mut Flow<T>,
    mut write: impl FnMut(&[usize], T, usize) -> Result<(), FitError>,
) -> Result<(), FitError> {
    let mut local = vec![0; adjusted.len()];
    let mut stack = components(adjusted.len(), terms);
    while let Some(Component {
        vertices,
        mut terms,
    }) = stack.pop()
    {
        terms.retain(|term| {
            if let [j] = term.members.as_slice() {
                match term.kind {
                    Kind::Range => (),
                    Kind::Maximum => adjusted[*j] -= &masses[term.mass],
                    Kind::NegativeMinimum => adjusted[*j] += &masses[term.mass],
                }
                false
            } else {
                true
            }
        });
        if terms.is_empty() {
            for j in vertices {
                write(&[j], adjusted[j].clone(), 1)?;
            }
            continue;
        }
        let size = vertices.len();
        let count = T::from(size as i128);
        let mut numerator = T::zero();
        for &j in &vertices {
            numerator += &adjusted[j];
        }
        // At a common level the one-sided terms have slopes +mass and -mass.
        // This numerator makes the all-in and all-out cuts have equal cost.
        for term in &terms {
            match term.kind {
                Kind::Range => (),
                Kind::Maximum => numerator -= &masses[term.mass],
                Kind::NegativeMinimum => numerator += &masses[term.mass],
            }
        }
        let mut next_auxiliary = size + 2;
        flow.reset(next_auxiliary + terms.iter().map(Term::auxiliary).sum::<usize>());
        for (index, &j) in vertices.iter().enumerate() {
            local[j] = index;
            let demand = adjusted[j].clone() * count.clone() - numerator.clone();
            if demand.is_positive() {
                flow.edge(size, index, demand);
            } else if demand.is_negative() {
                flow.edge(index, size + 1, -demand);
            }
        }
        for term in &terms {
            let capacity = masses[term.mass].clone() * count.clone();
            term.add_cut(flow, &local, size, &mut next_auxiliary, capacity);
        }
        flow.cut(size, size + 1);
        let on_high_side = |j: usize| flow.reached(local[j]);
        // The source-reachable cut is the smallest minimizer. If pooling
        // attains the cut minimum, this cut excludes every coefficient vertex.
        if !vertices.iter().copied().any(on_high_side) {
            write(&vertices, numerator, size)?;
            continue;
        }
        let (high, low): (Vec<_>, Vec<_>) = vertices.into_iter().partition(|&j| on_high_side(j));
        debug_assert!(!low.is_empty());
        let mut upper = Component {
            vertices: high,
            terms: Vec::new(),
        };
        let mut lower = Component {
            vertices: low,
            terms: Vec::new(),
        };
        for term in terms {
            term.split(on_high_side, &mut upper.terms, &mut lower.terms);
        }
        stack.push(upper);
        stack.push(lower);
    }
    Ok(())
}
