//! Compare exact-cut and PDHG-assisted TV fits on Datamonger datasets.

use std::env;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

use faer::{
    Col,
    sparse::{SparseColMat, Triplet},
};
use serde_json::Value;
use shrinkage::{
    FitError, Gaussian, GraphFusedLasso, HybridCoordinateDescent, HybridFit,
    HypergraphTotalVariation, Normalization, PenalizedProblem, Problem, ProximalGradient,
    ProximalPenalty, Solver, Termination,
};

const TOLERANCE: f64 = 1e-5;
const PDHG_ITERATIONS: usize = 50;

type Design = SparseColMat<usize, f64>;

struct Case {
    response: Vec<f64>,
    edges: Vec<(Vec<usize>, f64)>,
    l1: f64,
    fusion: f64,
}

fn row_scale(j: usize) -> f64 {
    if j % 5 == 0 { 0.75 } else { 1.0 }
}

impl Case {
    fn read(path: &Path) -> Self {
        let reader = BufReader::new(File::open(path).unwrap());
        let mut data: Value = serde_json::from_reader(reader).unwrap();
        let mut take = |key| data.as_object_mut().unwrap().remove(key).unwrap();
        Self {
            response: serde_json::from_value(take("response")).unwrap(),
            edges: serde_json::from_value(take("edges")).unwrap(),
            l1: take("l1").as_f64().unwrap(),
            fusion: take("fusion").as_f64().unwrap(),
        }
    }

    fn design(&self) -> (Design, Vec<f64>) {
        let n = self.response.len();
        let mut matrix = Vec::with_capacity(n);
        let y = self
            .response
            .iter()
            .enumerate()
            .map(|(j, &value)| {
                let scale = row_scale(j);
                matrix.push(Triplet::new(j, j, scale));
                scale * value
            })
            .collect();
        (Design::try_new_from_triplets(n, n, &matrix).unwrap(), y)
    }

    // Recompute the primal objective and full mapping at step n directly
    // from the weighted model and a separate exact proximal evaluation.
    fn verify(&self, beta: &[f64], exact: &impl ProximalPenalty, n: f64) -> (f64, f64) {
        let loss: f64 = self
            .response
            .iter()
            .zip(beta)
            .enumerate()
            .map(|(j, (y, b))| 0.5 * (row_scale(j) * (y - b)).powi(2))
            .sum();
        let l1: f64 = beta.iter().map(|b| b.abs()).sum();
        let tv: f64 = self
            .edges
            .iter()
            .map(|(edge, weight)| {
                let (lo, hi) = edge
                    .iter()
                    .map(|&j| beta[j])
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), b| {
                        (lo.min(b), hi.max(b))
                    });
                weight * (hi - lo)
            })
            .sum();
        let input: Vec<_> = self
            .response
            .iter()
            .zip(beta)
            .enumerate()
            .map(|(j, (y, &b))| b - row_scale(j).powi(2) * (b - y))
            .collect();
        let mut point = vec![0.0; beta.len()];
        exact.prox(&input, n, &mut point).unwrap();
        let stationarity = beta
            .iter()
            .zip(point)
            .map(|(b, z)| (b - z).abs())
            .fold(0.0, f64::max);
        ((loss + self.l1 * l1 + self.fusion * tv) / n, stationarity)
    }
}

fn benchmark<P>(name: &str, case: &Case, penalties: [P; 2], repetitions: usize)
where
    P: Clone + ProximalPenalty,
    for<'a> HybridCoordinateDescent<Col<f64>>:
        Solver<Problem<&'a Design, Gaussian<'a>>, P, Fit = HybridFit, Error = FitError>,
{
    let (design, y) = case.design();
    let n = y.len() as f64;
    let datafit = Gaussian::new(&y).fit_intercept(false);
    let pg = ProximalGradient::<Col<f64>>::new()
        .initial_step(n)
        .tolerance(TOLERANCE / n)
        .screening(false);
    let hybrid = HybridCoordinateDescent::<Col<f64>>::new()
        .tolerance(TOLERANCE / n)
        .screening(false);
    eprintln!(
        "{name} observations={} vertices={} edges={} incidences={}",
        y.len(),
        case.response.len(),
        case.edges.len(),
        case.edges.iter().map(|(e, _)| e.len()).sum::<usize>()
    );
    let oracle = penalties[0].clone();
    let mut reference = None;
    // The first pass warms up both implementations, then alternate order.
    for repetition in 0..=repetitions {
        for hybrid_fit in [false, true] {
            for index in [repetition % 2, 1 - repetition % 2] {
                let problem = PenalizedProblem::new(&design, datafit, penalties[index].clone())
                    .normalize(Normalization::None);
                let solver = if hybrid_fit { "hybrid" } else { "pg" };
                let prox = if index == 0 { "exact" } else { "pdhg" };
                let start = Instant::now();
                let (seconds, iterations, pg_steps, approximate, objective, stationarity, status) =
                    if hybrid_fit {
                        let fit = problem.fit_with(&hybrid).unwrap();
                        let seconds = start.elapsed().as_secs_f64();
                        let (objective, stationarity) = case.verify(fit.coefficients(), &oracle, n);
                        (
                            seconds,
                            fit.iterations(),
                            fit.pg_steps(),
                            fit.approximate_prox_steps(),
                            objective,
                            stationarity,
                            fit.termination(),
                        )
                    } else {
                        let fit = problem.fit_with(&pg).unwrap();
                        let seconds = start.elapsed().as_secs_f64();
                        let (objective, stationarity) = case.verify(fit.coefficients(), &oracle, n);
                        (
                            seconds,
                            fit.iterations(),
                            fit.iterations(),
                            fit.approximate_prox_steps(),
                            objective,
                            stationarity,
                            fit.termination(),
                        )
                    };
                println!(
                    "{name}\t{solver}\t{prox}\t{repetition}\t{seconds:.9}\t{iterations}\t{pg_steps}\t{approximate}\t{objective:.14e}\t{stationarity:.8e}\t{status:?}"
                );
                assert_eq!(status, Termination::Converged);
                assert!(stationarity <= TOLERANCE);
                assert!((objective - *reference.get_or_insert(objective)).abs() <= 1e-8);
            }
        }
    }
}

fn main() {
    let Some(directory) = env::var_os("SHRINKAGE_TV_BENCH_DATA") else {
        eprintln!("Set SHRINKAGE_TV_BENCH_DATA to the output of benches/tv_pdhg/prepare.py");
        return;
    };
    let directory = Path::new(&directory);
    let repetitions = env::var("SHRINKAGE_TV_BENCH_REPS").map_or(3, |value| value.parse().unwrap());
    let selected = env::var("SHRINKAGE_TV_BENCH_CASE").ok();
    println!(
        "dataset\tsolver\tprox\trepetition\tseconds\titerations\tpg_steps\tapproximate_steps\tobjective\tstationarity\ttermination"
    );
    for name in ["largest", "walmart"] {
        if selected.as_ref().is_some_and(|selected| selected != name) {
            continue;
        }
        let case = Case::read(&directory.join(format!("{name}.json")));
        let p = case.response.len();
        let n = p as f64;
        if name == "largest" {
            let edges = case
                .edges
                .iter()
                .map(|(members, weight)| {
                    let &[i, j] = members.as_slice() else {
                        panic!("Expected graph edges");
                    };
                    (i, j, *weight)
                })
                .collect();
            let exact = GraphFusedLasso::new(p, case.l1 / n, case.fusion / n, edges).unwrap();
            let approximate = exact.clone().with_pdhg_prox(PDHG_ITERATIONS);
            benchmark(name, &case, [exact, approximate], repetitions);
        } else {
            let exact =
                HypergraphTotalVariation::new(p, case.l1 / n, case.fusion / n, case.edges.clone())
                    .unwrap();
            let approximate = exact.clone().with_pdhg_prox(PDHG_ITERATIONS);
            benchmark(name, &case, [exact, approximate], repetitions);
        }
    }
}
