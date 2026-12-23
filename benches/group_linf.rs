//! Paired PG and hybrid fits of overlapping group infinity penalties.

use std::hint::black_box;
use std::time::Instant;

use faer::{Col, Mat};
use shrinkage::{
    Gaussian, GroupLinf, HybridCoordinateDescent, HybridStep, Normalization, PenalizedProblem,
    ProximalGradient, ProximalPenalty, Termination,
};

const FEATURES: usize = 128;
const STRENGTH: f64 = 0.02;
const CORRELATION: f64 = 0.4;
const TOLERANCE: f64 = 1e-8;
const REPETITIONS: usize = 9;

fn regularization(beta: &[f64], groups: &[(Vec<usize>, f64)]) -> f64 {
    STRENGTH
        * groups
            .iter()
            .map(|(members, weight)| {
                weight * members.iter().map(|&j| beta[j].abs()).fold(0.0, f64::max)
            })
            .sum::<f64>()
}

fn main() {
    let groups: Vec<_> = (0..FEATURES)
        .step_by(4)
        .map(|start| {
            (
                (start..start + 8).map(|j| j % FEATURES).collect::<Vec<_>>(),
                1.0,
            )
        })
        .collect();
    let x = Mat::from_fn(FEATURES, FEATURES, |i, j| {
        if i == j {
            1.0
        } else if i == j + 1 {
            CORRELATION
        } else {
            0.0
        }
    });
    let optimum = Col::from_fn(FEATURES, |j| {
        let magnitude = (j / 8 % 3) as f64 / 2.0;
        if j % 2 == 0 { magnitude } else { -magnitude }
    });
    let mut subgradient = Col::<f64>::zeros(FEATURES);
    for (members, weight) in &groups {
        let &j = members
            .iter()
            .max_by(|&&i, &&j| optimum[i].abs().total_cmp(&optimum[j].abs()))
            .unwrap();
        if optimum[j] != 0.0 {
            subgradient[j] += STRENGTH * weight * optimum[j].signum();
        }
    }

    let n = FEATURES as f64;
    let mut residual = &subgradient * n;
    for j in (0..FEATURES - 1).rev() {
        residual[j] -= CORRELATION * residual[j + 1];
    }
    // At the constructed solution, the loss gradient cancels the allocated
    // subgradient of the group maxima.
    let stationarity = (x.transpose() * &residual) / n - subgradient;
    assert!(stationarity.iter().all(|value| value.abs() < 1e-14));
    let reference = residual.squared_norm_l2() / (2.0 * n)
        + regularization(optimum.try_as_col_major().unwrap().as_slice(), &groups);
    let y = &x * &optimum + residual;

    let penalty = GroupLinf::new(FEATURES, STRENGTH, groups.clone()).unwrap();
    let oracle = penalty.clone();
    let curvature = (1.0 + CORRELATION).powi(2) / n;
    let step = 1.0 / curvature;
    let pg = ProximalGradient::<Col<f64>>::new()
        .initial_step(step)
        .tolerance(TOLERANCE)
        .screening(false);
    let hybrid = HybridCoordinateDescent::<Col<f64>>::new()
        .step_policy(HybridStep::Backtracking {
            initial_curvature: Some(curvature),
            max_backtracks: 100,
        })
        .tolerance(TOLERANCE)
        .screening(false);

    let verify = |beta: &[f64]| {
        let coefficients = Col::<f64>::from_iter(beta.iter().copied());
        let residual = &x * &coefficients - &y;
        let objective = residual.squared_norm_l2() / (2.0 * n) + regularization(beta, &groups);
        assert!((objective - reference).abs() <= 1e-8);
        let input = coefficients - (x.transpose() * &residual) * (step / n);
        let mut output = [0.0; FEATURES];
        oracle
            .prox(
                input.try_as_col_major().unwrap().as_slice(),
                step,
                &mut output,
            )
            .unwrap();
        let mapping = beta
            .iter()
            .zip(output)
            .map(|(beta, output)| ((beta - output) / step).abs())
            .fold(0.0, f64::max);
        assert!(mapping <= TOLERANCE);
        (objective, mapping)
    };

    println!("solver\trepetition\tseconds\tpg_steps\tcoordinate_sweeps\tobjective\tmapping");
    // Warm up both fits, then alternate measurement order with fresh workspaces.
    for repetition in 0..=REPETITIONS {
        for use_hybrid in [repetition % 2 != 0, repetition % 2 == 0] {
            let problem = PenalizedProblem::new(
                &x,
                Gaussian::new(y.try_as_col_major().unwrap().as_slice()).fit_intercept(false),
                penalty.clone(),
            )
            .normalize(Normalization::None);
            let start = Instant::now();
            let (solver, seconds, pg_steps, sweeps, objective, mapping) = if use_hybrid {
                let fit = black_box(&problem).fit_with(&hybrid).unwrap();
                let seconds = start.elapsed().as_secs_f64();
                assert_eq!(fit.termination(), Termination::Converged);
                let (objective, mapping) = verify(fit.coefficients());
                (
                    "hybrid",
                    seconds,
                    fit.pg_steps(),
                    fit.coordinate_sweeps(),
                    objective,
                    mapping,
                )
            } else {
                let fit = black_box(&problem).fit_with(&pg).unwrap();
                let seconds = start.elapsed().as_secs_f64();
                assert_eq!(fit.termination(), Termination::Converged);
                let (objective, mapping) = verify(fit.coefficients());
                ("pg", seconds, fit.iterations(), 0, objective, mapping)
            };
            println!(
                "{solver}\t{repetition}\t{seconds:.9}\t{pg_steps}\t{sweeps}\t{objective:.14e}\t{mapping:.8e}"
            );
        }
    }
}
