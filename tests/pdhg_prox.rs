//! Checks of inexact TV updates and exact fit diagnostics.

use shrinkage::{GraphFusedLasso, HypergraphTotalVariation, ProximalPenalty};

#[test]
fn pdhg_trials_keep_fixed_zeros_and_agree_with_the_exact_prox() {
    let graph = GraphFusedLasso::new(4, 0.3, 0.4, vec![(0, 1, 1.0), (1, 2, 0.5), (2, 3, 1.5)])
        .unwrap()
        .with_pdhg_prox(200);
    let hypergraph = HypergraphTotalVariation::new(
        4,
        0.3,
        0.4,
        vec![(vec![0, 1, 2], 1.0), (vec![1, 2, 3], 0.5)],
    )
    .unwrap()
    .with_pdhg_prox(200);
    let input = [3.0, -4.0, 1.0, -2.0];
    let current = [0.0; 4];
    let zeroed = [false, true, false, false];
    let step = 0.7;
    for penalty in [&graph as &dyn ProximalPenalty, &hypergraph] {
        let mut exact = [0.0; 4];
        let mut trial = [0.0; 4];
        for mask in [[false; 4], zeroed] {
            penalty
                .fixed_zero()
                .unwrap()
                .prox_zeroed(&input, &mask, step, &mut exact)
                .unwrap();
            assert!(penalty.try_approximate_prox(&input, &current, &mask, step, &mut trial));
            let distance_squared = trial
                .iter()
                .zip(exact)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>();
            let displacement_squared = trial.iter().map(|z| z * z).sum::<f64>();
            assert!(distance_squared <= displacement_squared / 16.0);
            if mask[1] {
                assert_eq!(trial[1], 0.0);
            }
        }
    }
}

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn boxed_graph_pdhg_fit_reports_the_exact_mapping_at_the_iteration_limit() {
    use ndarray::{Array1, Array2};
    use shrinkage::{Gaussian, Normalization, PenalizedProblem, ProximalGradient, Termination};

    let x = Array2::eye(4);
    let y = [2.4, -0.5, 0.9, -1.2];
    let graph = GraphFusedLasso::new(4, 0.02, 0.1, vec![(0, 1, 1.0), (1, 2, 0.4), (2, 3, 1.0)])
        .unwrap()
        .with_pdhg_prox(50);
    let problem = PenalizedProblem::new(
        &x,
        Gaussian::new(&y).fit_intercept(false),
        Box::new(graph.clone()) as Box<dyn ProximalPenalty>,
    )
    .normalize(Normalization::None);
    let fit = problem
        .fit_with(
            &ProximalGradient::<Array1<f64>>::new()
                .screening(false)
                .tolerance(1e-8)
                .max_iterations(1),
        )
        .unwrap();
    assert_eq!(fit.termination(), Termination::IterationLimit);
    assert_eq!(fit.approximate_prox_steps(), 1);
    let step = fit.step_size();
    let input: Vec<_> = fit
        .coefficients()
        .iter()
        .zip(y)
        .map(|(&b, y)| b - step * (b - y) / 4.0)
        .collect();
    let mut exact = [0.0; 4];
    graph.prox(&input, step, &mut exact).unwrap();
    let mapping = fit
        .coefficients()
        .iter()
        .zip(exact)
        .map(|(b, z)| ((b - z) / step).abs())
        .fold(0.0, f64::max);
    assert!((fit.stopping_value() - mapping).abs() < 1e-14);
}

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn approximate_mapping_alone_cannot_end_a_fit() {
    use ndarray::{Array1, Array2};
    use shrinkage::{
        Gaussian, InitialPoint, Normalization, PenalizedProblem, ProximalGradient, SolverStep,
        Termination,
    };

    let x = Array2::eye(2);
    let y = [3.0, -3.0];
    let current = [4.0, -4.0];
    let penalty = GraphFusedLasso::new(2, 0.0, 0.25, vec![(0, 1, 1.0)])
        .unwrap()
        .with_pdhg_prox(1);
    let mut trial = [0.0; 2];
    assert!(penalty.try_approximate_prox(&y, &current, &[], 2.0, &mut trial));
    let tolerance = 0.68;
    assert!((current[0] - trial[0]).abs() / 2.0 < tolerance);
    let mut exact = [0.0; 2];
    penalty.prox(&y, 2.0, &mut exact).unwrap();
    assert!((current[0] - exact[0]).abs() / 2.0 > tolerance);
    assert!(!penalty.try_approximate_prox(&y, &exact, &[], 2.0, &mut trial));

    let fit = PenalizedProblem::new(&x, Gaussian::new(&y).fit_intercept(false), penalty)
        .normalize(Normalization::None)
        .fit_from_with_observer(
            &ProximalGradient::<Array1<f64>>::new()
                .initial_step(2.0)
                .tolerance(tolerance),
            InitialPoint {
                coefficients: &current,
                intercept: 0.0,
            },
            &mut |_: SolverStep<'_>| {},
        )
        .unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    assert_eq!(fit.iterations(), 1);
    assert_eq!(fit.approximate_prox_steps(), 1);
    assert!((fit.stopping_value() - (fit.coefficients()[0] - exact[0]).abs() / 2.0).abs() < 1e-14);
}

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn hypergraph_pdhg_hybrid_binomial_fit_matches_stationarity_reference() {
    use ndarray::{Array1, Array2};
    use shrinkage::{
        Binomial, HybridCoordinateDescent, Normalization, PenalizedProblem, Termination,
    };

    let x = Array2::eye(4);
    let expected: [f64; 4] = [0.8, -0.4, 0.2, -0.6];
    let subgradient = [0.025, -0.025, 0.019, -0.019];
    let y = std::array::from_fn::<_, 4, _>(|j| {
        1.0 / (1.0 + (-expected[j]).exp()) + 4.0 * subgradient[j]
    });
    let penalty = HypergraphTotalVariation::new(
        4,
        0.005,
        0.02,
        vec![(vec![0, 1, 2], 1.0), (vec![1, 2, 3], 0.7)],
    )
    .unwrap()
    .with_pdhg_prox(50);
    let fit = PenalizedProblem::new(&x, Binomial::new(&y).fit_intercept(false), penalty)
        .normalize(Normalization::None)
        .fit_with(&HybridCoordinateDescent::<Array1<f64>>::new().tolerance(1e-9))
        .unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    assert!(fit.approximate_prox_steps() > 0);
    for (coefficient, target) in fit.coefficients().iter().zip(expected) {
        assert!((coefficient - target).abs() < 1e-7);
    }
}
