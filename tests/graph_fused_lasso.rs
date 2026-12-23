//! Validation, cut certificates, and fit comparisons for weighted graph fusion.

use shrinkage::{
    ChainFusedLasso, ClusteredLasso, FixedZeroPenalty, GapSafePenalty, GraphFusedLasso, Penalty,
    ProximalPenalty,
};

fn close(left: &[f64], right: &[f64], tolerance: f64) {
    for (&a, &b) in left.iter().zip(right) {
        assert!(
            (a - b).abs() <= tolerance,
            "{left:?} differs from {right:?}"
        );
    }
}

#[test]
fn graph_prox_agrees_with_specialized_penalties() {
    let weights = vec![0.25, 1.5, 0.0, 0.75];
    let chain = ChainFusedLasso::new(0.13, 0.6).with_weights(weights.clone());
    let graph_chain = GraphFusedLasso::new(
        5,
        0.13,
        0.6,
        weights
            .into_iter()
            .enumerate()
            .map(|(i, w)| (i + 1, i, w))
            .collect(),
    )
    .unwrap();
    let complete = ClusteredLasso::new(0.13, 0.6);
    let graph_complete = GraphFusedLasso::new(
        5,
        0.13,
        0.6,
        (0..5)
            .flat_map(|i| (i + 1..5).map(move |j| (i, j, 1.0)))
            .collect(),
    )
    .unwrap();
    for seed in 0..50 {
        let input: Vec<_> = (0..5)
            .map(|j| ((seed * (j + 1) * 13 + 19 * j) % 31) as f64 / 7.0 - 2.0)
            .collect();
        for (reference, graph) in [
            (&chain as &dyn ProximalPenalty, &graph_chain),
            (&complete as &dyn ProximalPenalty, &graph_complete),
        ] {
            assert!(
                (reference.value(&input).unwrap() - graph.value(&input).unwrap()).abs() < 1e-12
            );
            for step in [0.025, 0.25, 1.0, 4.0] {
                let mut expected = [0.0; 5];
                let mut actual = [0.0; 5];
                reference.prox(&input, step, &mut expected).unwrap();
                graph.prox(&input, step, &mut actual).unwrap();
                close(&actual, &expected, 1e-12);
            }
        }
    }
}

#[test]
fn checks_all_cuts_with_error_bounds() {
    let edges = vec![(0, 1, 1.0), (1, 2, 0.5), (2, 0, 0.25), (1, 0, 0.25)];
    for l1 in [0.0, 0.25, 0.5] {
        let graph = GraphFusedLasso::new(4, l1, 1.0, edges.clone()).unwrap();
        for a in -8..=8 {
            for b in -8..=8 {
                let correlations = [a as f64 / 4.0, b as f64 / 4.0, -(a + b) as f64 / 4.0, 0.0];
                for errors in [[0.0; 4], [0.0, 0.25, 0.0, 0.0]] {
                    let expected = (0_u32..16).all(|mask| {
                        let selected = |j| mask & (1_u32 << j) != 0_u32;
                        let signed = (0..4)
                            .filter(|&j| selected(j))
                            .map(|j| correlations[j])
                            .sum::<f64>();
                        let error = (0..4)
                            .filter(|&j| selected(j))
                            .map(|j| errors[j])
                            .sum::<f64>();
                        let budget = l1 * f64::from(mask.count_ones())
                            + edges
                                .iter()
                                .filter(|&&(i, j, _)| selected(i) != selected(j))
                                .map(|&(_, _, w)| w)
                                .sum::<f64>();
                        signed.abs() + error <= budget
                    });
                    assert_eq!(
                        graph.dual_feasible(&correlations, &errors).unwrap(),
                        expected
                    );
                }
            }
        }
    }
}

#[test]
fn validates_inputs_and_keeps_fixed_zero_edge_costs() {
    assert!(GraphFusedLasso::new(2, 0.0, 0.0, vec![(0, 0, 0.0)]).is_err());
    assert!(GraphFusedLasso::new(2, 0.0, 0.0, vec![(0, 2, 0.0)]).is_err());
    assert!(GraphFusedLasso::new(2, 0.0, 0.0, vec![(0, 1, f64::NAN)]).is_err());
    let graph =
        GraphFusedLasso::new(4, 0.25, 1.0, vec![(0, 1, 0.25), (1, 0, 0.5), (1, 2, 1.0)]).unwrap();
    let mut output = [0.0; 4];
    assert!(graph.prox(&[0.0; 3], 1.0, &mut output).is_err());
    graph
        .prox_zeroed(
            &[20.0, 2.5, 0.0, -2.0],
            &[true, false, false, false],
            1.0,
            &mut output,
        )
        .unwrap();
    // For the free pair, the first coefficient pays an additional 0.75
    // and both coefficients pool at the minimizer of the restricted quadratic.
    close(&output, &[0.0, 0.625, 0.625, -1.75], 1e-12);
}

#[cfg(feature = "faer_v0_24")]
#[test]
fn gaussian_and_binomial_hybrids_match_reference_paths() {
    use faer::{Col, Mat};
    use shrinkage::{
        Binomial, Gaussian, HybridCoordinateDescent, Normalization, PenalizedProblem,
        ProximalGradient, Termination,
    };
    let x = Mat::from_fn(24, 4, |i, j| (((i + 1) * (j + 5) * 17) % 29) as f64 / 11.0);
    let y: Vec<_> = (0..24).map(|i| ((i * 13) % 19) as f64 / 4.0).collect();
    let labels: Vec<_> = (0..24).map(|i| f64::from((i * 13) % 19 > 8)).collect();
    let weights = vec![1.0, 0.25, 0.75];
    let graph =
        GraphFusedLasso::new(4, 0.03, 0.05, vec![(0, 1, 1.0), (1, 2, 0.25), (2, 3, 0.75)]).unwrap();
    let triangle =
        GraphFusedLasso::new(4, 0.02, 0.06, vec![(0, 1, 1.0), (1, 2, 0.4), (0, 2, 0.75)]).unwrap();
    let chain = ChainFusedLasso::new(0.03, 0.05).with_weights(weights);
    let pg = ProximalGradient::<Col<f64>>::new().tolerance(1e-9);
    let hybrid = HybridCoordinateDescent::<Col<f64>>::new().tolerance(1e-9);
    macro_rules! compare {
        ($data:expr) => {{
            let p = PenalizedProblem::new(&x, $data, graph.clone())
                .normalize(Normalization::Standardize);
            let q = PenalizedProblem::new(&x, $data, chain.clone())
                .normalize(Normalization::Standardize);
            let reference = q.fit_with(&pg).unwrap();
            let fit = p.fit_with(&hybrid).unwrap();
            assert_eq!(fit.termination(), Termination::Converged);
            assert!((reference.objective() - fit.objective()).abs() < 1e-9);
            close(
                &reference.predict(&x).unwrap(),
                &fit.predict(&x).unwrap(),
                1e-6,
            );
            let complete = GraphFusedLasso::new(
                4,
                0.03,
                0.05,
                (0..4)
                    .flat_map(|i| (i + 1..4).map(move |j| (i, j, 1.0)))
                    .collect(),
            )
            .unwrap();
            let complete_fit = PenalizedProblem::new(&x, $data, complete)
                .normalize(Normalization::Standardize)
                .fit_with(&hybrid)
                .unwrap();
            let clustered_fit = PenalizedProblem::new(&x, $data, ClusteredLasso::new(0.03, 0.05))
                .normalize(Normalization::Standardize)
                .fit_with(&hybrid)
                .unwrap();
            assert_eq!(complete_fit.termination(), Termination::Converged);
            assert!((complete_fit.objective() - clustered_fit.objective()).abs() < 1e-9);
            close(
                &complete_fit.predict(&x).unwrap(),
                &clustered_fit.predict(&x).unwrap(),
                1e-6,
            );
            let path = p
                .fit_path_with(&hybrid, vec![graph.clone(), triangle.clone()])
                .unwrap();
            let cold = PenalizedProblem::new(&x, $data, triangle.clone())
                .normalize(Normalization::Standardize)
                .fit_with(&pg)
                .unwrap();
            let actual = &path.fits()[1];
            assert_eq!(actual.termination(), Termination::Converged);
            assert!((actual.objective() - cold.objective()).abs() < 1e-9);
        }};
    }
    compare!(Gaussian::new(&y));
    compare!(Binomial::new(&labels));
}

#[test]
fn cyclic_prox_has_an_independent_stationarity_certificate() {
    // The edge subgradients in edge order are 0.01, 0.02, -0.015, -0.01.
    // The first edge ties and the last coefficient uses an interior L1 subgradient.
    let penalty = cycle();
    let input = std::array::from_fn::<_, 4, _>(|j| POINT[j] + 0.7 * SUBGRADIENT[j]);
    let mut output = [0.0; 4];
    penalty.prox(&input, 0.7, &mut output).unwrap();
    close(&output, &POINT, 1e-12);
}

const POINT: [f64; 4] = [1.0, 1.0, -0.5, 0.0];
const SUBGRADIENT: [f64; 4] = [0.045, 0.03, -0.065, 0.01];

fn cycle() -> GraphFusedLasso {
    GraphFusedLasso::new(
        4,
        0.02,
        1.0,
        vec![(0, 1, 0.03), (1, 2, 0.02), (2, 0, 0.015), (2, 3, 0.01)],
    )
    .unwrap()
}

#[cfg(feature = "faer_v0_24")]
#[test]
fn gaussian_and_binomial_fits_match_independent_stationarity_certificates() {
    use faer::{Col, Mat};
    use shrinkage::{
        Binomial, Gaussian, HybridCoordinateDescent, Normalization, PenalizedProblem, Termination,
    };
    let design = Mat::identity(4, 4);
    let gaussian = std::array::from_fn::<_, 4, _>(|j| POINT[j] + 4.0 * SUBGRADIENT[j]);
    let binomial =
        std::array::from_fn::<_, 4, _>(|j| 1.0 / (1.0 + (-POINT[j]).exp()) + 4.0 * SUBGRADIENT[j]);
    let solver = HybridCoordinateDescent::<Col<f64>>::new().tolerance(1e-10);
    let fit = PenalizedProblem::new(
        &design,
        Gaussian::new(&gaussian).fit_intercept(false),
        cycle(),
    )
    .normalize(Normalization::None)
    .fit_with(&solver)
    .unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    close(fit.coefficients(), &POINT, 1e-7);
    let fit = PenalizedProblem::new(
        &design,
        Binomial::new(&binomial).fit_intercept(false),
        cycle(),
    )
    .normalize(Normalization::None)
    .fit_with(&solver)
    .unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    close(fit.coefficients(), &POINT, 1e-7);
}

#[cfg(feature = "faer_v0_24")]
#[test]
fn explicit_cross_validation_matches_cold_fold_fits() {
    use faer::{Col, Mat};
    use shrinkage::{
        CrossValidation, FoldAssignments, Gaussian, HybridCoordinateDescent, PenalizedProblem,
    };
    let x = Mat::from_fn(24, 4, |i, j| ((i * (j + 5)) % 23) as f64 / 7.0);
    let y: Vec<_> = (0..24).map(|i| (i * 13 % 19) as f64 / 4.0).collect();
    let solver = HybridCoordinateDescent::<Col<f64>>::new().tolerance(1e-9);
    let cv = CrossValidation::new(FoldAssignments::kfold(24, 3, 42).unwrap());
    let problem = PenalizedProblem::new(&x, Gaussian::new(&y), cycle());
    let result = problem
        .cross_validate_path_with(&solver, vec![cycle(), cycle()], &cv)
        .unwrap();
    for fold in result.folds() {
        let rows: Vec<_> = (0..24)
            .filter(|i| !fold.validation_rows().contains(i))
            .collect();
        let train_x = Mat::from_fn(rows.len(), x.ncols(), |i, j| x[(rows[i], j)]);
        let train_y: Vec<_> = rows.iter().map(|&i| y[i]).collect();
        let cold = PenalizedProblem::new(&train_x, Gaussian::new(&train_y), cycle())
            .fit_with(&solver)
            .unwrap();
        for fit in fold.path().fits() {
            close(fit.coefficients(), cold.coefficients(), 1e-7);
        }
    }
}

#[cfg(feature = "faer_v0_24")]
#[test]
fn csc_gaussian_matches_the_cyclic_stationarity_certificate() {
    use shrinkage::{
        Gaussian, HybridCoordinateDescent, Normalization, PenalizedProblem, Termination,
    };
    let x = faer::sparse::SparseColMat::<usize, f64>::try_new_from_triplets(
        4,
        4,
        &std::array::from_fn::<_, 4, _>(|j| faer::sparse::Triplet::new(j, j, 1.0)),
    )
    .unwrap();
    let y = std::array::from_fn::<_, 4, _>(|j| POINT[j] + 4.0 * SUBGRADIENT[j]);
    let solver = HybridCoordinateDescent::<faer::Col<f64>>::new().tolerance(1e-10);
    let fit = PenalizedProblem::new(&x, Gaussian::new(&y).fit_intercept(false), cycle())
        .normalize(Normalization::None)
        .fit_with(&solver)
        .unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    close(fit.coefficients(), &POINT, 1e-7);
}

fn epigraph_fixture() -> serde_json::Value {
    serde_json::from_str(include_str!("graph_fused_lasso_reference.json")).unwrap()
}

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap()
}

fn fixture_penalty(reference: &serde_json::Value, case: &serde_json::Value) -> GraphFusedLasso {
    GraphFusedLasso::new(
        5,
        case["l1"].as_f64().unwrap(),
        case["fusion"].as_f64().unwrap(),
        serde_json::from_value(reference["edges"].clone()).unwrap(),
    )
    .unwrap()
}

#[test]
fn prox_matches_independent_epigraph_qps() {
    let reference = epigraph_fixture();
    let input = numbers(&reference["y"]);
    let mut output = [0.0; 5];
    for case in &reference["cases"].as_array().unwrap()[..2] {
        let penalty = fixture_penalty(&reference, case);
        if case["kind"] == "fixed_zero" {
            penalty
                .prox_zeroed(
                    &input,
                    &[false, true, false, false, false],
                    0.7,
                    &mut output,
                )
                .unwrap();
        } else {
            penalty.prox(&input, 0.7, &mut output).unwrap();
        }
        close(&output, &numbers(&case["beta"]), 1e-7);
    }
}

#[cfg(feature = "faer_v0_24")]
#[test]
fn fits_match_independent_epigraph_objectives() {
    use faer::{Col, Mat};
    use shrinkage::{
        Binomial, Gaussian, HybridCoordinateDescent, Normalization, PenalizedProblem, Termination,
    };
    let reference = epigraph_fixture();
    let rows = reference["x"].as_array().unwrap();
    let x = Mat::from_fn(5, 5, |i, j| rows[i][j].as_f64().unwrap());
    let solver = HybridCoordinateDescent::<Col<f64>>::new().tolerance(1e-9);
    for case in &reference["cases"].as_array().unwrap()[2..] {
        let penalty = fixture_penalty(&reference, case);
        let fit = if case["kind"] == "gaussian" {
            PenalizedProblem::new(
                &x,
                Gaussian::new(&numbers(&reference["y"])).fit_intercept(false),
                penalty,
            )
            .normalize(Normalization::None)
            .fit_with(&solver)
            .unwrap()
        } else {
            PenalizedProblem::new(
                &x,
                Binomial::new(&numbers(&reference["labels"])).fit_intercept(false),
                penalty,
            )
            .normalize(Normalization::None)
            .fit_with(&solver)
            .unwrap()
        };
        assert_eq!(fit.termination(), Termination::Converged);
        assert!((fit.objective() - case["objective"].as_f64().unwrap()).abs() < 1e-8);
        let expected = Col::from_iter(numbers(&case["beta"]));
        close(
            &fit.predict(&x).unwrap(),
            (&x * &expected).try_as_col_major().unwrap().as_slice(),
            1e-5,
        );
    }
}

#[test]
fn disconnected_components_keep_their_own_numerical_scale() {
    let graph = GraphFusedLasso::new(
        5,
        0.0,
        1.0,
        vec![(0, 1, 1e308), (1, 2, 1e308), (3, 4, 0.25)],
    )
    .unwrap();
    let mut output = [0.0; 5];
    graph
        .prox(&[1e308, -1e308, 1e-100, 1.0, 0.0], 1.0, &mut output)
        .unwrap();
    for &value in &output[..3] {
        assert!((value / 1e-100 - 1.0 / 3.0).abs() < 1e-15, "{output:?}");
    }
    close(&output[3..], &[0.75, 0.25], 1e-15);
}

#[test]
fn graph_prox_preserves_mixed_scale_demands_and_crossing_shifts() {
    let m = 2.0_f64.powi(54);
    for (input, weights, expected) in [
        ([m, -m, 1.0], [2.0 * m, 0.25], [0.125, 0.125, 0.75]),
        ([4.0 * m, 1.0, -4.0 * m], [m, m], [3.0 * m, 1.0, -3.0 * m]),
    ] {
        let graph = GraphFusedLasso::new(3, 0.0, 1.0, vec![(0, 1, weights[0]), (1, 2, weights[1])])
            .unwrap();
        let mut output = [0.0; 3];
        graph.prox(&input, 1.0, &mut output).unwrap();
        assert_eq!(output, expected);
    }
}

#[test]
fn graph_prox_preserves_cancellation_when_the_sum_overflows() {
    let a = 2.0_f64.powi(1022);
    let edges = (0..7)
        .flat_map(|i| (i + 1..7).map(move |j| (i, j, 3.0 * a)))
        .collect();
    let graph = GraphFusedLasso::new(7, 0.0, 1.0, edges).unwrap();
    let mut output = [0.0; 7];
    graph
        .prox(
            &[3.0 * a, 3.0 * a, -3.0 * a, -a, -a, -a, 1.0],
            1.0,
            &mut output,
        )
        .unwrap();
    assert_eq!(output, [1.0 / 7.0; 7]);
}

#[test]
fn graph_fixed_zeros_preserve_small_crossing_weights_and_ignore_fixed_inputs() {
    for (l1, weight, parallel, input) in [
        (1e16, 1.0, true, [0.0, 1e16 + 2.0]),
        (1e307, 1e307, false, [f64::MAX, 1.0]),
    ] {
        let mut edges = vec![(0, 1, weight)];
        if parallel {
            edges.push((1, 0, weight));
        }
        let graph = GraphFusedLasso::new(2, l1, 1.0, edges).unwrap();
        let mut output = [0.0; 2];
        graph
            .prox_zeroed(&input, &[true, false], 1.0, &mut output)
            .unwrap();
        assert_eq!(output, [0.0; 2]);
    }
}

#[test]
fn graph_dual_checks_use_the_evaluated_edge_capacities() {
    let graph = GraphFusedLasso::new(2, 0.0, 0.1, vec![(0, 1, 0.7); 3]).unwrap();
    assert!(graph.value(&[1.0, 0.0]).unwrap() < 0.21);
    assert!(!graph.dual_feasible(&[0.21, -0.21], &[0.0; 2]).unwrap());
    let unit = f64::from_bits(1);
    let graph = GraphFusedLasso::new(2, 0.0, 0.6, vec![(0, 1, 2.0 * unit); 5]).unwrap();
    assert!(
        graph
            .dual_feasible(&[5.0 * unit, -5.0 * unit], &[0.0; 2])
            .unwrap()
    );
    assert!(
        !graph
            .dual_feasible(&[6.0 * unit, -6.0 * unit], &[0.0; 2])
            .unwrap()
    );
}

#[cfg(feature = "faer_v0_24")]
#[test]
fn gaussian_solvers_recover_the_mixed_scale_solution() {
    use faer::{Col, Mat};
    use shrinkage::{
        Gaussian, HybridCoordinateDescent, Normalization, PenalizedProblem, ProximalGradient,
        Termination,
    };

    let m = 2.0_f64.powi(54);
    let design = Mat::identity(4, 4);
    let response = [m, -m, 1.0, 0.0];
    let penalty = GraphFusedLasso::new(4, 0.0, 1.0, vec![(0, 1, m / 2.0), (1, 2, 0.0625)]).unwrap();
    let problem = PenalizedProblem::new(
        &design,
        Gaussian::new(&response).fit_intercept(false),
        penalty,
    )
    .normalize(Normalization::None);
    let pg = problem
        .fit_with(&ProximalGradient::<Col<f64>>::new().initial_step(4.0))
        .unwrap();
    assert_eq!(pg.termination(), Termination::Converged);
    assert_eq!(pg.coefficients(), &[0.125, 0.125, 0.75, 0.0]);
    let hybrid = problem
        .fit_with(&HybridCoordinateDescent::<Col<f64>>::new().working_sets(false))
        .unwrap();
    assert_eq!(hybrid.termination(), Termination::Converged);
    assert_eq!(hybrid.coefficients(), pg.coefficients());
}
