//! Validation, cut certificates, and fit comparisons for weighted graph fusion.

use shrinkage::{
    ChainFusedLasso, ClusteredLasso, GapSafePenalty, GraphFusedLasso, Penalty, ProximalPenalty,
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

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn gaussian_and_binomial_hybrids_match_reference_paths() {
    use ndarray::{Array1, Array2};
    use shrinkage::{
        Binomial, Gaussian, HybridCoordinateDescent, Normalization, Problem, ProximalGradient,
        Termination,
    };
    let x = Array2::from_shape_fn((24, 4), |(i, j)| {
        (((i + 1) * (j + 5) * 17) % 29) as f64 / 11.0
    });
    let y: Vec<_> = (0..24).map(|i| ((i * 13) % 19) as f64 / 4.0).collect();
    let labels: Vec<_> = (0..24).map(|i| f64::from((i * 13) % 19 > 8)).collect();
    let weights = vec![1.0, 0.25, 0.75];
    let graph =
        GraphFusedLasso::new(4, 0.03, 0.05, vec![(0, 1, 1.0), (1, 2, 0.25), (2, 3, 0.75)]).unwrap();
    let triangle =
        GraphFusedLasso::new(4, 0.02, 0.06, vec![(0, 1, 1.0), (1, 2, 0.4), (0, 2, 0.75)]).unwrap();
    let chain = ChainFusedLasso::new(0.03, 0.05).with_weights(weights);
    let pg = ProximalGradient::<Array1<f64>>::new().tolerance(1e-9);
    let hybrid = HybridCoordinateDescent::<Array1<f64>>::new().tolerance(1e-9);
    macro_rules! compare {
        ($data:expr) => {{
            let p = Problem::new(&x, $data, graph.clone()).normalize(Normalization::Standardize);
            let q = Problem::new(&x, $data, chain.clone()).normalize(Normalization::Standardize);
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
            let complete_fit = Problem::new(&x, $data, complete)
                .normalize(Normalization::Standardize)
                .fit_with(&hybrid)
                .unwrap();
            let clustered_fit = Problem::new(&x, $data, ClusteredLasso::new(0.03, 0.05))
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
            let cold = Problem::new(&x, $data, triangle.clone())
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

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn gaussian_and_binomial_fits_match_independent_stationarity_certificates() {
    use ndarray::{Array1, Array2};
    use shrinkage::{
        Binomial, Gaussian, HybridCoordinateDescent, Normalization, Problem, Termination,
    };
    let design = Array2::<f64>::eye(4);
    let gaussian = std::array::from_fn::<_, 4, _>(|j| POINT[j] + 4.0 * SUBGRADIENT[j]);
    let binomial =
        std::array::from_fn::<_, 4, _>(|j| 1.0 / (1.0 + (-POINT[j]).exp()) + 4.0 * SUBGRADIENT[j]);
    let solver = HybridCoordinateDescent::<Array1<f64>>::new().tolerance(1e-10);
    let fit = Problem::new(
        &design,
        Gaussian::new(&gaussian).fit_intercept(false),
        cycle(),
    )
    .normalize(Normalization::None)
    .fit_with(&solver)
    .unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    close(fit.coefficients(), &POINT, 1e-7);
    let fit = Problem::new(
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

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn explicit_cross_validation_matches_cold_fold_fits() {
    use ndarray::{Array1, Array2, Axis};
    use shrinkage::{CrossValidation, FoldAssignments, Gaussian, HybridCoordinateDescent, Problem};
    let x = Array2::from_shape_fn((24, 4), |(i, j)| ((i * (j + 5)) % 23) as f64 / 7.0);
    let y: Vec<_> = (0..24).map(|i| (i * 13 % 19) as f64 / 4.0).collect();
    let solver = HybridCoordinateDescent::<Array1<f64>>::new().tolerance(1e-9);
    let cv = CrossValidation::new(FoldAssignments::kfold(24, 3, 42).unwrap());
    let problem = Problem::new(&x, Gaussian::new(&y), cycle());
    let result = problem
        .cross_validate_path_with(&solver, vec![cycle(), cycle()], &cv)
        .unwrap();
    for fold in result.folds() {
        let rows: Vec<_> = (0..24)
            .filter(|i| !fold.validation_rows().contains(i))
            .collect();
        let train_x = x.select(Axis(0), &rows);
        let train_y: Vec<_> = rows.iter().map(|&i| y[i]).collect();
        let cold = Problem::new(&train_x, Gaussian::new(&train_y), cycle())
            .fit_with(&solver)
            .unwrap();
        for fit in fold.path().fits() {
            close(fit.coefficients(), cold.coefficients(), 1e-7);
        }
    }
}

#[cfg(feature = "sprs_v0_11")]
#[test]
fn csc_gaussian_matches_the_cyclic_stationarity_certificate() {
    use shrinkage::{
        Gaussian, HybridCoordinateDescent, Normalization, Problem, Termination, lazymatrix::SprsCsc,
    };
    let x = SprsCsc::try_new(sprs::CsMat::<f64>::eye_csc(4)).unwrap();
    let y = std::array::from_fn::<_, 4, _>(|j| POINT[j] + 4.0 * SUBGRADIENT[j]);
    let solver = HybridCoordinateDescent::<Vec<f64>>::new().tolerance(1e-10);
    let fit = Problem::new(&x, Gaussian::new(&y).fit_intercept(false), cycle())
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

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn fits_match_independent_epigraph_objectives() {
    use ndarray::{Array1, Array2};
    use shrinkage::{
        Binomial, Gaussian, HybridCoordinateDescent, Normalization, Problem, Termination,
    };
    let reference = epigraph_fixture();
    let rows = reference["x"].as_array().unwrap();
    let x = Array2::from_shape_vec((5, 5), rows.iter().flat_map(numbers).collect()).unwrap();
    let solver = HybridCoordinateDescent::<Array1<f64>>::new().tolerance(1e-9);
    for case in &reference["cases"].as_array().unwrap()[2..] {
        let penalty = fixture_penalty(&reference, case);
        let fit = if case["kind"] == "gaussian" {
            Problem::new(
                &x,
                Gaussian::new(&numbers(&reference["y"])).fit_intercept(false),
                penalty,
            )
            .normalize(Normalization::None)
            .fit_with(&solver)
            .unwrap()
        } else {
            Problem::new(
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
        let expected = Array1::from(numbers(&case["beta"]));
        close(
            &fit.predict(&x).unwrap(),
            x.dot(&expected).as_slice().unwrap(),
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
