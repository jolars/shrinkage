//! Independent references and solver parity for weighted hypergraph TV.

use shrinkage::{
    FixedZeroPenalty, GapSafePenalty, HypergraphTotalVariation, Penalty, ProximalPenalty,
};

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &b) in actual.iter().zip(expected) {
        assert!(
            (a - b).abs() <= tolerance,
            "{actual:?} differs from {expected:?}"
        );
    }
}

#[test]
fn canonical_members_and_degenerate_edges() {
    let graph = HypergraphTotalVariation::new(
        4,
        0.125,
        0.5,
        vec![
            (vec![2, 0, 1, 1], 2.0),
            (vec![1, 0, 2], 0.5),
            (vec![3, 3], 100.0),
            (vec![0, 3], 0.0),
        ],
    )
    .unwrap();
    assert_eq!(graph.hyperedges()[0].0, [0, 1, 2]);
    assert_eq!(graph.value(&[1.0, 2.0, -1.0, 4.0]).unwrap(), 4.75);
    assert!(graph.value(&[0.0; 3]).is_err());
    assert!(HypergraphTotalVariation::new(1, 0.0, 0.0, vec![(vec![], 0.0)]).is_err());
    assert!(HypergraphTotalVariation::new(1, 0.0, 0.0, vec![(vec![1], 0.0)]).is_err());
    assert!(HypergraphTotalVariation::new(1, 0.0, 0.0, vec![(vec![0], f64::NAN)]).is_err());
    assert!(HypergraphTotalVariation::new(1, -1.0, 0.0, vec![]).is_err());
    let empty = HypergraphTotalVariation::new(0, 0.0, 0.0, vec![]).unwrap();
    assert_eq!(empty.value(&[]).unwrap(), 0.0);
    empty.prox(&[], 1.0, &mut []).unwrap();
    assert!(empty.dual_feasible(&[], &[]).unwrap());
}

#[test]
fn genuine_hyperedges_charge_one_range_and_ground_both_signs() {
    let penalty =
        HypergraphTotalVariation::new(4, 0.0, 1.0, vec![(vec![0, 1, 2, 3], 1.0)]).unwrap();
    let mut output = [0.0; 4];
    penalty
        .prox(&[5.0, 3.0, -2.0, -5.0], 1.0, &mut output)
        .unwrap();
    assert_eq!(output, [4.0, 3.0, -2.0, -4.0]);
    penalty
        .prox_zeroed(
            &[5.0, 3.0, -2.0, f64::MAX],
            &[false, false, false, true],
            1.0,
            &mut output,
        )
        .unwrap();
    assert_eq!(output, [4.0, 3.0, -1.0, 0.0]);
}

#[test]
fn wide_cuts_retain_small_levels_and_crossing_terms() {
    let a = 2.0_f64.powi(1022);
    let input = [3.0 * a, 3.0 * a, -3.0 * a, -a, -a, -a, 1.0];
    let mut output = [0.0; 7];
    // At total capacity 6a, the small positive input still makes a split
    // optimal. At 7a, the same cancellation leaves a small common mean.
    for (weight, expected) in [
        (
            3.0 * a,
            [1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 1.0 / 3.0],
        ),
        (3.5 * a, [1.0 / 7.0; 7]),
    ] {
        let penalty =
            HypergraphTotalVariation::new(7, 0.0, 1.0, vec![((0..7).collect(), weight); 2])
                .unwrap();
        penalty.prox(&input, 1.0, &mut output).unwrap();
        assert_eq!(output, expected);
    }

    let m = 2.0_f64.powi(54);
    let crossing = HypergraphTotalVariation::new(
        5,
        0.0,
        1.0,
        vec![(vec![0, 1, 2], 2.0 * m), (vec![1, 2, 3, 4], 0.25)],
    )
    .unwrap();
    let mut output = [0.0; 5];
    crossing
        .prox(&[m, -m, 0.0, 1.0, 0.75], 1.0, &mut output)
        .unwrap();
    close(
        &output,
        &[1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0, 0.75, 0.75],
        1e-16,
    );
}

#[test]
fn dual_feasibility_matches_exhaustive_cuts() {
    let edges = vec![
        (vec![0, 1, 2], 0.5),
        (vec![0, 1, 2], 0.125),
        (vec![1, 2, 3], 0.75),
        (vec![0, 3], 0.25),
    ];
    for l1 in [0.0, 0.25, 0.75] {
        let penalty = HypergraphTotalVariation::new(5, l1, 1.0, edges.clone()).unwrap();
        for a in -8..=8 {
            for b in -8..=8 {
                let correlations = [
                    f64::from(a) / 4.0,
                    f64::from(b) / 4.0,
                    -f64::from(a + b) / 4.0,
                    0.0,
                    0.0,
                ];
                for errors in [
                    [0.0; 5],
                    [0.0, 0.125, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.125],
                ] {
                    let expected = (0_u32..32).all(|mask| {
                        let selected = |j| mask & (1_u32 << j) != 0;
                        let signed = (0..5)
                            .filter(|&j| selected(j))
                            .map(|j| correlations[j])
                            .sum::<f64>();
                        let error = (0..5)
                            .filter(|&j| selected(j))
                            .map(|j| errors[j])
                            .sum::<f64>();
                        let budget = l1 * f64::from(mask.count_ones())
                            + edges
                                .iter()
                                .filter(|(members, _)| {
                                    members.iter().any(|&j| selected(j))
                                        && members.iter().any(|&j| !selected(j))
                                })
                                .map(|&(_, w)| w)
                                .sum::<f64>();
                        signed.abs() + error <= budget
                    });
                    assert_eq!(
                        penalty.dual_feasible(&correlations, &errors).unwrap(),
                        expected,
                        "{l1}, {correlations:?}, {errors:?}"
                    );
                }
            }
        }
    }

    let unit = f64::from_bits(1);
    let penalty =
        HypergraphTotalVariation::new(3, 0.0, 0.6, vec![(vec![0, 1, 2], 2.0 * unit); 5]).unwrap();
    assert!(
        penalty
            .dual_feasible(&[5.0 * unit, -5.0 * unit, 0.0], &[0.0; 3])
            .unwrap()
    );
    assert!(
        !penalty
            .dual_feasible(&[6.0 * unit, -6.0 * unit, 0.0], &[0.0; 3])
            .unwrap()
    );
}

#[test]
fn zero_screening_uses_all_incident_weights() {
    let penalty = HypergraphTotalVariation::new(
        4,
        1.0,
        1.0,
        vec![(vec![0, 1, 1, 2], 0.5), (vec![0, 2, 3], 0.25)],
    )
    .unwrap();
    let mut mask = [false, false, true, false];
    penalty
        .screen_zeros(&[0.25, 0.0, 5.0, 0.5], &[0.0, 0.25, 0.0, 0.25], &mut mask)
        .unwrap();
    assert_eq!(mask, [false, true, true, false]);
}

#[test]
fn small_proxes_minimize_every_signed_threshold_cut() {
    let edges = vec![
        (vec![0, 1, 2, 3], 0.5),
        (vec![1, 2, 4], 0.75),
        (vec![2, 3, 5], 0.25),
        (vec![0, 4], 0.125),
    ];
    let penalty = HypergraphTotalVariation::new(6, 0.25, 1.0, edges.clone()).unwrap();
    for seed in 0..24 {
        let input: [f64; 6] =
            std::array::from_fn(|j| ((seed * (j + 5) * 17 + j * 11) % 37) as f64 / 4.0 - 4.0);
        let restricted = std::array::from_fn(|j| (j + seed) % 4 == 0);
        for fixed in [[false; 6], restricted] {
            let mut output = [0.0; 6];
            penalty
                .prox_zeroed(&input, &fixed, 1.0, &mut output)
                .unwrap();
            let free = (0..6)
                .filter(|&j| !fixed[j])
                .fold(0_u32, |mask, j| mask | (1 << j));
            for sign in [-1.0, 1.0] {
                let mut breaks = vec![0.0, 10.0];
                breaks.extend(output.iter().map(|&value| (sign * value).max(0.0)));
                breaks.sort_unstable_by(f64::total_cmp);
                breaks.dedup();
                for levels in breaks.windows(2) {
                    let t = (levels[0] + levels[1]) * 0.5;
                    let cost = |mask: u32| {
                        let select = |j| mask & (1_u32 << j) != 0;
                        let unary = (0..6)
                            .filter(|&j| select(j))
                            .map(|j| t + 0.25 - sign * input[j])
                            .sum::<f64>();
                        unary
                            + edges
                                .iter()
                                .filter(|(members, _)| {
                                    members.iter().any(|&j| select(j))
                                        && members.iter().any(|&j| !select(j))
                                })
                                .map(|&(_, weight)| weight)
                                .sum::<f64>()
                    };
                    let selected = (0..6)
                        .filter(|&j| sign * output[j] > t)
                        .fold(0, |mask, j| mask | (1 << j));
                    assert_eq!(selected & !free, 0);
                    let best = (0..64)
                        .filter(|&mask| mask & !free == 0)
                        .map(cost)
                        .fold(f64::INFINITY, f64::min);
                    assert!(
                        (cost(selected) - best).abs() <= 1e-12,
                        "{input:?}, {fixed:?}, {output:?}, {t}, {sign}"
                    );
                }
            }
        }
    }
}

#[test]
fn size_two_matches_weighted_graph_fusion() {
    use shrinkage::GraphFusedLasso;
    let edges = vec![
        (0, 1, 0.375),
        (1, 2, 0.75),
        (2, 3, 0.5),
        (3, 1, 0.125),
        (2, 1, 0.125),
        (3, 4, 0.0),
    ];
    let hyperedges = edges.iter().map(|&(i, j, w)| (vec![i, j], w)).collect();
    let reference = GraphFusedLasso::new(5, 0.1875, 0.5, edges).unwrap();
    let penalty = HypergraphTotalVariation::new(5, 0.1875, 0.5, hyperedges).unwrap();
    for seed in 0..24 {
        let input: [f64; 5] =
            std::array::from_fn(|j| ((seed * (j + 1) * 17 + j * 11) % 31) as f64 / 4.0 - 4.0);
        assert_eq!(
            penalty.value(&input).unwrap(),
            reference.value(&input).unwrap()
        );
        for step in [0.125, 1.0, 2.4] {
            for fixed in [[false; 5], [true, false, false, true, false]] {
                let mut actual = [0.0; 5];
                let mut expected = [0.0; 5];
                penalty
                    .prox_zeroed(&input, &fixed, step, &mut actual)
                    .unwrap();
                reference
                    .prox_zeroed(&input, &fixed, step, &mut expected)
                    .unwrap();
                assert_eq!(actual, expected);
            }
        }
        let errors = [0.125, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            penalty.dual_feasible(&input, &errors).unwrap(),
            reference.dual_feasible(&input, &errors).unwrap()
        );
    }
}

fn epigraph_reference() -> serde_json::Value {
    serde_json::from_str(include_str!("hypergraph_total_variation_reference.json")).unwrap()
}

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap()
}

fn fixture_penalty(
    reference: &serde_json::Value,
    case: &serde_json::Value,
) -> HypergraphTotalVariation {
    HypergraphTotalVariation::new(
        reference["input"].as_array().unwrap().len(),
        case["l1"].as_f64().unwrap(),
        case["fusion"].as_f64().unwrap(),
        serde_json::from_value(reference["hyperedges"].clone()).unwrap(),
    )
    .unwrap()
}

#[test]
fn full_and_restricted_proxes_match_independent_epigraph_references() {
    let reference = epigraph_reference();
    let input = numbers(&reference["input"]);
    let step = reference["step"].as_f64().unwrap();
    let fixed: Vec<usize> = serde_json::from_value(reference["fixed"].clone()).unwrap();
    let mut output = vec![0.0; input.len()];
    for case in &reference["cases"].as_array().unwrap()[..2] {
        let penalty = fixture_penalty(&reference, case);
        if case["kind"] == "fixed_zero" {
            let zeroed: Vec<_> = (0..input.len()).map(|j| fixed.contains(&j)).collect();
            penalty
                .prox_zeroed(&input, &zeroed, step, &mut output)
                .unwrap();
        } else {
            penalty.prox(&input, step, &mut output).unwrap();
        }
        close(&output, &numbers(&case["beta"]), 1e-7);
        let loss = input
            .iter()
            .zip(&output)
            .map(|(&v, &b)| (v - b).powi(2) / (2.0 * step))
            .sum::<f64>();
        assert!(
            (loss + penalty.value(&output).unwrap() - case["objective"].as_f64().unwrap()).abs()
                < 1e-8
        );
    }
}

#[cfg(feature = "ndarray_v0_17")]
mod dense {
    use super::*;
    use ndarray::{Array1, Array2, Axis};
    use shrinkage::{
        Binomial, CrossValidation, FoldAssignments, Gaussian, GraphFusedLasso,
        HybridCoordinateDescent, Normalization, PenalizedProblem, ProximalGradient, Termination,
    };

    fn design(reference: &serde_json::Value) -> Array2<f64> {
        let rows = reference["x"].as_array().unwrap();
        let columns = rows[0].as_array().unwrap().len();
        Array2::from_shape_vec(
            (rows.len(), columns),
            rows.iter().flat_map(numbers).collect(),
        )
        .unwrap()
    }

    #[test]
    fn fits_match_independent_epigraph_programs_with_free_intercepts() {
        let reference = epigraph_reference();
        let x = design(&reference);
        let gaussian = numbers(&reference["y"]);
        let binomial = numbers(&reference["labels"]);
        let pg = ProximalGradient::<Array1<f64>>::new().tolerance(1e-9);
        let hybrid = HybridCoordinateDescent::<Array1<f64>>::new().tolerance(1e-9);
        let cases = reference["cases"].as_array().unwrap();
        macro_rules! compare {
            ($data:expr, $case:expr) => {{
                let penalty = fixture_penalty(&reference, $case);
                let problem =
                    PenalizedProblem::new(&x, $data, penalty).normalize(Normalization::Standardize);
                let pg_fit = problem.fit_with(&pg).unwrap();
                let hybrid_fit = problem.fit_with(&hybrid).unwrap();
                let expected = $case["objective"].as_f64().unwrap();
                let predictions = numbers(&$case["predictions"]);
                assert_eq!(pg_fit.termination(), Termination::Converged);
                assert_eq!(hybrid_fit.termination(), Termination::Converged);
                assert!(pg_fit.stopping_value() <= 1e-9);
                assert!(hybrid_fit.stopping_value() <= 1e-9);
                assert!((pg_fit.objective() - expected).abs() <= 1e-8);
                assert!((hybrid_fit.objective() - expected).abs() <= 1e-8);
                assert!(hybrid_fit.duality_gap().unwrap() < 1e-6);
                close(&pg_fit.predict(&x).unwrap(), &predictions, 1e-5);
                close(&hybrid_fit.predict(&x).unwrap(), &predictions, 1e-5);
            }};
        }
        compare!(Gaussian::new(&gaussian), &cases[2]);
        compare!(Binomial::new(&binomial), &cases[3]);
    }

    #[test]
    fn size_two_fits_and_topology_changes_match_cold_references() {
        let reference = epigraph_reference();
        let x = design(&reference);
        let gaussian = numbers(&reference["y"]);
        let binomial = numbers(&reference["labels"]);
        let edges = vec![
            (0, 1, 1.0),
            (1, 2, 0.5),
            (2, 3, 0.75),
            (3, 1, 0.25),
            (4, 5, 0.5),
        ];
        let pairwise = HypergraphTotalVariation::new(
            6,
            0.025,
            0.06,
            edges.iter().map(|&(i, j, w)| (vec![i, j], w)).collect(),
        )
        .unwrap();
        let graph = GraphFusedLasso::new(6, 0.025, 0.06, edges).unwrap();
        let genuine = HypergraphTotalVariation::new(
            6,
            0.033,
            0.04,
            vec![(vec![0, 1, 3], 0.5), (vec![2, 3, 4, 5], 1.0)],
        )
        .unwrap();
        let pg = ProximalGradient::<Array1<f64>>::new().tolerance(1e-9);
        let hybrid = HybridCoordinateDescent::<Array1<f64>>::new().tolerance(1e-9);
        macro_rules! compare {
            ($data:expr) => {{
                let problem = PenalizedProblem::new(&x, $data, pairwise.clone())
                    .normalize(Normalization::Standardize);
                let graph_problem = PenalizedProblem::new(&x, $data, graph.clone())
                    .normalize(Normalization::Standardize);
                let expected = graph_problem.fit_with(&hybrid).unwrap();
                assert_eq!(expected.termination(), Termination::Converged);
                let pg_fit = problem.fit_with(&pg).unwrap();
                let fit = problem.fit_with(&hybrid).unwrap();
                for (termination, objective, predictions) in [
                    (
                        pg_fit.termination(),
                        pg_fit.objective(),
                        pg_fit.predict(&x).unwrap(),
                    ),
                    (fit.termination(), fit.objective(), fit.predict(&x).unwrap()),
                ] {
                    assert_eq!(termination, Termination::Converged);
                    assert!((expected.objective() - objective).abs() < 1e-8);
                    close(&expected.predict(&x).unwrap(), &predictions, 1e-7);
                }

                let path = problem
                    .fit_path_with(&hybrid, vec![pairwise.clone(), genuine.clone()])
                    .unwrap();
                let expected = PenalizedProblem::new(&x, $data, genuine.clone())
                    .normalize(Normalization::Standardize)
                    .fit_with(&pg)
                    .unwrap();
                assert_eq!(expected.termination(), Termination::Converged);
                assert_eq!(path.fits()[1].termination(), Termination::Converged);
                close(
                    &path.fits()[1].predict(&x).unwrap(),
                    &expected.predict(&x).unwrap(),
                    1e-7,
                );
            }};
        }
        compare!(Gaussian::new(&gaussian));
        compare!(Binomial::new(&binomial));
    }

    #[test]
    fn explicit_cross_validation_agrees_with_separate_fits() {
        let reference = epigraph_reference();
        let x = design(&reference);
        let y = numbers(&reference["y"]);
        let first = fixture_penalty(&reference, &reference["cases"][2]);
        let second = HypergraphTotalVariation::new(
            6,
            0.08,
            0.3,
            vec![(vec![0, 1, 2, 5], 0.5), (vec![3, 4, 5], 0.75)],
        )
        .unwrap();
        let cv = CrossValidation::new(FoldAssignments::kfold(y.len(), 3, 42).unwrap());
        let solver = HybridCoordinateDescent::<Array1<f64>>::new().tolerance(1e-9);
        let problem = PenalizedProblem::new(&x, Gaussian::new(&y), first.clone())
            .normalize(Normalization::Standardize);
        let cv_fit = problem
            .cross_validate_path_with(&solver, vec![first, second], &cv)
            .unwrap();
        for fold in cv_fit.folds() {
            let rows: Vec<_> = (0..y.len())
                .filter(|i| !fold.validation_rows().contains(i))
                .collect();
            let train_x = x.select(Axis(0), &rows);
            let train_y: Vec<_> = rows.iter().map(|&i| y[i]).collect();
            for (penalty, warm) in fold.path().iter() {
                let cold =
                    PenalizedProblem::new(&train_x, Gaussian::new(&train_y), penalty.clone())
                        .normalize(Normalization::Standardize)
                        .fit_with(&solver)
                        .unwrap();
                assert!((warm.objective() - cold.objective()).abs() < 1e-8);
                close(
                    &warm.predict(&train_x).unwrap(),
                    &cold.predict(&train_x).unwrap(),
                    1e-7,
                );
            }
        }
    }

    #[test]
    fn pure_tv_fits_use_the_safe_zero_certificate() {
        let reference = epigraph_reference();
        let x = design(&reference);
        let y = numbers(&reference["y"]);
        let edges = serde_json::from_value(reference["hyperedges"].clone()).unwrap();
        let penalty = HypergraphTotalVariation::new(x.ncols(), 0.0, 0.35, edges).unwrap();
        let problem = PenalizedProblem::new(&x, Gaussian::new(&y), penalty)
            .normalize(Normalization::Standardize);
        let solver = HybridCoordinateDescent::<Array1<f64>>::new().tolerance(1e-8);
        let fit = problem.fit_with(&solver).unwrap();
        assert_eq!(fit.termination(), Termination::Converged);
        assert!(
            fit.dual_certificate()
                .unwrap()
                .iter()
                .all(|&value| value == 0.0)
        );
    }
}

#[cfg(feature = "sprs_v0_11")]
#[test]
fn sparse_csc_matches_the_normalized_gaussian_reference() {
    use shrinkage::{
        Gaussian, HybridCoordinateDescent, Normalization, PenalizedProblem, Termination,
        lazymatrix::SprsCsc,
    };
    let reference = epigraph_reference();
    let rows = reference["x"].as_array().unwrap();
    let columns = rows[0].as_array().unwrap().len();
    let mut triplets = sprs::TriMat::new((rows.len(), columns));
    for (i, row) in rows.iter().enumerate() {
        for (j, value) in numbers(row).into_iter().enumerate() {
            if value != 0.0 {
                triplets.add_triplet(i, j, value);
            }
        }
    }
    let x = SprsCsc::try_new(triplets.to_csc::<usize>()).unwrap();
    let y = numbers(&reference["y"]);
    let case = &reference["cases"][2];
    let fit = PenalizedProblem::new(&x, Gaussian::new(&y), fixture_penalty(&reference, case))
        .normalize(Normalization::Standardize)
        .fit_with(&HybridCoordinateDescent::<Vec<f64>>::new().tolerance(1e-9))
        .unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    assert!((fit.objective() - case["objective"].as_f64().unwrap()).abs() <= 1e-8);
    close(
        &fit.predict(&x).unwrap(),
        &numbers(&case["predictions"]),
        1e-5,
    );
}

#[test]
fn penalty_retains_small_repeated_edge_costs() {
    let edge = (vec![0, 1, 2], 2.0_f64.powi(-53));
    let penalty = HypergraphTotalVariation::new(3, 1.0, 1.0, vec![edge; 16_384]).unwrap();
    assert_eq!(
        penalty.value(&[1.0, 0.0, 0.0]).unwrap(),
        1.0 + 2.0_f64.powi(-39)
    );
}

#[cfg(feature = "ndarray_v0_17")]
#[test]
fn screening_with_small_repeated_edges_accepts_an_optimal_warm_start() {
    use ndarray::{Array1, array};
    use shrinkage::{
        Gaussian, HybridCoordinateDescent, InitialPoint, Normalization, PenalizedProblem,
        SolverStep, Termination,
    };
    let x = array![[1.0, 0.0, 0.0]];
    let y = [2.0 + 2.0_f64.powi(-39)];
    let edge = (vec![0, 1, 2], 2.0_f64.powi(-53));
    let penalty = HypergraphTotalVariation::new(3, 1.0, 1.0, vec![edge; 16_384]).unwrap();
    let problem = PenalizedProblem::new(&x, Gaussian::new(&y).fit_intercept(false), penalty)
        .normalize(Normalization::None);
    let initial = InitialPoint {
        coefficients: &[1.0, 0.0, 0.0],
        intercept: 0.0,
    };
    let solver = HybridCoordinateDescent::<Array1<f64>>::new();
    let fit = problem
        .fit_from_with_observer(&solver, initial, &mut |_: SolverStep<'_>| {})
        .unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    assert_eq!(fit.iterations(), 0);
    assert!(fit.dual_certificate().is_some());
}
