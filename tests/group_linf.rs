//! Overlapping group infinity penalties and their solver entry points.

use shrinkage::{FixedZeroPenalty, GapSafePenalty, GroupLinf, Penalty, ProximalPenalty};

fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!("group_linf_reference.json")).unwrap()
}

fn numbers(value: &serde_json::Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap()
}

fn fixture_penalty(reference: &serde_json::Value, case: &str) -> GroupLinf {
    GroupLinf::new(
        reference["input"].as_array().unwrap().len(),
        reference["cases"][case]["strength"].as_f64().unwrap(),
        serde_json::from_value(reference["groups"].clone()).unwrap(),
    )
    .unwrap()
}

fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() <= tolerance, "{a} versus {b}");
    }
}

#[test]
fn groups_keep_singletons_and_add_repeated_weights() {
    let penalty = GroupLinf::new(
        4,
        0.5,
        vec![
            (vec![1, 0, 1], 2.0),
            (vec![0, 1], 1.0),
            (vec![2], 4.0),
            (vec![3], 0.0),
        ],
    )
    .unwrap();
    assert_eq!(penalty.nfeatures(), 4);
    assert_eq!(penalty.strength(), 0.5);
    assert_eq!(penalty.groups()[0], (vec![0, 1], 2.0));
    assert_eq!(penalty.value(&[1.0, -3.0, 0.5, 1000.0]).unwrap(), 5.5);
    assert!(penalty.value(&[1.0]).is_err());
    assert!(penalty.value(&[0.0, f64::INFINITY, 0.0, 0.0]).is_err());
    assert!(GroupLinf::new(1, -1.0, vec![]).is_err());
    assert!(GroupLinf::new(1, 1.0, vec![(vec![], 1.0)]).is_err());
    assert!(GroupLinf::new(1, 1.0, vec![(vec![1], 1.0)]).is_err());
    assert!(GroupLinf::new(1, 1.0, vec![(vec![0], f64::NAN)]).is_err());
    assert!(GroupLinf::new(1, f64::MAX, vec![(vec![0], 2.0)]).is_err());
    assert!(GroupLinf::new(1, 0.5, vec![(vec![0], f64::from_bits(1))]).is_err());
}

#[test]
fn a_fixed_member_keeps_the_group_weight_and_uncovered_values() {
    let penalty = GroupLinf::new(3, 2.0, vec![(vec![0, 1], 1.0)]).unwrap();
    let input = [3.0, -2.0, -4.0];
    let mut output = [0.0; 3];
    penalty.prox(&input, 1.0, &mut output).unwrap();
    assert_eq!(output, [1.5, -1.5, -4.0]);
    penalty
        .prox_zeroed(&input, &[false, true, false], 1.0, &mut output)
        .unwrap();
    assert_eq!(output, [1.0, 0.0, -4.0]);
    penalty
        .prox_zeroed(&input, &[true, true, false], 1.0, &mut output)
        .unwrap();
    assert_eq!(output, [0.0, 0.0, -4.0]);
    assert!(penalty.prox(&input, 0.0, &mut output).is_err());
    assert!(penalty.prox_zeroed(&input, &[], 1.0, &mut output).is_err());

    let zero = GroupLinf::new(3, 0.0, vec![(vec![0, 1], 1.0)]).unwrap();
    zero.prox(&input, 1.0, &mut output).unwrap();
    assert_eq!(output, input);
    zero.prox_zeroed(&input, &[false, true, false], 1.0, &mut output)
        .unwrap();
    assert_eq!(output, [3.0, 0.0, -4.0]);
    GroupLinf::new(0, 1.0, vec![])
        .unwrap()
        .prox(&[], 1.0, &mut [])
        .unwrap();
}

#[test]
fn exact_thresholds_preserve_widely_separated_group_scales() {
    let large = 2.0_f64.powi(900);
    let small = 2.0_f64.powi(-900);
    let penalty = GroupLinf::new(5, 1.0, vec![(vec![0, 1], large), (vec![2, 3], small)]).unwrap();
    let mut output = [0.0; 5];
    penalty
        .prox(&[large, -large, small, -small, small], 1.0, &mut output)
        .unwrap();
    assert_eq!(
        output,
        [large / 2.0, -large / 2.0, small / 2.0, -small / 2.0, small]
    );

    let extreme = GroupLinf::new(2, 1.0, vec![(vec![0, 1], f64::MAX)]).unwrap();
    let mut output = [0.0; 2];
    extreme
        .prox(&[f64::MAX, -f64::MAX], 1.0, &mut output)
        .unwrap();
    assert_eq!(output, [f64::MAX / 2.0, -f64::MAX / 2.0]);
}

#[test]
fn absolute_demands_share_group_budgets() {
    let groups = vec![(vec![0, 1], 1.0), (vec![1, 2], 0.5), (vec![0], 0.25)];
    let penalty = GroupLinf::new(3, 1.0, groups.clone()).unwrap();
    let errors = [0.0, 0.25, 0.0];
    for i in 0..=5 {
        for j in 0..=5 {
            for k in 0..=3 {
                let correlations = [i as f64 / 4.0, -j as f64 / 4.0, k as f64 / 4.0];
                let feasible = (1..1 << correlations.len()).all(|subset| {
                    let demand: f64 = (0..correlations.len())
                        .filter(|&j| subset & (1 << j) != 0)
                        .map(|j| correlations[j].abs() + errors[j])
                        .sum();
                    let capacity: f64 = groups
                        .iter()
                        .filter(|(members, _)| members.iter().any(|&j| subset & (1 << j) != 0))
                        .map(|(_, weight)| weight)
                        .sum();
                    demand <= capacity
                });
                assert_eq!(
                    penalty.dual_feasible(&correlations, &errors).unwrap(),
                    feasible,
                    "{correlations:?}"
                );
            }
        }
    }

    let penalty = GroupLinf::new(3, 1.0, vec![(vec![0, 1], 1.0)]).unwrap();
    assert!(
        !penalty
            .dual_feasible(&[0.75, -0.75, 0.0], &[0.0; 3])
            .unwrap()
    );
    assert!(
        penalty
            .dual_feasible(&[0.75, -0.25, 0.0], &[0.0; 3])
            .unwrap()
    );
    assert!(
        !penalty
            .dual_feasible(&[0.0; 3], &[0.0, 0.0, 0.125])
            .unwrap()
    );
    assert_eq!(
        penalty.dual_scaling(&[0.0, 0.0, 0.125], &[0.0; 3]).unwrap(),
        Some(f64::INFINITY)
    );
}

#[test]
fn zero_screening_uses_a_strict_singleton_bound() {
    let penalty = GroupLinf::new(
        3,
        1.0,
        vec![(vec![0, 1], 1.0), (vec![0], 0.25), (vec![0], 0.25)],
    )
    .unwrap();
    let mut zeroed = [false, false, true];
    penalty
        .screen_zeros(&[0.375, 0.0, 0.0], &[0.125, 0.0, 0.0], &mut zeroed)
        .unwrap();
    assert_eq!(zeroed, [false, false, true]);
    penalty
        .screen_zeros(&[0.375, 0.0, 0.0], &[0.0625, 0.0, 0.0], &mut zeroed)
        .unwrap();
    assert_eq!(zeroed, [true, false, true]);
}

#[test]
fn proximal_maps_match_independent_epigraph_references() {
    let reference = reference();
    let input = numbers(&reference["input"]);
    let step = reference["step"].as_f64().unwrap();
    let fixed: Vec<usize> = serde_json::from_value(reference["fixed"].clone()).unwrap();
    let zeroed: Vec<_> = (0..input.len()).map(|j| fixed.contains(&j)).collect();
    let mut output = vec![0.0; input.len()];
    for kind in ["prox", "fixed_zero"] {
        let penalty = fixture_penalty(&reference, kind);
        if kind == "fixed_zero" {
            penalty
                .prox_zeroed(&input, &zeroed, step, &mut output)
                .unwrap();
            for &j in &fixed {
                assert_eq!(output[j], 0.0);
            }
        } else {
            penalty.prox(&input, step, &mut output).unwrap();
            assert_eq!(output[0], -output[1]);
        }
        let case = &reference["cases"][kind];
        close(&output, &numbers(&case["beta"]), 1e-7);
        let loss: f64 = input
            .iter()
            .zip(&output)
            .map(|(input, beta)| (input - beta).powi(2) / (2.0 * step))
            .sum();
        let objective = loss + penalty.value(&output).unwrap();
        assert!((objective - case["objective"].as_f64().unwrap()).abs() < 1e-8);
    }
}

#[cfg(feature = "faer_v0_24")]
mod dense {
    use super::*;
    use faer::{Col, Mat};
    use shrinkage::{
        Binomial, CrossValidation, FoldAssignments, Gaussian, HybridCoordinateDescent,
        Normalization, PenalizedProblem, ProximalGradient, Termination,
    };

    fn design(reference: &serde_json::Value) -> Mat<f64> {
        let rows = reference["x"].as_array().unwrap();
        Mat::from_fn(rows.len(), rows[0].as_array().unwrap().len(), |i, j| {
            rows[i][j].as_f64().unwrap()
        })
    }

    #[test]
    fn dense_fits_match_epigraph_programs_with_free_intercepts() {
        let reference = reference();
        let x = design(&reference);
        let y = numbers(&reference["y"]);
        let labels = numbers(&reference["labels"]);
        let pg = ProximalGradient::<Col<f64>>::new().tolerance(1e-9);
        let hybrid = HybridCoordinateDescent::<Col<f64>>::new().tolerance(1e-9);
        macro_rules! compare {
            ($datafit:expr, $kind:literal) => {{
                let problem =
                    PenalizedProblem::new(&x, $datafit, fixture_penalty(&reference, $kind))
                        .normalize(Normalization::Standardize);
                let pg_fit = problem.fit_with(&pg).unwrap();
                let hybrid_fit = problem.fit_with(&hybrid).unwrap();
                let case = &reference["cases"][$kind];
                let objective = case["objective"].as_f64().unwrap();
                let predictions = numbers(&case["predictions"]);
                assert_eq!(pg_fit.termination(), Termination::Converged);
                assert_eq!(hybrid_fit.termination(), Termination::Converged);
                assert!(pg_fit.stopping_value() <= 1e-9);
                assert!(hybrid_fit.stopping_value() <= 1e-9);
                assert!((pg_fit.objective() - objective).abs() < 1e-8);
                assert!((hybrid_fit.objective() - objective).abs() < 1e-8);
                close(&pg_fit.predict(&x).unwrap(), &predictions, 1e-5);
                close(&hybrid_fit.predict(&x).unwrap(), &predictions, 1e-5);
                let expected = numbers(&case["beta"]);
                let reconstructed: Vec<_> = hybrid_fit
                    .coefficient_signs()
                    .iter()
                    .zip(hybrid_fit.cluster_labels())
                    .map(|(sign, &label)| sign * hybrid_fit.cluster_values()[label])
                    .collect();
                close(&reconstructed, &expected, 1e-5);
            }};
        }
        compare!(Gaussian::new(&y), "gaussian");
        compare!(Binomial::new(&labels), "binomial");
    }

    #[test]
    fn a_covered_fit_has_a_nonzero_dual_certificate() {
        let x = Mat::identity(4, 4);
        let beta = [1.0, -1.0, 0.25, 0.0];
        // A feasible allocation supported on group maxima and the zero singleton.
        let subgradient = [0.0625, -0.125, 0.03125, 0.03125];
        let y = std::array::from_fn::<_, 4, _>(|j| beta[j] + 4.0 * subgradient[j]);
        let penalty = GroupLinf::new(
            4,
            0.125,
            vec![
                (vec![0, 1, 2], 1.0),
                (vec![1, 3], 0.5),
                (vec![2], 0.25),
                (vec![3], 1.0),
            ],
        )
        .unwrap();
        let fit =
            PenalizedProblem::new(&x, Gaussian::new(&y).fit_intercept(false), penalty.clone())
                .normalize(Normalization::None)
                .fit_with(&HybridCoordinateDescent::<Col<f64>>::new().tolerance(1e-10))
                .unwrap();
        assert_eq!(fit.termination(), Termination::Converged);
        close(fit.coefficients(), &beta, 1e-8);
        let dual = fit.dual_certificate().unwrap();
        close(dual, &subgradient, 1e-8);
        assert!(penalty.dual_feasible(dual, &[0.0; 4]).unwrap());
        assert!(fit.duality_gap().unwrap() < 1e-8);
    }

    #[test]
    fn explicit_paths_and_cross_validation_match_cold_fits() {
        let reference = reference();
        let x = design(&reference);
        let y = numbers(&reference["y"]);
        let labels = numbers(&reference["labels"]);
        let first = fixture_penalty(&reference, "gaussian");
        let second = GroupLinf::new(
            6,
            0.08,
            vec![
                (vec![0, 1, 2, 5], 0.5),
                (vec![1, 3, 5], 0.75),
                (vec![4], 0.125),
            ],
        )
        .unwrap();
        let penalties = vec![first.clone(), second];
        let cv = CrossValidation::new(FoldAssignments::kfold(y.len(), 3, 42).unwrap());
        let pg = ProximalGradient::<Col<f64>>::new().tolerance(1e-9);
        let hybrid = HybridCoordinateDescent::<Col<f64>>::new().tolerance(1e-9);
        macro_rules! compare {
            ($solver:expr, $datafit:ident, $response:expr) => {{
                let problem = PenalizedProblem::new(&x, $datafit::new($response), first.clone())
                    .normalize(Normalization::Standardize);
                let path = problem.fit_path_with($solver, penalties.clone()).unwrap();
                for (penalty, warm) in path.iter() {
                    let cold = PenalizedProblem::new(&x, $datafit::new($response), penalty.clone())
                        .normalize(Normalization::Standardize)
                        .fit_with($solver)
                        .unwrap();
                    assert_eq!(warm.termination(), Termination::Converged);
                    assert_eq!(cold.termination(), Termination::Converged);
                    close(&warm.predict(&x).unwrap(), &cold.predict(&x).unwrap(), 1e-6);
                }
                let result = problem
                    .cross_validate_path_with($solver, penalties.clone(), &cv)
                    .unwrap();
                for fold in result.folds() {
                    let rows: Vec<_> = (0..$response.len())
                        .filter(|i| !fold.validation_rows().contains(i))
                        .collect();
                    let train_x = Mat::from_fn(rows.len(), x.ncols(), |i, j| x[(rows[i], j)]);
                    let train_y: Vec<_> = rows.iter().map(|&i| $response[i]).collect();
                    for (penalty, warm) in fold.path().iter() {
                        let cold = PenalizedProblem::new(
                            &train_x,
                            $datafit::new(&train_y),
                            penalty.clone(),
                        )
                        .normalize(Normalization::Standardize)
                        .fit_with($solver)
                        .unwrap();
                        assert_eq!(warm.termination(), Termination::Converged);
                        assert_eq!(cold.termination(), Termination::Converged);
                        assert!((warm.objective() - cold.objective()).abs() < 1e-8);
                        close(
                            &warm.predict(&train_x).unwrap(),
                            &cold.predict(&train_x).unwrap(),
                            1e-6,
                        );
                    }
                }
            }};
        }
        compare!(&pg, Gaussian, &y);
        compare!(&hybrid, Gaussian, &y);
        compare!(&pg, Binomial, &labels);
        compare!(&hybrid, Binomial, &labels);
    }
}

#[cfg(feature = "faer_v0_24")]
#[test]
fn csc_fits_match_independent_epigraph_programs() {
    use shrinkage::{
        Binomial, Gaussian, HybridCoordinateDescent, Normalization, PenalizedProblem,
        ProximalGradient, Termination,
    };

    let reference = reference();
    let rows = reference["x"].as_array().unwrap();
    let mut triplets = Vec::new();
    for (i, row) in rows.iter().enumerate() {
        for (j, value) in numbers(row).into_iter().enumerate() {
            if value != 0.0 {
                triplets.push(faer::sparse::Triplet::new(i, j, value));
            }
        }
    }
    let x = faer::sparse::SparseColMat::try_new_from_triplets(
        rows.len(),
        rows[0].as_array().unwrap().len(),
        &triplets,
    )
    .unwrap();
    let y = numbers(&reference["y"]);
    let labels = numbers(&reference["labels"]);
    let pg = ProximalGradient::<faer::Col<f64>>::new().tolerance(1e-9);
    let hybrid = HybridCoordinateDescent::<faer::Col<f64>>::new().tolerance(1e-9);
    macro_rules! compare {
        ($datafit:expr, $kind:literal) => {{
            let problem = PenalizedProblem::new(&x, $datafit, fixture_penalty(&reference, $kind))
                .normalize(Normalization::Standardize);
            let pg_fit = problem.fit_with(&pg).unwrap();
            let hybrid_fit = problem.fit_with(&hybrid).unwrap();
            let case = &reference["cases"][$kind];
            let objective = case["objective"].as_f64().unwrap();
            let predictions = numbers(&case["predictions"]);
            assert_eq!(pg_fit.termination(), Termination::Converged);
            assert_eq!(hybrid_fit.termination(), Termination::Converged);
            assert!((pg_fit.objective() - objective).abs() < 1e-8);
            assert!((hybrid_fit.objective() - objective).abs() < 1e-8);
            close(&pg_fit.predict(&x).unwrap(), &predictions, 1e-5);
            close(&hybrid_fit.predict(&x).unwrap(), &predictions, 1e-5);
        }};
    }
    compare!(Gaussian::new(&y), "gaussian");
    compare!(Binomial::new(&labels), "binomial");
}
