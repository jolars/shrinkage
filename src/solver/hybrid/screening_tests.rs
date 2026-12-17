use super::tests::matrix::Matrix;
use super::*;
use crate::PenalizedProblem;
use crate::{Binomial, Datafit, Normalization, Penalty};

fn fixture() -> Matrix {
    Matrix::from_rows(&[
        &[-1.0, 0.0001, 0.0002, -0.0001],
        &[1.0, 0.0002, -0.0001, 0.0001],
        &[-1.0, -0.0001, 0.0001, 0.0002],
        &[1.0, 0.0001, -0.0002, -0.0001],
        &[-1.0, 0.0002, -0.0001, 0.0001],
        &[1.0, -0.0001, 0.0001, 0.0002],
    ])
}

fn compare_gaussian<P: ReducedCoordinatePenalty + Clone>(penalty: P) {
    let x = fixture();
    let y = [-3.0, 3.0, -3.0, 3.0, -3.0, 3.0];
    let problem =
        PenalizedProblem::new(&x, Gaussian::new(&y), penalty).normalize(Normalization::None);
    let options = HybridCoordinateDescent::<Vec<f64>>::new()
        .tolerance(1e-10)
        .check_every(1);
    let initial = crate::InitialPoint {
        coefficients: &[2.5, 0.0, 0.0, 0.0],
        intercept: 0.0,
    };
    let fit = solve_observed(
        &problem,
        problem.penalty(),
        &options,
        Some(initial),
        &mut NoObserver,
    )
    .unwrap();
    let reference = solve_observed(
        &problem,
        problem.penalty(),
        &options.screening(false),
        Some(initial),
        &mut NoObserver,
    )
    .unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    assert_eq!(reference.termination(), Termination::Converged);
    assert_eq!(
        fit.screening_diagnostics().screened_features,
        3,
        "{}: {:?}",
        std::any::type_name::<P>(),
        fit.screening_diagnostics()
    );
    assert_eq!(fit.screening_diagnostics().active_dimension, 1);
    assert_eq!(
        fit.screening_diagnostics().certificate_passes,
        fit.diagnostic_checks()
    );
    assert!(fit.duality_gap().unwrap() < 1e-9);
    assert!(reference.dual_certificate().is_none());
    assert!((fit.objective() - reference.objective()).abs() < 1e-12);
    assert!((fit.stopping_value() - reference.stopping_value()).abs() < 1e-10);
    for (&actual, &expected) in fit.coefficients().iter().zip(reference.coefficients()) {
        assert!((actual - expected).abs() < 1e-9);
    }
    for (j, &label) in fit.cluster_labels().iter().enumerate() {
        assert_eq!(
            fit.cluster_values()[label].abs(),
            fit.coefficients()[j].abs()
        );
    }
}

#[test]
fn gaussian_screening_retains_complete_penalties_and_full_diagnostics() {
    compare_gaussian(ClusteredLasso::new(0.3, 0.01));
    compare_gaussian(ChainFusedLasso::new(0.3, 0.02));
    compare_gaussian(Slope::new(vec![0.3, 0.25, 0.2, 0.15]));
}

#[test]
fn rounding_margin_preserves_a_tight_gaussian_dual_at_a_clustered_optimum() {
    let row = [
        0.46875, 1.1875, 0.21875, 0.640625, 0.0625, 0.046875, 0.0625, 1.3125,
    ];
    let x = Matrix::from_rows(&[&row, &row.map(|value| -value)]);
    let y = [5.09375, -5.09375];
    let penalty = ClusteredLasso::new(0.546875, 4.0);
    let problem =
        PenalizedProblem::new(&x, Gaussian::new(&y), penalty).normalize(Normalization::None);
    let solver = HybridCoordinateDescent::<Vec<f64>>::new()
        .max_iterations(1)
        .terminate_on(StoppingCriterion::duality_gap(1e-8));
    let fit = solve_observed(
        &problem,
        problem.penalty(),
        &solver,
        Some(crate::InitialPoint {
            coefficients: &[1.0; 8],
            intercept: 0.0,
        }),
        &mut NoObserver,
    )
    .unwrap();

    assert_eq!(fit.termination(), Termination::Converged);
    assert_eq!(fit.iterations(), 0);
    assert!(fit.duality_gap().unwrap() <= fit.stopping_threshold());
}

#[test]
fn gaussian_gap_checks_skip_intermediate_iterates_and_certify_the_iteration_limit() {
    let x = Matrix::from_rows(&[
        &[1.0, 2.0, -1.0],
        &[2.0, -1.0, 0.0],
        &[3.0, 4.0, 1.0],
        &[-2.0, 1.0, 2.0],
        &[1.0, 0.0, 0.0],
    ]);
    let datafit = Gaussian::new(&[3.0, -1.0, 4.0, 0.0, 2.0]);
    let problem = PenalizedProblem::new(&x, datafit, Slope::new(vec![0.3, 0.1, 0.05]))
        .normalize(Normalization::None);
    let solver = HybridCoordinateDescent::<Vec<f64>>::new()
        .working_sets(false)
        .step_policy(HybridStep::FixedBound)
        .check_every(1)
        .max_iterations(5)
        .terminate_on(StoppingCriterion::duality_gap(1e-20));
    for screening in [false, true] {
        let fit = problem
            .fit_with(&solver.clone().screening(screening))
            .unwrap();
        assert_eq!(fit.termination(), Termination::IterationLimit);
        assert_eq!(fit.diagnostic_checks(), 6);
        assert!(fit.screening_diagnostics().certificate_passes < fit.diagnostic_checks());
        assert_eq!(fit.stopping_value(), fit.duality_gap().unwrap());
        let objective = datafit.value(&fit.predict(&x).unwrap()).unwrap()
            + problem.penalty().value(fit.coefficients()).unwrap();
        assert!((fit.stopping_value() - (objective - fit.dual_objective().unwrap())).abs() < 1e-10);
    }
}

#[test]
fn clustered_screening_skips_passes_when_the_zero_test_cannot_succeed() {
    let x = fixture();
    let y = [0.0, 2.0, -4.0, 3.0, -1.0, 2.0];
    let penalty = ClusteredLasso::new(0.375, 0.125);
    let problem =
        PenalizedProblem::new(&x, Gaussian::new(&y), penalty).normalize(Normalization::None);
    let solver = HybridCoordinateDescent::<Vec<f64>>::new()
        .check_every(1)
        .max_iterations(5)
        .step_policy(HybridStep::FixedBound)
        .tolerance(1e-20);
    let fit = problem.fit_with(&solver).unwrap();
    let diagnostics = fit.screening_diagnostics();
    assert!(fit.diagnostic_checks() > 1);
    assert_eq!(diagnostics.certificate_passes, 1);
    assert_eq!(diagnostics.zero_tests, 0);
    assert!(fit.duality_gap().is_some());
}

#[test]
fn stationary_gaussian_fit_still_requires_a_certificate_within_tolerance() {
    let x = Matrix::from_rows(&[&[-1.0], &[1.0]]);
    let y = [-2.0, 2.0];
    let problem = PenalizedProblem::new(
        &x,
        Gaussian::new(&y).fit_intercept(false),
        ClusteredLasso::new(0.5, 0.0),
    )
    .normalize(Normalization::None);
    let solver = HybridCoordinateDescent::<Vec<f64>>::new()
        .screening(false)
        .check_every(1)
        .max_iterations(7);
    for (relative, termination) in [
        (1e-6, Termination::Converged),
        (1e-30, Termination::IterationLimit),
    ] {
        let fit = problem
            .fit_with(
                &solver
                    .clone()
                    .terminate_on(StoppingCriterion::duality_gap(relative)),
            )
            .unwrap();
        assert_eq!(fit.coefficients(), &[1.5]);
        assert_eq!(fit.termination(), termination);
        assert_eq!(fit.stopping_value(), fit.duality_gap().unwrap());
        if termination == Termination::Converged {
            assert_eq!(fit.iterations(), 1);
            assert!(fit.stopping_value() <= fit.stopping_threshold());
        } else {
            assert!(fit.stopping_value() > fit.stopping_threshold());
        }
    }
}

fn compare_binomial<P: ReducedCoordinatePenalty + Clone>(penalty: P) {
    let x = fixture();
    let y = [0.1, 0.9, 0.1, 0.9, 0.1, 0.9];
    let problem =
        PenalizedProblem::new(&x, Binomial::new(&y), penalty).normalize(Normalization::None);
    let options = HybridCoordinateDescent::<Vec<f64>>::new()
        .tolerance(1e-9)
        .check_every(1);
    let fit = problem.fit_with(&options).unwrap();
    let reference = problem.fit_with(&options.screening(false)).unwrap();
    assert_eq!(fit.termination(), Termination::Converged);
    assert_eq!(reference.termination(), Termination::Converged);
    assert_eq!(fit.screening_diagnostics().screened_features, 3);
    assert!(fit.screening_diagnostics().certificate_passes >= 2);
    assert!(fit.screening_diagnostics().certificate_passes <= fit.outer_iterations() + 1);
    assert!(fit.duality_gap().unwrap() < 1e-8);
    assert!((fit.objective() - reference.objective()).abs() < 1e-12);
    for (&actual, &expected) in fit.coefficients().iter().zip(reference.coefficients()) {
        assert!((actual - expected).abs() < 1e-7);
    }
    assert!(reference.duality_gap().is_none());
}

#[test]
fn binomial_certificates_use_original_outer_iterates() {
    compare_binomial(ClusteredLasso::new(0.03, 0.001));
    compare_binomial(ChainFusedLasso::new(0.03, 0.002));
    compare_binomial(Slope::new(vec![0.03, 0.025, 0.02, 0.015]));
}

#[test]
fn binomial_gap_stopping_checks_the_full_accepted_outer_iterate() {
    let x = fixture();
    let y = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    let datafit = Binomial::new(&y);
    let penalty = ClusteredLasso::new(0.03, 0.001);
    let problem =
        PenalizedProblem::new(&x, datafit, penalty.clone()).normalize(Normalization::None);
    let mean: f64 = 1.0 / 3.0;
    let null_loss = -mean * mean.ln() - (1.0 - mean) * (1.0 - mean).ln();
    let relative = 1e-7;
    for screening in [false, true] {
        let solver = HybridCoordinateDescent::<Vec<f64>>::new()
            .screening(screening)
            .check_every(1)
            .terminate_on(StoppingCriterion::duality_gap(relative));
        for (limit, termination) in [
            (1, Termination::IterationLimit),
            (100, Termination::Converged),
        ] {
            let fit = problem
                .fit_with(&solver.clone().max_outer_iterations(limit))
                .unwrap();
            assert_eq!(fit.termination(), termination);
            assert_eq!(fit.stopping_value(), fit.duality_gap().unwrap());
            assert!((fit.stopping_threshold() - relative * null_loss).abs() < 1e-20);
            let eta = fit.predict(&x).unwrap();
            let objective =
                datafit.value(&eta).unwrap() + penalty.value(fit.coefficients()).unwrap();
            assert!((objective - fit.objective()).abs() < 1e-12);
            let dual = fit.dual_objective().unwrap();
            assert!((objective - dual - fit.stopping_value()).abs() < 1e-10);
            assert_eq!(
                fit.stopping_value() <= fit.stopping_threshold(),
                termination == Termination::Converged
            );
            if termination == Termination::Converged {
                assert_eq!(
                    fit.screening_diagnostics().screened_features,
                    if screening { 3 } else { 0 }
                );
            }
        }
    }
}

#[test]
fn binomial_gap_stopping_retains_stationary_fits_with_loose_certificates() {
    let x = Matrix::from_rows(&[&[0.0, 0.0], &[0.0, 0.0]]);
    let problem = PenalizedProblem::new(
        &x,
        Binomial::new(&[0.0, 1.0]),
        ClusteredLasso::new(0.0, 0.1),
    );
    let solver = HybridCoordinateDescent::<Vec<f64>>::new().max_outer_iterations(2);
    assert_eq!(problem.fit_with(&solver).unwrap().stopping_value(), 0.0);

    let fit = problem
        .fit_with(&solver.terminate_on(StoppingCriterion::duality_gap(1e-6)))
        .unwrap();
    assert_eq!(fit.termination(), Termination::IterationLimit);
    assert_eq!(fit.outer_iterations(), 0);
    assert_eq!(fit.dual_certificate().unwrap(), &[0.0; 2]);
    assert!(fit.stopping_value() > fit.stopping_threshold());
}

#[test]
fn binomial_boundary_responses_have_zero_null_loss_with_an_intercept() {
    let x = Matrix::from_rows(&[&[0.0], &[0.0], &[0.0]]);
    let problem = PenalizedProblem::new(&x, Binomial::new(&[1.0; 3]), Slope::new(vec![0.1]));
    let solver = HybridCoordinateDescent::<Vec<f64>>::new().max_outer_iterations(3);
    for (absolute, termination) in [
        (0.0, Termination::IterationLimit),
        (0.2, Termination::Converged),
    ] {
        let fit = problem
            .fit_with(&solver.clone().terminate_on(StoppingCriterion::DualityGap {
                absolute,
                relative: 1e-6,
            }))
            .unwrap();
        assert_eq!(fit.stopping_threshold(), absolute);
        assert_eq!(fit.termination(), termination);
        assert!(fit.stopping_value() > 0.0);
    }
}

#[test]
fn full_hybrid_check_uses_narrow_working_set_for_predictor_and_scores_every_feature() {
    let x = Matrix::from_rows(&[
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        &[3.0, 2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
    ]);
    let y = [1.0, 7.0];
    let datafit = Gaussian::new(&y);
    let problem =
        PenalizedProblem::new(&x, datafit, Slope::new(vec![0.1; 8])).normalize(Normalization::None);
    let mut design = NativeDesign::<_, Vec<f64>>::new_screenable(problem.prepare(true).unwrap());
    let mut work = Workspace::<Slope>::new(y.len(), 8);
    work.coefficients[0] = 2.0;
    work.intercept = 0.5;
    work.working.begin(
        WorkingSetPolicy::Adaptive {
            initial_size: 1,
            prune: false,
        },
        false,
        &work.coefficients,
    );

    x.visits.set(0);
    let full = work
        .diagnostics(&mut design, datafit, problem.penalty(), 1.0, 0)
        .unwrap();
    let full_visits = x.visits.get();
    assert_eq!(work.product, [2.5, 6.5]);
    let gradient = work.gradient.clone();
    let scores = work.working.scores.clone();
    assert!(scores[7] > 0.0);
    work.working.select(
        &work.coefficients,
        &work.screening.zeroed,
        false,
        false,
        0.0,
    );
    assert_eq!(work.working.active, [0]);

    work.gradient.fill(0.0);
    work.full_intercept_gradient = None;
    x.visits.set(0);
    let selected = work
        .diagnostics(&mut design, datafit, problem.penalty(), 1.0, 1)
        .unwrap();
    assert_eq!(work.product, [2.5, 6.5]);
    assert_eq!(work.gradient, gradient);
    assert_eq!(work.working.scores, scores);
    assert_eq!(selected, full);
    assert!(x.visits.get() < full_visits);
}

#[test]
fn screened_hybrid_products_and_aggregates_skip_matrix_entries() {
    let x = fixture();
    let y = [-3.0, 3.0, -3.0, 3.0, -3.0, 3.0];
    let penalty = ClusteredLasso::new(0.3, 0.01);
    let datafit = Gaussian::new(&y).fit_intercept(false);
    let problem = PenalizedProblem::new(&x, datafit, penalty).normalize(Normalization::None);
    let mut design = NativeDesign::<_, Vec<f64>>::new_screenable(problem.prepare(false).unwrap());
    let mut work = Workspace::<ClusteredLasso>::new(y.len(), 4);
    let (objective, _) = work
        .diagnostics(&mut design, datafit, problem.penalty(), 1.0, 0)
        .unwrap();
    assert!(
        work.screening
            .check(
                &mut design,
                &datafit,
                problem.penalty(),
                &work.coefficients,
                &work.product,
                objective,
                0,
                true,
            )
            .unwrap()
    );
    assert_eq!(work.screening.active, [0]);
    x.visits.set(0);
    work.prepare(&mut design, datafit, 0).unwrap();
    assert_eq!(x.visits.get(), 0);
    assert_eq!(&work.gradient[1..], &[0.0; 3]);
    work.state.set_screened(&work.screening.zeroed);
    x.visits.set(0);
    work.state
        .rebuild(design.matrix(), &work.coefficients, &work.residual, 0)
        .unwrap();
    assert_eq!(x.visits.get(), y.len());
    work.state
        .sweep::<std::convert::Infallible>(
            &mut work.coefficients,
            &mut work.intercept,
            false,
            problem.penalty(),
            0,
        )
        .unwrap();
    assert_eq!(&work.coefficients[1..], [0.0; 3]);
}
