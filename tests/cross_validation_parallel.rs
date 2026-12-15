//! Parallel fold execution and reproducibility on an owned matrix backend.

#![cfg(all(feature = "parallel", feature = "nalgebra_v0_34"))]

use nalgebra::{DMatrix, DVector};
use rayon::ThreadPoolBuilder;
use shrinkage::{
    CrossValidation, CrossValidationError, CrossValidationFit, FoldAssignments, Gaussian,
    HybridCoordinateDescent, L1, Lasso, ParallelPathOptions, PathOptions, PenalizedProblem,
    Problem, ProximalGradient, SelectionRule, Slope, ValidationFit,
};

const Y: [f64; 8] = [-1.0, 0.0, 1.0, 3.0, 2.0, 4.0, 5.0, 1.0];

fn design() -> DMatrix<f64> {
    let rows = [
        [-2.0, 0.0, 1.0],
        [-1.0, 1.0, 0.0],
        [0.0, 0.0, 2.0],
        [1.0, -1.0, 0.0],
        [2.0, 0.0, 1.0],
        [3.0, 1.0, 0.0],
        [4.0, 0.0, -1.0],
        [0.0, 2.0, 0.0],
    ];
    DMatrix::from_fn(Y.len(), 3, |i, j| rows[i][j])
}

fn assert_same<F: ValidationFit, P>(
    design: &DMatrix<f64>,
    actual: &CrossValidationFit<F, P>,
    expected: &CrossValidationFit<F, P>,
) {
    assert_eq!(actual.assignments(), expected.assignments());
    assert_eq!(actual.relative_strengths(), expected.relative_strengths());
    assert_eq!(actual.mean_scores(), expected.mean_scores());
    assert_eq!(actual.standard_errors(), expected.standard_errors());
    assert_eq!(actual.minimum_index(), expected.minimum_index());
    assert_eq!(actual.selected_index(), expected.selected_index());
    assert_eq!(actual.folds().len(), expected.folds().len());
    let paths = actual
        .folds()
        .iter()
        .zip(expected.folds())
        .map(|(actual, expected)| {
            assert_eq!(actual.validation_rows(), expected.validation_rows());
            assert_eq!(actual.scores(), expected.scores());
            (actual.path(), expected.path())
        })
        .chain([(actual.refit_path(), expected.refit_path())]);
    for (actual, expected) in paths {
        assert_eq!(actual.len(), expected.len());
        assert_eq!(actual.lambdas(), expected.lambdas());
        for (actual, expected) in actual.fits().iter().zip(expected.fits()) {
            assert_eq!(
                actual.predict(design).unwrap(),
                expected.predict(design).unwrap()
            );
        }
    }
}

#[test]
fn lasso_paths_match_serial_in_one_and_two_worker_pools() {
    let x = design();
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 1, 2, 0, 1, 2, 0, 1]).unwrap())
        .selection_rule(SelectionRule::OneStandardError);
    let model = Lasso::new(1.0);
    let lambdas = [1.0, 0.3, 0.1];
    let options = PathOptions::new().nlambda(4).lambda_min_ratio(0.1);
    let explicit = model.cross_validate_path(&x, &Y, &lambdas, &cv).unwrap();
    let automatic = model
        .cross_validate_regularization_path(&x, &Y, &options, &cv)
        .unwrap();
    for workers in [1, 2] {
        ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                let result = model
                    .cross_validate_path_parallel(&x, &Y, &lambdas, &cv)
                    .unwrap();
                assert_same(&x, &result, &explicit);
                let result = model
                    .cross_validate_regularization_path_parallel(&x, &Y, &options, &cv)
                    .unwrap();
                assert_same(&x, &result, &automatic);
            });
    }
}

#[test]
fn parallel_paths_clone_penalties_with_fold_local_scratch() {
    let x = design();
    let cv = CrossValidation::new(FoldAssignments::kfold(Y.len(), 3, 42).unwrap());
    let solver = HybridCoordinateDescent::<DVector<f64>>::new();
    let problem = PenalizedProblem::new(&x, Gaussian::new(&Y), Slope::new(vec![1.0, 0.7, 0.5]));
    let candidates = vec![
        Slope::new(vec![1.0, 0.7, 0.5]),
        Slope::new(vec![0.4, 0.2, 0.1]),
    ];
    let options = PathOptions::new().nlambda(3).lambda_min_ratio(0.2);
    let explicit = problem
        .cross_validate_path_with(&solver, candidates.clone(), &cv)
        .unwrap();
    let automatic = problem
        .cross_validate_regularization_path_with(&solver, &options, &cv)
        .unwrap();
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    // Keep the non-Sync base penalty on the thread that calls the CV methods.
    let (parallel_explicit, parallel_automatic) = pool.install(move || {
        let explicit = problem
            .cross_validate_path_parallel_with(&solver, candidates, &cv)
            .unwrap();
        let automatic = problem
            .cross_validate_regularization_path_parallel_with(&solver, &options, &cv)
            .unwrap();
        (explicit, automatic)
    });
    assert_same(&x, &parallel_explicit, &explicit);
    assert_same(&x, &parallel_automatic, &automatic);
}

#[test]
fn parallel_nonconvergence_retains_fold_and_candidate() {
    let x = design();
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 1, 0, 1, 0, 1, 0, 1]).unwrap());
    let problem = PenalizedProblem::new(&x, Gaussian::new(&Y).fit_intercept(false), L1::new(1.0));
    let solver = ProximalGradient::<DVector<f64>>::new()
        .max_iterations(1)
        .initial_step(0.001)
        .tolerance(1e-15);
    let options = PathOptions::new()
        .nlambda(2)
        .lambda_start(1e6)
        .lambda_min_ratio(1e-7);
    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let errors = pool.install(|| {
        [
            problem
                .cross_validate_path_parallel_with(&solver, vec![L1::new(1e6), L1::new(0.1)], &cv)
                .unwrap_err(),
            problem
                .cross_validate_regularization_path_parallel_with(&solver, &options, &cv)
                .unwrap_err(),
        ]
    });
    for error in errors {
        assert!(
            matches!(
                error,
                CrossValidationError::NonConverged {
                    fold: Some(0),
                    candidate: 1,
                }
            ),
            "{error:?}"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn folds_overlap_and_report_the_first_fold_error() {
    use std::{
        sync::{Condvar, Mutex},
        time::Duration,
    };

    use shrinkage::{FitError, LassoFit, PathFit, PathSolver};

    #[derive(Default)]
    struct FailingSolver {
        started: Mutex<usize>,
        both_started: Condvar,
    }

    impl PathSolver<Problem<&DMatrix<f64>, Gaussian<'_>>, L1> for FailingSolver {
        type Fit = LassoFit;
        type Error = FitError;

        fn solve_path(
            &self,
            problem: &Problem<&DMatrix<f64>, Gaussian<'_>>,
            _penalties: Vec<L1>,
        ) -> Result<PathFit<LassoFit, L1>, FitError> {
            let response = problem.datafit().response();
            assert_eq!(response.len(), Y.len() / 2, "unexpected full-data refit");
            let mut started = self.started.lock().unwrap();
            *started += 1;
            self.both_started.notify_all();
            let (started, _) = self
                .both_started
                .wait_timeout_while(started, Duration::from_secs(5), |count| *count < 2)
                .unwrap();
            assert_eq!(*started, 2, "the two folds did not run concurrently");
            Err(FitError::InvalidInput {
                message: format!("training response starts at {}", response[0]),
            })
        }
    }

    let x = design();
    let problem = PenalizedProblem::new(&x, Gaussian::new(&Y), L1::new(1.0));
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 1, 0, 1, 0, 1, 0, 1]).unwrap());
    let error = ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| {
            problem
                .cross_validate_path_parallel_with(
                    &FailingSolver::default(),
                    vec![L1::new(1.0)],
                    &cv,
                )
                .unwrap_err()
        });
    assert!(matches!(
        error,
        CrossValidationError::Fold { fold: 0, source: FitError::InvalidInput { message } }
            if message == "training response starts at 0"
    ));
}

#[test]
fn interval_paths_share_spare_workers_during_cross_validation() {
    let x = design();
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 1, 2, 0, 1, 2, 0, 1]).unwrap());
    let model = Lasso::new(1.0).tolerance(1e-11);
    let options = PathOptions::new().nlambda(21).lambda_min_ratio(0.1);
    let parallel = ParallelPathOptions::new().anchor_stride(5);
    let lambdas = [1.0, 0.8, 0.5, 0.3, 0.2, 0.15, 0.1, 0.05, 0.01];
    let explicit = model.cross_validate_path(&x, &Y, &lambdas, &cv).unwrap();
    let expected = model
        .cross_validate_regularization_path(&x, &Y, &options, &cv)
        .unwrap();
    for workers in [1, 2, 3, 4, 6] {
        let pool = ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let actual = pool.install(|| {
            model
                .cross_validate_regularization_path_with_parallel_paths(
                    &x, &Y, &options, &cv, &parallel,
                )
                .unwrap()
        });
        let actual_explicit = pool.install(|| {
            model
                .cross_validate_path_with_parallel_paths(&x, &Y, &lambdas, &cv, &parallel)
                .unwrap()
        });
        assert_eq!(actual_explicit.selected_index(), explicit.selected_index());
        for (&actual, &expected) in actual_explicit
            .mean_scores()
            .iter()
            .zip(explicit.mean_scores())
        {
            assert!((actual - expected).abs() < 1e-9);
        }
        assert_eq!(actual.selected_index(), expected.selected_index());
        assert_eq!(actual.relative_strengths(), expected.relative_strengths());
        for (actual, expected) in actual.folds().iter().zip(expected.folds()) {
            assert_eq!(actual.path().lambdas(), expected.path().lambdas());
            for (&actual, &expected) in actual.scores().iter().zip(expected.scores()) {
                assert!((actual - expected).abs() < 1e-9);
            }
        }
        assert_eq!(
            actual.refit_path().lambdas(),
            expected.refit_path().lambdas()
        );
    }
}

#[test]
fn interval_cv_reports_nonconvergence_in_fold_and_candidate_order() {
    let x = design();
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 1, 0, 1, 0, 1, 0, 1]).unwrap());
    let model = Lasso::new(1.0)
        .fit_intercept(false)
        .max_iterations(1)
        .tolerance(1e-14);
    let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let error = pool.install(|| {
        model
            .cross_validate_path_with_parallel_paths(
                &x,
                &Y,
                &[1e6, 0.1, 0.01],
                &cv,
                &ParallelPathOptions::new(),
            )
            .unwrap_err()
    });
    assert!(
        matches!(
            error,
            CrossValidationError::NonConverged {
                fold: Some(0),
                candidate: 1
            }
        ),
        "{error:?}"
    );
}
