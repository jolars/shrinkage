use std::cell::Cell;

use lazymatrix::MatrixShape;

use super::*;

struct Sparse {
    nrows: usize,
    columns: Vec<Vec<(usize, f64)>>,
    visits: Cell<usize>,
}

struct Column<'a> {
    matrix: &'a Sparse,
    j: usize,
}

impl MatrixShape for Sparse {
    fn nrows(&self) -> usize {
        self.nrows
    }
    fn ncols(&self) -> usize {
        self.columns.len()
    }
}

impl RawColumns<f64> for Sparse {
    type Column<'a> = Column<'a>;
    fn raw_column(&self, j: usize) -> Self::Column<'_> {
        Column { matrix: self, j }
    }
}

impl RawColumn<f64> for Column<'_> {
    fn len(&self) -> usize {
        self.matrix.nrows
    }
    fn stored_len(&self) -> usize {
        self.matrix.columns[self.j].len()
    }
    fn for_each_stored(&self, mut f: impl FnMut(usize, f64)) {
        for &(i, value) in &self.matrix.columns[self.j] {
            self.matrix.visits.set(self.matrix.visits.get() + 1);
            f(i, value);
        }
    }
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10 * (1.0 + b.abs()), "{a} != {b}");
}

#[test]
fn gram_cache_waits_for_a_coordinate_sweep() {
    let raw = faer::mat![[1.0], [0.0], [-1.0]];
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    let datafit = Gaussian::new(&[1.0, 0.0, -1.0]).fit_intercept(false);
    let solver = CoordinateDescent::new().precompute_gram(true);
    let mut work = Workspace::new(&matrix, datafit, &solver, 1).unwrap();
    let null = solve_with_workspace(
        &matrix,
        None,
        datafit,
        PathPoint::single(&L1::new(1.0)),
        &solver,
        &mut work,
    )
    .unwrap();
    assert_eq!(null.iterations, 0);
    assert!(work.gram.is_none());

    let fit = solve_with_workspace(
        &matrix,
        None,
        datafit,
        PathPoint::single(&L1::new(0.5)),
        &solver,
        &mut work,
    )
    .unwrap();
    assert_eq!(fit.termination, Termination::Converged);
    close(fit.coefficients[0], 0.25);
    assert!(work.gram.is_some());
}

#[test]
fn automatic_gram_cache_accounts_for_path_length_and_design_shape() {
    let y = vec![1.0; 512];
    let datafit = Gaussian::new(&y).fit_intercept(false);
    let solver = CoordinateDescent::new();
    let pending = |columns, points| {
        let raw = faer::Mat::from_fn(512, columns, |i, j| f64::from(i == j));
        let matrix = LazyMatrix::from_column_parts(&raw, None, None);
        Workspace::new(&matrix, datafit, &solver, points)
            .unwrap()
            .pending_gram
    };
    assert!(pending(17, 50).unwrap().ready());
    assert!(pending(128, 50).is_some());
    assert!(pending(128, 1).is_none());
    assert!(pending(512, 50).is_none());
    assert!(PendingGram::automatic(10_000, 2_000, 100).is_none());
}

#[test]
fn native_gram_pays_for_repeated_path_gap_checks_even_with_a_small_support() {
    let (n, p) = (512, 128);
    let x = faer::Mat::from_fn(n, p, |i, j| {
        if (i & (j + 1)).count_ones() % 2 == 0 {
            1.0
        } else {
            -1.0
        }
    });
    let y: Vec<_> = (0..n).map(|i| x[(i, 0)]).collect();
    let problem = crate::Problem::new(&x, Gaussian::new(&y).fit_intercept(false))
        .normalize(crate::Normalization::None)
        .with_native_gram();
    let solver = CoordinateDescent::new();
    let penalties: Vec<_> = (0..24).map(|i| L1::new(1.0 - i as f64 * 0.02)).collect();
    let path = problem
        .with_solver(&solver)
        .fit_path(crate::Explicit::new(penalties.clone()))
        .unwrap();
    assert_eq!(path.fits()[0].iterations(), 0);
    for (fit, penalty) in path.fits().iter().zip(&penalties) {
        close(fit.coefficients()[0], 1.0 - penalty.lambda);
        assert!(fit.duality_gap() <= fit.stopping_threshold());
    }
    assert_eq!(path.fits()[2].working_set_diagnostics().full_checks, 1);
    let residual = problem
        .with_solver(&solver.precompute_gram(false))
        .fit_path(crate::Explicit::new(penalties))
        .unwrap();
    assert_eq!(residual.fits()[2].working_set_diagnostics().full_checks, 2);
}

#[test]
fn automatic_gram_cache_skips_paths_with_little_coordinate_work() {
    let rows = 512;
    let columns = 64;
    let raw = faer::Mat::from_fn(rows, columns, |i, j| {
        if (i & (j + 1)).count_ones() % 2 == 0 {
            1.0
        } else {
            -1.0
        }
    });
    let y: Vec<_> = (0..rows).map(|i| raw[(i, 0)]).collect();
    let design = LazyMatrix::from_column_parts(&raw, None, None);
    let datafit = Gaussian::new(&y).fit_intercept(false);
    let points = 8;
    let solver = CoordinateDescent::new();
    let mut work = Workspace::new(&design, datafit, &solver, points).unwrap();
    for i in 0..points {
        let penalty = L1::new(1.0 - i as f64 * 0.01);
        let fit = solve_with_workspace(
            &design,
            None,
            datafit,
            PathPoint::single(&penalty),
            &solver,
            &mut work,
        )
        .unwrap();
        assert_eq!(fit.termination, Termination::Converged);
        assert!(work.gram.is_none());
    }
}

#[test]
fn gram_path_checks_progress_in_gram_space_and_certifies_each_returned_point() {
    let rows = 256;
    let x = faer::Mat::from_fn(rows, 2, |i, j| {
        let common = if i % 2 == 0 { 1.0 } else { -1.0 };
        let difference = if i % 4 < 2 { 0.1 } else { -0.1 };
        common + j as f64 * difference
    });
    let y: Vec<_> = (0..rows).map(|i| x[(i, 0)] - 1.5 * x[(i, 1)]).collect();
    let lambdas = [
        0.001, 0.0009, 0.0008, 0.0007, 0.0006, 0.0005, 0.0004, 0.0003,
    ];
    let model = crate::Lasso::new(lambdas[0])
        .normalize(crate::Normalization::None)
        .fit_intercept(false)
        .terminate_on(StoppingCriterion::duality_gap(1e-8));
    let path = model
        .clone()
        .precompute_gram(true)
        .fit_path(&x, &y, &lambdas)
        .unwrap();
    let automatic = model.fit_path(&x, &y, &lambdas).unwrap();
    for cached_path in [&path, &automatic] {
        let gram_checks: usize = cached_path
            .fits()
            .iter()
            .map(|fit| fit.working_set_diagnostics().full_checks)
            .sum();
        assert!(
            gram_checks <= lambdas.len() + 4,
            "{gram_checks} checks on training rows for {} path points",
            lambdas.len()
        );
        for (fit, lambda) in cached_path.fits().iter().zip(lambdas) {
            let dual = fit.dual_certificate();
            let residual: Vec<_> = (0..rows)
                .map(|i| {
                    y[i] - x[(i, 0)] * fit.coefficients()[0] - x[(i, 1)] * fit.coefficients()[1]
                })
                .collect();
            for j in 0..2 {
                let correlation: f64 = (0..rows).map(|i| x[(i, j)] * dual[i]).sum();
                assert!(correlation.abs() <= lambda + 1e-15);
            }
            let primal = residual.iter().map(|r| r * r).sum::<f64>() / (2 * rows) as f64
                + lambda * fit.coefficients().iter().map(|b| b.abs()).sum::<f64>();
            let dual_objective: f64 = y
                .iter()
                .zip(dual)
                .map(|(&y, &d)| y * d - rows as f64 * d * d / 2.0)
                .sum();
            assert_eq!(fit.termination(), Termination::Converged);
            assert!(primal - dual_objective <= fit.stopping_threshold() + 1e-15);
        }
    }
}

#[test]
fn identity_column_summaries_reuse_the_raw_sum() {
    let raw = Sparse {
        nrows: 5,
        columns: vec![vec![(0, 2.0), (3, -1.0)]],
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    let summary = ColumnSummary::new(&matrix.column(0)).unwrap();
    close(summary.raw_sum, 1.0);
    close(summary.sum, 1.0);
    close(summary.norm_squared, 5.0);
    assert_eq!(raw.visits.get(), 4);
}

#[test]
fn fixed_intercept_diagnostics_share_one_correlation_pass() {
    let raw = Sparse {
        nrows: 5,
        columns: vec![vec![(0, 2.0), (3, -1.0)], vec![(1, 4.0), (4, 3.0)]],
        visits: Cell::new(0),
    };
    let y = [2.0, -1.0, 4.0, 0.0, 3.0];
    for (centers, scales) in [
        (None, None),
        (None, Some(vec![0.8, 2.0])),
        (Some(vec![0.2, 1.4]), Some(vec![0.8, 2.0])),
    ] {
        let matrix = LazyMatrix::from_column_parts(&raw, centers, scales);
        for fit_intercept in [false, true] {
            for lambda in [0.0, 0.2, 100.0] {
                let datafit = Gaussian::new(&y).fit_intercept(fit_intercept);
                let mut work =
                    Workspace::new(&matrix, datafit, &CoordinateDescent::new(), 1).unwrap();
                work.coefficients.copy_from_slice(&[0.3, -0.6]);
                work.intercept = if fit_intercept { 0.5 } else { 0.0 };
                work.residual
                    .refresh(
                        &matrix,
                        &y,
                        &work.coefficients,
                        work.intercept,
                        (&work.summaries, &mut work.cache),
                        1,
                    )
                    .unwrap();
                raw.visits.set(0);
                let check = diagnostics(
                    Some((&matrix, &work.cache)),
                    &y,
                    (
                        &work.coefficients,
                        work.intercept,
                        &mut work.dual_certificate,
                        &mut work.dual_correlations,
                        &mut work.correlations,
                    ),
                    &work.residual,
                    &work.summaries,
                    (datafit, L1::new(lambda)),
                    1,
                )
                .unwrap();
                let stored_entries: usize = raw.columns.iter().map(Vec::len).sum();
                assert_eq!(
                    raw.visits.get(),
                    stored_entries * if fit_intercept { 2 } else { 1 },
                    "fit_intercept={fit_intercept}, lambda={lambda}"
                );

                let residual: Vec<_> = work
                    .residual
                    .base
                    .iter()
                    .map(|base| base + work.residual.offset)
                    .collect();
                let mut violation = if fit_intercept {
                    (residual.iter().sum::<f64>() / 5.0).abs()
                } else {
                    0.0
                };
                for j in 0..2 {
                    let center = matrix
                        .normalization()
                        .centers()
                        .map_or(0.0, |values| values[j]);
                    let scale = matrix
                        .normalization()
                        .scales()
                        .map_or(1.0, |values| values[j]);
                    let column: Vec<_> = (0..5)
                        .map(|i| {
                            let raw_value: f64 = raw.columns[j]
                                .iter()
                                .filter(|&&(row, _)| row == i)
                                .map(|&(_, value)| value)
                                .sum();
                            (raw_value - center) / scale
                        })
                        .collect();
                    let primal: f64 = column
                        .iter()
                        .zip(&residual)
                        .map(|(value, residual)| value * residual)
                        .sum::<f64>()
                        / 5.0;
                    let dual: f64 = column
                        .iter()
                        .zip(&work.dual_certificate)
                        .map(|(value, theta)| value * theta)
                        .sum();
                    close(work.correlations[j], primal);
                    close(work.dual_correlations[j] * check.dual_scale, dual);
                    assert!(dual.abs() <= lambda + 1e-12);
                    violation =
                        violation.max(coordinate_violation(work.coefficients[j], primal, lambda));
                }
                close(check.kkt_violation, violation);
                let dual = y
                    .iter()
                    .zip(&work.dual_certificate)
                    .map(|(target, theta)| target * theta)
                    .sum::<f64>()
                    - 2.5
                        * work
                            .dual_certificate
                            .iter()
                            .map(|theta| theta * theta)
                            .sum::<f64>();
                close(check.dual_objective, dual);
                close(check.duality_gap, check.objective - dual);
                if fit_intercept {
                    close(work.dual_certificate.iter().sum(), 0.0);
                }
            }
        }
    }
}

#[test]
fn subnormal_dual_candidates_preserve_residual_kkt_correlations() {
    let raw = Sparse {
        nrows: 4,
        columns: vec![vec![(0, 1e150)]],
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    for target in [f64::from_bits(1), f64::from_bits(3), f64::MIN_POSITIVE] {
        let fit = solve(
            &matrix,
            None,
            Gaussian::new(&[target, 0.0, 0.0, 0.0]).fit_intercept(false),
            L1::new(0.0),
            &CoordinateDescent::new().tolerance(1e-190).max_iterations(1),
        )
        .unwrap();
        assert_eq!(fit.termination, Termination::IterationLimit);
        assert_eq!(fit.iterations, 1);
        assert_eq!(fit.coefficients, [0.0]);
        assert_eq!(fit.kkt_violation, (1e150 * target) / 4.0);
    }
}

#[test]
fn dense_update_keeps_centering_separate_and_checks_overflow() {
    let raw = faer::Mat::from_fn(69, 1, |i, _| if i == 68 { 4.0 } else { 0.0 });
    let matrix = LazyMatrix::from_column_parts(&raw, Some(vec![0.25]), Some(vec![2.0]));
    let column = matrix.column(0);
    let summary = ColumnSummary::new(&column).unwrap();
    let mut residual = Residual::new(&[1.0; 69], 0.0).unwrap();
    residual.subtract_column(&column, &summary, 0.5, 1).unwrap();
    assert_eq!(residual.base[0], 1.0);
    assert_eq!(residual.base[68], 0.0);
    assert_eq!(residual.base_sum, 68.0);
    assert_eq!(residual.offset, 0.0625);

    let error = residual
        .subtract_column(&column, &summary, f64::MAX, 2)
        .unwrap_err();
    assert_eq!(error.operation, "updating residuals");
    assert_eq!(error.iteration, 2);
}

#[test]
fn coordinate_update_and_cached_dot_visit_only_stored_entries() {
    for nrows in [10, 100_000] {
        let raw = Sparse {
            nrows,
            columns: vec![vec![(1, 2.0), (5, -3.0), (8, 0.0)]],
            visits: Cell::new(0),
        };
        let matrix = LazyMatrix::from_column_parts(&raw, Some(vec![0.25]), Some(vec![2.0]));
        let column = matrix.column(0);
        let summary = ColumnSummary::new(&column).unwrap();
        let mut residual = Residual::new(&vec![1.0; nrows], 0.0).unwrap();
        raw.visits.set(0);
        residual.subtract_column(&column, &summary, 0.5, 1).unwrap();
        assert_eq!(raw.visits.get(), 3);
        close(residual.base[0], 1.0);
        close(residual.base[1], 0.5);
        close(residual.base[5], 1.75);
        close(residual.offset, 0.0625);
        raw.visits.set(0);
        let dot = residual.dot(&column, &summary, 1).unwrap();
        assert_eq!(raw.visits.get(), 3);
        let expected: f64 = (0..nrows)
            .map(|i| {
                let raw = match i {
                    1 => 2.0,
                    5 => -3.0,
                    _ => 0.0,
                };
                let x = (raw - 0.25) / 2.0;
                x * (1.0 - 0.5 * x)
            })
            .sum();
        close(dot, expected);
    }
}

#[test]
fn repeated_updates_and_refresh_match_materialized_residuals() {
    let raw = Sparse {
        nrows: 5,
        columns: vec![vec![(0, 2.0), (3, -1.0)], vec![(1, 4.0), (4, 3.0)]],
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, Some(vec![0.2, 1.4]), Some(vec![0.8, 2.0]));
    let summaries: Vec<_> = (0..2)
        .map(|j| ColumnSummary::new(&matrix.column(j)).unwrap())
        .collect();
    let explicit = [
        [2.25, -0.7],
        [-0.25, 1.3],
        [-0.25, -0.7],
        [-1.5, -0.7],
        [-0.25, 0.8],
    ];
    let y = [2.0, -1.0, 4.0, 0.0, 3.0];
    let mut coefficients = [0.0; 2];
    let mut intercept = 0.5;
    let mut residual = Residual::new(&y, intercept).unwrap();
    for iteration in 1..=250 {
        let j = iteration % 2;
        let delta = if iteration % 3 == 0 { -0.023 } else { 0.017 };
        coefficients[j] += delta;
        residual
            .subtract_column(&matrix.column(j), &summaries[j], delta, iteration)
            .unwrap();
        intercept += 0.003;
        residual.offset -= 0.003;
        if iteration % CHECK_INTERVAL == 0 {
            residual
                .refresh(
                    &matrix,
                    &y,
                    &coefficients,
                    intercept,
                    (&summaries, &mut design::ColumnCache::default()),
                    iteration,
                )
                .unwrap();
        }
        let reference: Vec<_> = explicit
            .iter()
            .zip(y)
            .map(|(row, y)| y - intercept - row[0] * coefficients[0] - row[1] * coefficients[1])
            .collect();
        for (&base, &expected) in residual.base.iter().zip(&reference) {
            close(base + residual.offset, expected);
        }
        close(residual.base_sum, residual.base.iter().sum());
        close(
            residual.mean(iteration).unwrap(),
            reference.iter().sum::<f64>() / 5.0,
        );
        close(
            residual.loss(iteration).unwrap(),
            reference.iter().map(|r| r * r).sum::<f64>() / 10.0,
        );
        for j in 0..2 {
            close(
                residual
                    .dot(&matrix.column(j), &summaries[j], iteration)
                    .unwrap(),
                explicit
                    .iter()
                    .zip(&reference)
                    .map(|(row, r)| row[j] * r)
                    .sum(),
            );
        }
    }
    // A refresh must discard accumulated cache drift, including drift in the
    // scalar offset, rather than only resumming an already stale residual.
    residual.base_sum += 1.0;
    residual.offset += 0.1;
    residual.base[0] += 0.2;
    residual
        .refresh(
            &matrix,
            &y,
            &coefficients,
            intercept,
            (&summaries, &mut design::ColumnCache::default()),
            250,
        )
        .unwrap();
    for (i, row) in explicit.iter().enumerate() {
        close(
            residual.base[i] + residual.offset,
            y[i] - intercept - row[0] * coefficients[0] - row[1] * coefficients[1],
        );
    }
}

#[test]
fn path_workspace_retains_storage_and_rebuilds_screening_at_each_strength() {
    let raw = Sparse {
        nrows: 4,
        columns: vec![
            vec![(0, -1.0), (1, -1.0), (2, 1.0), (3, 1.0)],
            vec![(0, -1.0), (1, 1.0), (2, -1.0), (3, 1.0)],
        ],
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    let y = [-3.1, -2.9, 2.9, 3.1];
    let datafit = Gaussian::new(&y).fit_intercept(false);
    let options = CoordinateDescent::new().tolerance(1e-10);
    let mut work = Workspace::new(&matrix, datafit, &options, 1).unwrap();
    let pointers = (
        work.coefficients.as_ptr(),
        work.residual.base.as_ptr(),
        work.summaries.as_ptr(),
        work.dual_certificate.as_ptr(),
        work.dual_correlations.as_ptr(),
        work.correlations.as_ptr(),
        work.working.selected.as_ptr(),
        work.screened.as_ptr(),
    );
    let first = solve_with_workspace(
        &matrix,
        None,
        datafit,
        PathPoint {
            penalty: &L1::new(1.0),
            previous: None,
            on_path: true,
        },
        &options,
        &mut work,
    )
    .unwrap();
    assert_eq!(first.termination, Termination::Converged);
    assert!(work.screened[1]);
    assert!(!work.working.selected[1]);
    let repeated = solve_with_workspace(
        &matrix,
        None,
        datafit,
        PathPoint {
            penalty: &L1::new(1.0),
            previous: None,
            on_path: true,
        },
        &options,
        &mut work,
    )
    .unwrap();
    assert_eq!(repeated.iterations, 0);
    let weaker = solve_with_workspace(
        &matrix,
        None,
        datafit,
        PathPoint {
            penalty: &L1::new(0.01),
            previous: None,
            on_path: true,
        },
        &options,
        &mut work,
    )
    .unwrap();
    assert_eq!(weaker.termination, Termination::Converged);
    close(weaker.coefficients[1], 0.09);
    assert!(!work.screened[1]);
    assert!(work.working.selected[1]);
    assert_eq!(
        pointers,
        (
            work.coefficients.as_ptr(),
            work.residual.base.as_ptr(),
            work.summaries.as_ptr(),
            work.dual_certificate.as_ptr(),
            work.dual_correlations.as_ptr(),
            work.correlations.as_ptr(),
            work.working.selected.as_ptr(),
            work.screened.as_ptr(),
        )
    );
    let zero = solve_with_workspace(
        &matrix,
        None,
        datafit,
        PathPoint {
            penalty: &L1::new(0.0),
            previous: None,
            on_path: true,
        },
        &options,
        &mut work,
    )
    .unwrap();
    assert_eq!(zero.termination, Termination::Converged);
    assert!(work.screened.iter().all(|screened| !screened));
}

#[test]
fn path_iteration_limits_keep_optimization_parameters() {
    let raw = Sparse {
        nrows: 3,
        columns: vec![vec![(0, 1.0), (1, 2.0), (2, 3.0)]],
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    let datafit = Gaussian::new(&[2.0, 4.0, 8.0]);
    let options = CoordinateDescent::new().tolerance(1e-12).max_iterations(1);
    let mut work = Workspace::new(&matrix, datafit, &options, 1).unwrap();
    let first = solve_with_workspace(
        &matrix,
        None,
        datafit,
        PathPoint {
            penalty: &L1::new(0.1),
            previous: None,
            on_path: true,
        },
        &options,
        &mut work,
    )
    .unwrap();
    let second = solve_with_workspace(
        &matrix,
        None,
        datafit,
        PathPoint {
            penalty: &L1::new(0.1),
            previous: None,
            on_path: true,
        },
        &options,
        &mut work,
    )
    .unwrap();
    assert_eq!(first.termination, Termination::IterationLimit);
    assert_eq!(second.termination, Termination::IterationLimit);
    assert_eq!(first.iterations, 1);
    assert_eq!(second.iterations, 1);
    assert!(second.objective < first.objective);
    assert!(second.coefficients[0] > first.coefficients[0]);
}

#[test]
fn full_checks_run_when_coordinates_stop_moving() {
    let raw = Sparse {
        nrows: 2,
        columns: vec![vec![(0, -1.0), (1, 1.0)]],
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    for policy in [
        crate::WorkingSetPolicy::Disabled,
        crate::WorkingSetPolicy::EverActive,
        crate::WorkingSetPolicy::Auto,
    ] {
        for criterion in [
            StoppingCriterion::kkt_violation(1e-10),
            StoppingCriterion::duality_gap(1e-10),
        ] {
            let options = CoordinateDescent::new()
                .working_set_policy(policy)
                .terminate_on(criterion);
            let fit = solve(
                &matrix,
                None,
                Gaussian::new(&[-2.0, 2.0]).fit_intercept(false),
                L1::new(0.5),
                &options,
            )
            .unwrap();
            assert_eq!(fit.termination, Termination::Converged);
            assert_eq!(fit.iterations, 2, "{policy:?}, {criterion:?}");
            assert_eq!(fit.working_set.full_checks, 2);
            assert_eq!(fit.working_set.restricted_checks, 0);
            close(fit.coefficients[0], 1.5);
        }
    }
}

#[test]
fn full_checks_include_iteration_limits_between_ten_sweep_boundaries() {
    let raw = Sparse {
        nrows: 2,
        columns: vec![vec![(0, 1.0), (1, 1.0)], vec![(0, 1.0), (1, 1.01)]],
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    for limit in [1, 7, 10, 11, 23] {
        let fit = solve(
            &matrix,
            None,
            Gaussian::new(&[-1.0, 1.0]).fit_intercept(false),
            L1::new(0.0),
            &CoordinateDescent::new()
                .working_sets(false)
                .tolerance(1e-14)
                .max_iterations(limit),
        )
        .unwrap();
        assert_eq!(fit.termination, Termination::IterationLimit);
        assert_eq!(fit.iterations, limit);
        assert_eq!(fit.working_set.full_checks, 1 + limit.div_ceil(10));
        assert_eq!(fit.working_set.restricted_checks, 0);
        let mut work = Workspace::new(
            &matrix,
            Gaussian::new(&[-1.0, 1.0]).fit_intercept(false),
            &CoordinateDescent::new(),
            1,
        )
        .unwrap();
        work.coefficients.copy_from_slice(&fit.coefficients);
        let final_check = work
            .diagnose(
                Some(&matrix),
                Gaussian::new(&[-1.0, 1.0]).fit_intercept(false),
                L1::new(0.0),
                limit,
                None,
            )
            .unwrap();
        close(fit.kkt_violation, final_check.kkt_violation);
        close(fit.objective, final_check.objective);
    }
}

#[test]
fn automatic_initial_set_includes_the_initial_kkt_violators() {
    let raw = Sparse {
        nrows: 64,
        columns: (0..64).map(|j| vec![(j, 1.0)]).collect(),
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    let mut y = [0.0; 64];
    y[..24].fill(1.0);
    for (policy, expected_nonzeros) in [
        (crate::WorkingSetPolicy::Auto, 24),
        (
            crate::WorkingSetPolicy::Adaptive {
                initial_size: 10,
                prune: true,
            },
            10,
        ),
    ] {
        let fit = solve(
            &matrix,
            None,
            Gaussian::new(&y).fit_intercept(false),
            L1::new(0.01),
            &CoordinateDescent::new()
                .working_set_policy(policy)
                .tolerance(1e-12)
                .max_iterations(1),
        )
        .unwrap();
        assert_eq!(
            fit.coefficients.iter().filter(|&&beta| beta != 0.0).count(),
            expected_nonzeros,
            "{policy:?}"
        );
        assert_eq!(fit.working_set.full_checks, 2);
    }
}

#[test]
fn restricted_kkt_progress_admits_an_excluded_feature_before_the_sweep_limit() {
    let orthogonal = 0.19_f64.sqrt();
    let raw = Sparse {
        nrows: 3,
        columns: vec![
            vec![(0, 1.0)],
            vec![(0, -0.9), (1, orthogonal)],
            vec![(2, 1.0)],
            vec![],
        ],
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    let y = [1.0, 1.9 / orthogonal, 0.5];
    let fit = solve(
        &matrix,
        None,
        Gaussian::new(&y).fit_intercept(false),
        L1::new(0.01),
        &CoordinateDescent::new()
            .screening(false)
            .working_set_policy(WorkingSetPolicy::Adaptive {
                initial_size: 2,
                prune: false,
            })
            .max_iterations(CHECK_INTERVAL + 1),
    )
    .unwrap();
    // At the first restricted check, the maximum violation is between 10%
    // and 30% of its initial value, and the third predictor is still excluded.
    assert_eq!(fit.termination, Termination::IterationLimit);
    assert_eq!(fit.working_set.full_checks, 3);
    assert!(fit.coefficients[2] > 0.0);
}

#[test]
fn restricted_progress_expands_the_working_set_until_all_violations_are_resolved() {
    let raw = Sparse {
        nrows: 24,
        columns: (0..24).map(|j| vec![(j, 1.0)]).collect(),
        visits: Cell::new(0),
    };
    let matrix = LazyMatrix::from_column_parts(&raw, None, None);
    let fit = solve(
        &matrix,
        None,
        Gaussian::new(&[1.0; 24]).fit_intercept(false),
        L1::new(0.01),
        &CoordinateDescent::new()
            .working_set_policy(crate::WorkingSetPolicy::Adaptive {
                initial_size: 10,
                prune: true,
            })
            .tolerance(1e-12),
    )
    .unwrap();
    assert_eq!(fit.termination, Termination::Converged);
    assert!(fit.iterations < CHECK_INTERVAL);
    assert_eq!(fit.working_set.full_checks, 4);
    assert!(fit.working_set.restricted_checks > 0);
    assert_eq!(fit.working_set.peak_active_dimension, 24);
    for coefficient in fit.coefficients {
        close(coefficient, 0.76);
    }
}

#[test]
fn dense_correlations_follow_the_portable_matrix_policy() {
    use lazymatrix::{Execution, Simd};

    // Fusing the second product with the first leaves a nonzero remainder.
    let delta = 2.0_f64.powi(-27);
    let check = |n, p| {
        let x = faer::Mat::from_fn(n, p, |i, _| match i {
            0 => -1.0,
            16 => 1.0 + delta,
            _ => 0.0,
        });
        let data = (&x).with_execution(Execution::default().with_simd(Simd::Portable));
        let matrix = LazyMatrix::from_column_parts(data, None, None);
        let mut y = vec![0.0; n];
        y[0] = 1.0;
        y[16] = 1.0 - delta;
        let residual = Residual::new(&y, 0.0).unwrap();
        let column = matrix.column(0);
        let summary = ColumnSummary::new(&column).unwrap();
        let expected = column.dot_with_sum(&y, residual.base_sum);
        assert_eq!(residual.dot(&column, &summary, 1).unwrap(), expected);
        let mut correlations = vec![f64::NAN; p];
        column_dots(&matrix, &y, residual.base_sum, &mut correlations);
        assert_eq!(correlations, vec![expected; p]);
    };
    check(69, 1);
    #[cfg(feature = "parallel")]
    rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap()
        .install(|| check(4097, 64));
}

#[cfg(feature = "experimental-block-reader")]
#[test]
fn cached_columns_reload_when_the_working_set_changes() {
    use lazymatrix::{BinaryLayout, BinaryMatrix, BufferedMatrix, ByteOrder};
    let reader = BinaryMatrix::<f64>::open_with_options(
        "tests/fixtures/buffered/bigmemory.bin",
        [11, 3],
        BinaryLayout::ColumnMajor,
        ByteOrder::LittleEndian,
        0,
    )
    .unwrap();
    let mut buffer = [0.; 4];
    let matrix = BufferedMatrix::with_buffer(&reader, [4, 1], &mut buffer[..]);
    let normalized = LazyMatrix::from_column_parts(&matrix, None, None);
    let design = FileColumns(&normalized, None);
    let mut cache = design::ColumnCache::new(11 * 8, 11, 3);
    for j in [0, 2, 2, 1, 0] {
        let mut reference = design::ColumnCache::default();
        let expected = design.load(j, &[], &mut reference).unwrap();
        cache.begin_sweep();
        let actual = design.load(j, &[j], &mut cache).unwrap();
        assert_eq!(actual.raw().dense_values(), expected.raw().dense_values());
    }
}

#[cfg(feature = "experimental-block-reader")]
#[test]
fn checks_and_sweeps_reuse_columns_by_feature_after_reordering() {
    use lazymatrix::{BufferedMatrix, DenseBlock, MatrixErrorType, ReadBlock};
    use std::{convert::Infallible, ops::Range};

    struct Reader(Cell<usize>);
    impl MatrixShape for Reader {
        fn nrows(&self) -> usize {
            19
        }
        fn ncols(&self) -> usize {
            4
        }
    }
    impl MatrixErrorType for Reader {
        type Error = Infallible;
    }
    impl ReadBlock<f64> for Reader {
        fn read_block<'a>(
            &self,
            rows: Range<usize>,
            cols: Range<usize>,
            dst: &'a mut [f64],
        ) -> Result<DenseBlock<'a, f64>, Self::Error> {
            assert_eq!(cols.len(), 1);
            self.0.set(self.0.get() + 1);
            let dst = &mut dst[..rows.len()];
            for (v, i) in dst.iter_mut().zip(rows) {
                *v = (i + 1 + 20 * cols.start) as f64;
            }
            Ok(DenseBlock::new(dst, dst.len(), 1))
        }
    }
    let reader = Reader(Cell::new(0));
    let mut buffer = [0.; 19];
    let matrix = BufferedMatrix::with_buffer(&reader, [19, 1], &mut buffer[..]);
    let normalized = LazyMatrix::from_column_parts(&matrix, Some(vec![1.5; 4]), Some(vec![3.; 4]));
    let design = FileColumns(&normalized, None);
    let mut cache = design::ColumnCache::new(3 * 19 * 8, 19, 4);
    let x = vec![1.; 19];
    let y = (0..19).map(|i| i as f64).collect::<Vec<_>>();
    let check = |cache: &design::ColumnCache| {
        let (mut u, mut v) = (vec![0.; 4], vec![0.; 4]);
        reader.0.set(0);
        design
            .paired_dots(cache, [(&x, 19.), (&y, 171.)], [&mut u, &mut v])
            .unwrap();
        (u, v)
    };
    let expected = check(&cache);
    assert_eq!(reader.0.get(), 4);
    cache.begin_sweep();
    for j in [1, 2, 3] {
        design.load(j, &[1, 2, 3], &mut cache).unwrap();
    }
    reader.0.set(0);
    // Inserting feature 0 at the front keeps features 1 and 2 resident.
    cache.begin_sweep();
    for j in [0, 1, 2] {
        design.load(j, &[0, 1, 2], &mut cache).unwrap();
    }
    assert_eq!(reader.0.get(), 1);
    // A check can use a cached feature. Checking an uncached feature
    // must not evict a resident one or admit it into the cache.
    for j in [2, 0, 1, 3, 3, 0, 1, 2] {
        let column = design.load(j, &[], &mut cache).unwrap();
        assert_eq!(column.raw().dense_values().unwrap()[0], (1 + 20 * j) as f64);
    }
    assert_eq!(reader.0.get(), 3);
    assert_eq!(check(&cache), expected);
    assert_eq!(reader.0.get(), 1);

    // A short sweep leaves unused eviction candidates. The next sweep
    // must protect its own prefix, even if it exceeds the cache budget.
    reader.0.set(0);
    cache.begin_sweep();
    design.load(3, &[3], &mut cache).unwrap();
    for _ in 0..2 {
        cache.begin_sweep();
        for j in 0..4 {
            design.load(j, &[0, 1, 2, 3], &mut cache).unwrap();
        }
    }
    // One replacement each way, plus two uncached reads of feature 3.
    assert_eq!(reader.0.get(), 4);
    assert_eq!(check(&cache), expected);
    assert_eq!(reader.0.get(), 1);
}

#[cfg(all(feature = "experimental-block-reader", feature = "parallel"))]
#[test]
fn parallel_paired_scans_report_the_first_failing_column_range() {
    use lazymatrix::{BufferedMatrix, DenseBlock, MatrixErrorType, ReadBlock};
    use std::{ops::Range, sync::Mutex};

    struct Reader(Mutex<Vec<usize>>);
    impl MatrixShape for Reader {
        fn nrows(&self) -> usize {
            40_000
        }
        fn ncols(&self) -> usize {
            5
        }
    }
    impl MatrixErrorType for Reader {
        type Error = std::io::Error;
    }
    impl ReadBlock<f64> for Reader {
        fn read_block<'a>(
            &self,
            _: Range<usize>,
            cols: Range<usize>,
            _: &'a mut [f64],
        ) -> Result<DenseBlock<'a, f64>, Self::Error> {
            self.0.lock().unwrap().push(cols.start);
            Err(std::io::Error::other(cols.start.to_string()))
        }
    }

    let reader = Reader(Mutex::default());
    rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap()
        .install(|| {
            let mut buffer = [0.; 16];
            let matrix = BufferedMatrix::with_buffer(&reader, [16, 1], &mut buffer);
            let normalized = LazyMatrix::from_column_parts(&matrix, None, None);
            let design = FileColumns(&normalized, Some(|d, c, x, y| d.parallel_pairs(c, x, y)));
            let x = vec![1.; reader.nrows()];
            let error = design
                .paired_dots(
                    &design::ColumnCache::default(),
                    [(&x, 0.); 2],
                    [&mut vec![0.; 5], &mut vec![0.; 5]],
                )
                .unwrap_err();
            assert!(matches!(error, crate::FitError::Backend { source, .. } if source.to_string() == "0"));
        });
    let mut starts = reader.0.into_inner().unwrap();
    starts.sort_unstable();
    assert_eq!(starts, [0, 2, 4]);
}
