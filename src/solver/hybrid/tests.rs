use super::cluster::State;
use super::*;
use crate::PenalizedProblem;
use lazymatrix::LazyMatrix;

#[path = "../../../tests/common/matrix.rs"]
pub(super) mod matrix;
use matrix::Matrix;

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 2e-11 * (1.0 + expected.abs()),
        "{actual} != {expected}"
    );
}

#[test]
fn slope_gram_precomputation_has_no_default_feature_limit() {
    let solver = HybridCoordinateDescent::<()>::default();
    assert_eq!(solver.gram_limit::<Slope>(false), usize::MAX);
    assert_eq!(solver.gram_limit::<Slope>(true), usize::MAX);
    assert_eq!(solver.precompute_gram(false).gram_limit::<Slope>(true), 0);
}

#[cfg(feature = "ndarray_v0_17")]
mod gram_fits {
    use super::*;
    use ndarray::{Array1, Array2, ShapeBuilder};

    fn two_steps(curvature: f64) -> HybridCoordinateDescent<Array1<f64>> {
        HybridCoordinateDescent::new()
            .working_sets(false)
            .screening(false)
            .tolerance(1e-12)
            .max_iterations(2)
            .step_policy(HybridStep::Backtracking {
                initial_curvature: Some(curvature),
                max_backtracks: 50,
            })
    }

    #[test]
    fn clustered_gram_limits_apply_to_single_fits_and_paths() {
        for (p, on_path, override_gram, expected) in [
            (128, false, None, true),
            (129, false, None, false),
            (129, true, None, true),
            (256, true, None, true),
            (257, true, None, false),
            (257, false, Some(true), true),
            (128, true, Some(false), false),
        ] {
            let n = p + 1;
            let x = Array2::from_shape_fn(
                (n, p).f(),
                |(i, j)| {
                    if i == j { (n as f64).sqrt() } else { 0.0 }
                },
            );
            let y = vec![1.0; n];
            let datafit = Gaussian::new(&y).fit_intercept(false);
            let problem = Problem::new(&x, datafit).normalize(crate::Normalization::None);
            let mut design = NativeDesign::<_, Array1<f64>>::new(problem.prepare(false).unwrap());
            let mut work = Workspace::new(n, p);
            let penalty = ClusteredLasso::new(0.01, 0.01);
            let mut solver = two_steps(2.0);
            if let Some(enabled) = override_gram {
                solver = solver.precompute_gram(enabled);
            }
            let solution = iterate_observed(
                &mut design,
                datafit,
                PathPoint {
                    penalty: &penalty,
                    previous: None,
                    on_path,
                },
                &solver,
                1e-12,
                &mut work,
                &mut NoObserver,
            )
            .unwrap();
            assert_eq!(solution.coordinate_sweeps, 1);
            assert_eq!(work.gram_attempted, expected, "p={p}, on_path={on_path}");
            assert_eq!(work.gram.is_some(), expected, "p={p}, on_path={on_path}");
        }
    }

    #[test]
    fn gram_factor_rejects_cancellation_across_three_columns() {
        let z = [1.0, 1.0, -1.0, -1.0];
        let v = [1.0, -1.0, 1.0, -1.0];
        let y = [1.0, -1.0, -1.0, 1.0];
        let x = Array2::from_shape_fn((4, 3).f(), |(i, j)| match j {
            0 => z[i],
            1 => -z[i] - 1.01e-5 * v[i],
            _ => 1.01e-5 * v[i] + 6.7e-9 * y[i],
        });
        let problem = PenalizedProblem::new(
            &x,
            Gaussian::new(&y).fit_intercept(false),
            ClusteredLasso::new(0.0, 0.01),
        )
        .normalize(crate::Normalization::None);
        let fit = problem.fit_with(&two_steps(3.0)).unwrap();
        assert_eq!(fit.coordinate_sweeps(), 1);
        let prediction = fit.predict(&x).unwrap();
        let loss = prediction
            .iter()
            .zip(y)
            .map(|(eta, y)| (eta - y).powi(2))
            .sum::<f64>()
            / 8.0;
        assert!(loss < 1e-12, "original Gaussian loss {loss}");
        assert!(fit.objective() < 1e-12);
    }

    #[test]
    fn gram_setup_waits_until_after_a_pg_only_fit() {
        let x = Array2::ones((4, 1));
        let datafit = Gaussian::new(&[1.3; 4]).fit_intercept(false);
        let problem = Problem::new(&x, datafit).normalize(crate::Normalization::None);
        let mut design = NativeDesign::<_, Array1<f64>>::new(problem.prepare(false).unwrap());
        let mut work = Workspace::new(4, 1);
        let penalty = ClusteredLasso::new(0.1, 0.0);
        let solution = iterate_observed(
            &mut design,
            datafit,
            PathPoint::single(&penalty),
            &two_steps(1.0).check_every(1),
            1e-12,
            &mut work,
            &mut NoObserver,
        )
        .unwrap();
        assert_eq!(solution.proximal.termination, Termination::Converged);
        assert_eq!(solution.proximal.iterations, 1);
        assert!(!work.gram_attempted);
    }

    #[test]
    fn restricted_gram_handles_a_rank_deficient_full_design() {
        let n = 64;
        let x = Array2::from_shape_fn((n, 4).f(), |(i, j)| {
            let first = if i & 1 == 0 { 1.0 } else { -1.0 };
            let second = if i & 2 == 0 { 1.0 } else { -1.0 };
            let unused = if i & 4 == 0 { 1.0 } else { -1.0 };
            match j {
                0 => first,
                1 => first + second * 0.25,
                _ => unused,
            }
        });
        let y: Vec<_> = (0..n).map(|i| 1.3 * x[(i, 0)] - 0.6 * x[(i, 1)]).collect();
        let datafit = Gaussian::new(&y);
        let problem = Problem::new(&x, datafit).normalize(crate::Normalization::None);
        let prepared = problem.prepare(true).unwrap();
        assert!(CompactGaussian::new(&prepared.matrix, None, true, None).is_none());
        let mut design = NativeDesign::<_, Array1<f64>>::new_screenable(prepared);
        let mut work = Workspace::new(n, x.ncols());
        let penalty = ClusteredLasso::new(0.01, 0.002);
        let solver = HybridCoordinateDescent::new()
            .precompute_gram(true)
            .working_set_policy(WorkingSetPolicy::Adaptive {
                initial_size: 2,
                prune: false,
            })
            .terminate_on(StoppingCriterion::duality_gap(1e-8));
        let solution = iterate_observed(
            &mut design,
            datafit,
            PathPoint::single(&penalty),
            &solver,
            1e-8,
            &mut work,
            &mut NoObserver,
        )
        .unwrap();
        assert_eq!(solution.proximal.termination, Termination::Converged);
        assert!(solution.coordinate_sweeps > 0);
        assert_eq!(work.gram.as_ref().map(CompactGaussian::nrows), Some(3));
        let cold = crate::PenalizedProblem::new(&x, datafit, penalty)
            .normalize(crate::Normalization::None)
            .fit_with(&solver.precompute_gram(false))
            .unwrap();
        close(solution.proximal.objective, cold.objective());
    }

    #[test]
    fn cached_gram_reanchors_after_a_large_pg_step() {
        let x = Array2::ones((4, 1));
        let datafit = Gaussian::new(&[1.3; 4]).fit_intercept(false);
        let problem = Problem::new(&x, datafit).normalize(crate::Normalization::None);
        let mut design = NativeDesign::<_, Array1<f64>>::new(problem.prepare(false).unwrap());
        let mut work = Workspace::new(4, 1);
        let penalty = ClusteredLasso::new(0.1, 0.0);
        let fit = |design: &mut _, work: &mut _, curvature| {
            iterate_observed(
                design,
                datafit,
                PathPoint::single(&penalty),
                &two_steps(curvature),
                1e-12,
                work,
                &mut NoObserver,
            )
            .unwrap()
        };
        fit(&mut design, &mut work, 2.0);
        assert!(work.gram.is_some());

        work.coefficients[0] = 1e16;
        let solution = fit(&mut design, &mut work, 1.0);
        assert_eq!(solution.proximal.termination, Termination::Converged);
        close(solution.proximal.coefficients[0], 1.2);
        assert!(work.gram.is_some());
    }

    #[test]
    fn compact_sweep_retries_on_original_rows_after_overflow() {
        // Orthogonal columns concentrate their mass in the compact rows. The
        // large block's scalar product overflows there, after an earlier move.
        let x = Array2::from_shape_fn((8, 4).f(), |(i, j)| {
            let sign = if (i & j).count_ones() % 2 == 0 {
                1.0
            } else {
                -1.0
            };
            sign * if j == 0 { 1e150 } else { 1e149 }
        });
        let y: [f64; 8] = std::array::from_fn(|i| {
            (8e7 + 1.0) * x[(i, 0)] + (1..4).map(|j| x[(i, j)]).sum::<f64>()
        });
        let datafit = Gaussian::new(&y).fit_intercept(false);
        let problem = Problem::new(&x, datafit).normalize(crate::Normalization::None);
        let mut design = NativeDesign::<_, Array1<f64>>::new(problem.prepare(false).unwrap());
        assert!(CompactGaussian::new(design.matrix(), None, false, None).is_some());
        let penalty = ClusteredLasso::new(0.0, 0.0);
        let mut fit = |gram| {
            let mut work = Workspace::new(8, 4);
            work.coefficients[0] = 8e7;
            let solution = iterate_observed(
                &mut design,
                datafit,
                PathPoint::single(&penalty),
                &two_steps(2e300).precompute_gram(gram),
                1e-12,
                &mut work,
                &mut NoObserver,
            )
            .unwrap();
            assert_eq!(solution.coordinate_sweeps, 1);
            assert_eq!(work.gram_attempted, gram);
            assert!(work.gram.is_none());
            solution.proximal.coefficients
        };
        assert_eq!(fit(true), fit(false));
    }
}

#[test]
fn gaussian_path_reuses_the_full_gradient_at_the_next_penalty() {
    let x = Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 1.0]]);
    let problem = PenalizedProblem::new(
        &x,
        Gaussian::new(&[2.0, 0.25]).fit_intercept(false),
        ClusteredLasso::new(2.0, 0.1),
    )
    .normalize(crate::Normalization::None);
    // Isolate primal products by using mapping stopping without screening.
    let solver = HybridCoordinateDescent::<Vec<f64>>::new()
        .screening(false)
        .step_policy(HybridStep::FixedBound)
        .max_iterations(1);
    let path = problem
        .fit_path_with(
            &solver,
            vec![
                ClusteredLasso::new(2.0, 0.1),
                ClusteredLasso::new(0.25, 0.1),
            ],
        )
        .unwrap();
    assert_eq!(path.fits()[0].iterations(), 0);
    close(path.fits()[1].coefficients()[0], 0.65);
    assert_eq!(path.fits()[1].coefficients()[1], 0.0);
    assert_eq!(x.transposes.get(), 2);
}

fn residual(x: &[Vec<f64>], y: &[f64], beta: &[f64]) -> Vec<f64> {
    x.iter()
        .zip(y)
        .map(|(row, &y)| y - row.iter().zip(beta).map(|(x, b)| x * b).sum::<f64>())
        .collect()
}

fn objective(x: &[Vec<f64>], y: &[f64], beta: &[f64], l1: f64, fusion: f64) -> f64 {
    residual(x, y, beta)
        .iter()
        .map(|r| r * r / (2.0 * y.len() as f64))
        .sum::<f64>()
        + l1 * beta.iter().map(|b| b.abs()).sum::<f64>()
        + fusion
            * (0..beta.len())
                .flat_map(|i| (i + 1..beta.len()).map(move |j| (beta[i] - beta[j]).abs()))
                .sum::<f64>()
}

fn assert_state(state: &State, x: &[Vec<f64>], y: &[f64], beta: &[f64]) {
    for (j, &label) in state.labels.iter().enumerate() {
        assert_eq!(state.blocks[label].value, beta[j]);
        assert!(state.blocks[label].members.contains(&j));
    }
    assert!(
        state
            .blocks
            .windows(2)
            .all(|blocks| blocks[0].value < blocks[1].value)
    );
    let expected_residual = residual(x, y, beta);
    for (actual, &expected) in state.residual.iter().zip(&expected_residual) {
        close(actual, expected);
    }
    let mut fit = vec![0.0; x.len()];
    let mut buffer = Vec::new();
    for block in &state.blocks {
        assert!(block.members.windows(2).all(|pair| pair[0] < pair[1]));
        let column: Vec<_> = x
            .iter()
            .map(|row| block.members.iter().map(|&j| row[j]).sum::<f64>())
            .collect();
        let aggregate = block.column(&mut buffer, x.len());
        for ((actual, &expected), predicted) in aggregate.iter().zip(&column).zip(&mut fit) {
            close(*actual, expected);
            *predicted += actual * block.value;
        }
        close(
            block.curvature,
            column.iter().map(|a| a * a / x.len() as f64).sum(),
        );
    }
    for ((&fitted, r), &y) in fit.iter().zip(state.residual.iter()).zip(y) {
        close(y - fitted, r);
    }
}

// Enumerate knots and affine intervals directly instead of following the
// production kernel's cumulative-threshold scan.
pub(super) fn independent_scalar(q: f64, b: f64, current: f64, knots: &[(f64, f64)]) -> f64 {
    let mut levels: Vec<_> = knots.iter().map(|&(t, _)| t).collect();
    levels.sort_by(f64::total_cmp);
    levels.dedup();
    let mut candidates = levels.clone();
    if q == 0.0 {
        candidates.push(current);
    }
    if q > 0.0 {
        for i in 0..=levels.len() {
            let left = if i == 0 {
                f64::NEG_INFINITY
            } else {
                levels[i - 1]
            };
            let right = levels.as_slice().get(i).copied().unwrap_or(f64::INFINITY);
            let slope: f64 = knots
                .iter()
                .map(|&(t, w)| if t <= left { w } else { -w })
                .sum();
            candidates.push(((b - slope) / q).clamp(left, right));
        }
    }
    let value = |z: f64| {
        0.5 * q * z * z - b * z + knots.iter().map(|&(t, w)| w * (z - t).abs()).sum::<f64>()
    };
    candidates
        .into_iter()
        .min_by(|&a, &z| {
            value(a)
                .total_cmp(&value(z))
                .then((a - current).abs().total_cmp(&(z - current).abs()))
        })
        .unwrap()
}

#[test]
fn scalar_kinks_crossings_and_median_intervals() {
    let cases = [
        (
            1.0,
            -8.0,
            0.0,
            vec![(-1.5, 0.25), (0.0, 0.5), (0.75, 0.5), (2.0, 0.75)],
        ),
        (
            1.0,
            8.0,
            0.0,
            vec![(-1.5, 0.25), (0.0, 0.5), (0.75, 0.5), (2.0, 0.75)],
        ),
        (1.0, 0.0, 2.0, vec![(0.0, 0.2), (0.0, 0.3)]),
        (0.0, 0.0, 0.5, vec![(-1.0, 0.1), (1.0, 0.1)]),
        (0.0, 0.0, 4.0, vec![(-1.0, 0.1), (1.0, 0.1)]),
        (0.0, 0.0, -4.0, vec![(-1.0, 0.1), (1.0, 0.1)]),
        (0.0, 0.0, 4.0, vec![(0.0, 0.3)]),
        (0.0, 0.0, 4.0, vec![]),
        (1e-12, 1e-12, 0.0, vec![]),
    ];
    for (q, b, current, mut knots) in cases {
        let expected = independent_scalar(q, b, current, &knots);
        let actual = cluster::scalar_minimum(q, b, current, &mut knots, 0).unwrap();
        close(actual, expected);
    }
    assert!(cluster::scalar_minimum(0.0, 1.0, 0.0, &mut vec![], 0).is_err());
    // Compensation preserves the whole median interval despite unequal summands.
    close(
        cluster::scalar_minimum(
            0.0,
            0.0,
            0.5,
            &mut vec![(0.0, 0.1), (0.0, 0.2), (1.0, 0.3)],
            0,
        )
        .unwrap(),
        0.5,
    );
}

#[test]
fn canonical_signed_membership_and_canceling_aggregates() {
    let rows = vec![
        vec![1.0, -1.0, 2.0, -2.0, 3.0, 4.0],
        vec![2.0, -2.0, 1.0, -1.0, 1.0, 2.0],
    ];
    let x = Matrix::from_rows(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>());
    let matrix = LazyMatrix::from_column_parts(&x, None, None);
    let beta = [
        0.0,
        -0.0,
        -1.0,
        -1.0,
        1.0,
        f64::from_bits(1.0_f64.to_bits() + 1),
    ];
    let y = [1.0, -1.0];
    let r = residual(&rows, &y, &beta);
    let mut state = State::new(2, 6);
    state.rebuild(&matrix, &beta, &r, 0).unwrap();
    assert_eq!(state.blocks.len(), 4);
    assert_eq!(state.blocks[0].curvature, 0.0);
    assert_eq!(state.blocks[1].curvature, 0.0);
    assert_state(&state, &rows, &y, &beta);
    state
        .sweep::<std::convert::Infallible>(
            &mut beta.clone(),
            &mut 0.0,
            false,
            &ClusteredLasso::new(0.1, 0.2),
            1,
        )
        .unwrap();
}

#[test]
fn sweeps_match_rebuilding_each_scalar_restriction() {
    for seed in 0..12 {
        let rows: Vec<Vec<f64>> = (0..6)
            .map(|i| {
                (0..7)
                    .map(|j| ((i * 13 + j * 7 + seed * 11) % 31) as f64 / 7.0 - 2.0)
                    .collect()
            })
            .collect();
        let y: Vec<_> = (0..6)
            .map(|i| ((i * 7 + seed * 3) % 13) as f64 - 6.0)
            .collect();
        let x = Matrix::from_rows(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>());
        let matrix = LazyMatrix::from_column_parts(&x, None, None);
        for (l1, fusion) in [(0.1, 0.05), (0.0, 0.05), (0.1, 0.0), (0.0, 0.0)] {
            let mut beta = vec![1.0, 1.0, 0.0, 0.0, -2.0, -2.0, 3.0];
            let mut state = State::new(6, 7);
            state
                .rebuild(&matrix, &beta, &residual(&rows, &y, &beta), 0)
                .unwrap();
            for sweep in 1..=5 {
                let mut reference = beta.clone();
                let representatives: Vec<_> = state.blocks.iter().map(|b| b.members[0]).collect();
                let mut visited = [false; 7];
                for representative in representatives {
                    if visited[representative] {
                        continue;
                    }
                    let current = reference[representative];
                    let members: Vec<_> = (0..7).filter(|&j| reference[j] == current).collect();
                    let column: Vec<_> = rows
                        .iter()
                        .map(|row| members.iter().map(|&j| row[j]).sum::<f64>())
                        .collect();
                    let r = residual(&rows, &y, &reference);
                    let q = column.iter().map(|a| a * a / 6.0).sum();
                    let b = column
                        .iter()
                        .zip(&r)
                        .map(|(&a, &r)| a * (r + a * current) / 6.0)
                        .sum();
                    let mut knots = vec![(0.0, l1 * members.len() as f64)];
                    knots.extend(
                        (0..7)
                            .filter(|j| !members.contains(j))
                            .map(|j| (reference[j], fusion * members.len() as f64)),
                    );
                    let z = independent_scalar(q, b, current, &knots);
                    for &j in &members {
                        reference[j] = z;
                    }
                    for j in 0..7 {
                        visited[j] |= reference[j] == z;
                    }
                }
                let before = objective(&rows, &y, &beta, l1, fusion);
                state
                    .sweep::<std::convert::Infallible>(
                        &mut beta,
                        &mut 0.0,
                        false,
                        &ClusteredLasso::new(l1, fusion),
                        sweep,
                    )
                    .unwrap();
                for (&actual, &expected) in beta.iter().zip(&reference) {
                    close(actual, expected);
                }
                assert!(objective(&rows, &y, &beta, l1, fusion) <= before + 1e-11);
                assert_state(&state, &rows, &y, &beta);
            }
        }
    }
}

#[test]
fn pg_splits_nonzero_blocks_and_stages_cache_rebuilds() {
    let x = Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 2.0]]);
    let problem = PenalizedProblem::new(
        &x,
        Gaussian::new(&[-2.0, 4.0]).fit_intercept(false),
        ClusteredLasso::new(0.05, 0.1),
    )
    .normalize(crate::Normalization::None);
    let mut design = NativeDesign::<_, Vec<f64>>::new(problem.prepare(false).unwrap());
    let mut work = Workspace::new(2, 2);
    work.coefficients.fill(1.0);
    let options = HybridCoordinateDescent::<Vec<f64>>::new()
        .max_iterations(1)
        .check_every(1)
        .step_policy(HybridStep::FixedBound);
    let solution = iterate(
        &mut design,
        *problem.datafit(),
        problem.penalty(),
        &options,
        1e-12,
        &mut work,
    )
    .unwrap();
    assert_ne!(solution.labels[0], solution.labels[1]);
    assert_eq!(solution.pg_steps, 1);
    assert_eq!(solution.coordinate_sweeps, 0);
    let saved = work.state.labels.clone();
    work.candidate.fill(f64::MAX);
    // A failed staged rebuild must leave the committed state untouched.
    let bad = Matrix::from_rows(&[&[f64::MAX, f64::MAX], &[f64::MAX, f64::MAX]]);
    assert!(
        work.pending
            .rebuild(
                &LazyMatrix::from_column_parts(&bad, None, None),
                &work.candidate,
                &[0.0, 0.0],
                1
            )
            .is_err()
    );
    assert_eq!(work.state.labels, saved);
    let _ = Matrix::empty(1, 0);
}

#[test]
fn unchanged_cluster_sweeps_wait_for_the_scheduled_pg_split() {
    let x = Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 1.0]]);
    let problem = PenalizedProblem::new(
        &x,
        Gaussian::new(&[-2.0, 2.0]).fit_intercept(false),
        ClusteredLasso::new(0.05, 0.1),
    )
    .normalize(crate::Normalization::None);
    let mut before = None;
    for budget in [6, 7] {
        let mut design = NativeDesign::<_, Vec<f64>>::new(problem.prepare(false).unwrap());
        let mut work = Workspace::new(2, 2);
        work.coefficients.copy_from_slice(&[2.0 / 3.0, -2.0 / 3.0]);
        let options = HybridCoordinateDescent::<Vec<f64>>::new()
            .max_iterations(budget)
            .check_every(1)
            .tolerance(1e-14)
            .step_policy(HybridStep::Backtracking {
                initial_curvature: Some(2.0),
                max_backtracks: 100,
            });
        let solution = iterate(
            &mut design,
            *problem.datafit(),
            problem.penalty(),
            &options,
            1e-14,
            &mut work,
        )
        .unwrap();
        assert_eq!(solution.coordinate_sweeps, 5);
        assert_eq!(solution.pg_steps, if budget == 6 { 1 } else { 2 });
        if budget == 6 {
            assert_eq!(solution.labels[0], solution.labels[1]);
            assert_eq!(solution.proximal.termination, Termination::IterationLimit);
            before = Some(solution.proximal.coefficients);
        } else {
            assert_ne!(solution.labels[0], solution.labels[1]);
            assert_ne!(Some(solution.proximal.coefficients), before);
        }
    }
}

#[test]
fn a_moving_zero_block_merges_and_recomputes_curvature_cross_terms() {
    let x = Matrix::from_rows(&[&[1.0, 2.0]]);
    let matrix = LazyMatrix::from_column_parts(&x, None, None);
    let mut beta = [0.0, 1.0];
    let mut state = State::new(1, 2);
    state.rebuild(&matrix, &beta, &[1.0], 0).unwrap();
    assert_eq!(state.blocks.iter().map(|b| b.curvature).sum::<f64>(), 5.0);
    state
        .sweep::<std::convert::Infallible>(
            &mut beta,
            &mut 0.0,
            false,
            &ClusteredLasso::new(0.0, 10.0),
            1,
        )
        .unwrap();
    assert_eq!(beta, [1.0, 1.0]);
    assert_eq!(state.blocks.len(), 1);
    assert_eq!(state.blocks[0].column(&mut Vec::new(), 1), [3.0]);
    assert_eq!(state.blocks[0].curvature, 9.0);
    assert_state(&state, &[vec![1.0, 2.0]], &[3.0], &beta);
}

#[test]
fn rebuilds_reuse_columns_and_invalidate_membership_even_at_equal_cluster_counts() {
    let x = Matrix::from_rows(&[&[1.0, 2.0, 3.0], &[2.0, -1.0, 4.0]]);
    let matrix = LazyMatrix::from_column_parts(&x, None, None);
    let mut state = State::new(2, 3);
    state
        .rebuild(&matrix, &[1.0, 1.0, 2.0], &[0.0; 2], 0)
        .unwrap();
    let mut addresses: Vec<_> = state
        .blocks
        .iter()
        .map(|b| b.column(&mut Vec::new(), 2).as_ptr())
        .collect();
    addresses.sort();
    let fixed = (state.residual.base().as_ptr(), state.labels.as_ptr());
    state
        .rebuild(&matrix, &[1.0, 2.0, 2.0], &[1.0; 2], 1)
        .unwrap();
    assert_eq!(state.blocks.len(), 2);
    assert_eq!(state.blocks[0].members, [0]);
    assert_eq!(state.blocks[1].members, [1, 2]);
    assert_eq!(state.blocks[0].column(&mut Vec::new(), 2), [1.0, 2.0]);
    assert_eq!(state.blocks[1].column(&mut Vec::new(), 2), [5.0, 3.0]);
    let mut rebuilt: Vec<_> = state
        .blocks
        .iter()
        .map(|b| b.column(&mut Vec::new(), 2).as_ptr())
        .collect();
    rebuilt.sort();
    assert_eq!(addresses, rebuilt);
    assert_eq!(
        fixed,
        (state.residual.base().as_ptr(), state.labels.as_ptr())
    );
    assert_eq!(state.residual.iter().collect::<Vec<_>>(), [1.0; 2]);
}

#[test]
fn sparse_rebuilds_bound_aggregate_capacity_and_refresh_residuals() {
    let (n, p) = (512, 16);
    let rows: Vec<_> = (0..n)
        .map(|i| {
            (0..p)
                .map(|j| match i {
                    0 => 2.0,
                    i if i == 2 * j + 1 => -0.75,
                    _ => 0.0,
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let x = Matrix::from_rows(&rows.iter().map(Vec::as_slice).collect::<Vec<_>>());
    let centers: Vec<_> = (0..p).map(|j| (j + 1) as f64 / 256.0).collect();
    let scales: Vec<_> = (0..p).map(|j| 1.0 + j as f64 / 16.0).collect();
    let normalized: Vec<_> = rows
        .iter()
        .map(|row| (0..p).map(|j| (row[j] - centers[j]) / scales[j]).collect())
        .collect();
    let matrix = LazyMatrix::from_column_parts(&x, Some(centers), Some(scales));
    let y: Vec<_> = (0..n).map(|i| (i % 7) as f64 - 2.0).collect();
    let mut state = State::new(n, p);
    for (iteration, groups) in [p, 1, 4, p].into_iter().enumerate() {
        let mut beta: Vec<_> = (0..p).map(|j| (j % groups) as f64 / 4.0).collect();
        let fresh = residual(&normalized, &y, &beta);
        state.residual.reset(&vec![1e6; n]);
        state.rebuild(&matrix, &beta, &fresh, iteration).unwrap();
        // Each stored entry contributes to a single aggregate in this state.
        // Capacity may exceed the active support during buffer reuse.
        assert!(state.aggregate_capacity_bytes() <= 2 * 2 * p * size_of::<(usize, f64)>());
        assert_state(&state, &normalized, &y, &beta);
        state
            .sweep::<std::convert::Infallible>(
                &mut beta,
                &mut 0.0,
                false,
                &ClusteredLasso::new(0.0, 0.0001),
                iteration,
            )
            .unwrap();
        assert_state(&state, &normalized, &y, &beta);
        assert!(state.aggregate_capacity_bytes() <= 2 * 2 * p * size_of::<(usize, f64)>());
    }
}

#[test]
fn failed_products_preserve_backend_errors_and_discard_partial_outputs() {
    struct Broken {
        transpose: bool,
    }
    impl ProximalDesign for Broken {
        type Error = std::io::Error;
        fn nrows(&self) -> usize {
            1
        }
        fn ncols(&self) -> usize {
            1
        }
        fn forward(&mut self, _: &[f64], output: &mut [f64]) -> Result<(), FitError<Self::Error>> {
            if self.transpose {
                output[0] = 0.0;
                return Ok(());
            }
            output[0] = f64::NAN;
            Err(FitError::Backend {
                operation: "injected hybrid forward",
                source: std::io::Error::other("partial forward"),
            })
        }
        fn transpose(
            &mut self,
            _: &[f64],
            output: &mut [f64],
        ) -> Result<(), FitError<Self::Error>> {
            output[0] = f64::NAN;
            Err(FitError::Backend {
                operation: "injected hybrid transpose",
                source: std::io::Error::other("partial transpose"),
            })
        }
        fn into_preprocessing(self: Box<Self>) -> crate::Preprocessing {
            unreachable!()
        }
    }
    for transpose in [false, true] {
        let error = Workspace::<ClusteredLasso>::new(1, 1)
            .prepare(&mut Broken { transpose }, Gaussian::new(&[1.0]), 0)
            .unwrap_err();
        let FitError::Backend { operation, source } = error else {
            panic!("partial output must not replace the backend error")
        };
        assert_eq!(
            operation,
            if transpose {
                "injected hybrid transpose"
            } else {
                "injected hybrid forward"
            }
        );
        assert_eq!(
            source.to_string(),
            if transpose {
                "partial transpose"
            } else {
                "partial forward"
            }
        );
    }
}
