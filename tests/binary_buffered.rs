//! Binary designs use the buffered solver without any Zarr dependency.
#![cfg(feature = "experimental-block-reader")]

use std::{io::Write, path::Path};

use shrinkage::experimental::fit_buffered;
use shrinkage::lazymatrix::{BinaryLayout, BinaryMatrix, ByteOrder, ReadBlock};
use shrinkage::{
    FitError, Gaussian, Normalization, PenalizedProblem, ProximalGradient, Ridge, Termination,
};

#[test]
fn binary_fits_match_dense_with_fitted_and_supplied_normalization() {
    let x = faer::Mat::from_fn(11, 3, |i, j| ((i + 1) * (j + 3) % 13) as f64);
    for layout in [BinaryLayout::RowMajor, BinaryLayout::ColumnMajor] {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        for k in 0..33 {
            let (i, j) = match layout {
                BinaryLayout::RowMajor => (k / 3, k % 3),
                BinaryLayout::ColumnMajor => (k % 11, k / 11),
            };
            file.write_all(&x[(i, j)].to_le_bytes()).unwrap();
        }
        let reader = BinaryMatrix::<f64>::open(file.path(), [11, 3], layout).unwrap();
        check_binary_fit(&reader, &x);
    }
}

#[test]
fn r_and_numpy_backing_files_match_dense_values_and_fits() {
    use BinaryLayout::{ColumnMajor, RowMajor};
    use ByteOrder::{BigEndian, LittleEndian};

    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/buffered");
    let x = faer::Mat::from_fn(11, 3, |i, j| ((i + 1) * (j + 3) % 13) as f64);
    // Offsets are verified by the fixture generators, not inferred from the
    // extension. In particular, 128 is specific to these two NumPy headers.
    for (name, layout, order, offset) in [
        ("bigmemory.bin", ColumnMajor, LittleEndian, 0),
        ("bigstatsr.bk", ColumnMajor, LittleEndian, 0),
        ("memmap-C.bin", RowMajor, LittleEndian, 16),
        ("memmap-F.bin", ColumnMajor, BigEndian, 16),
        ("array-C.npy", RowMajor, LittleEndian, 128),
        ("array-F.npy", ColumnMajor, BigEndian, 128),
    ] {
        let reader =
            BinaryMatrix::<f64>::open_with_options(dir.join(name), [11, 3], layout, order, offset)
                .unwrap();
        let mut buffer = [0.; 8];
        for i in (0..11).step_by(4) {
            for j in (0..3).step_by(2) {
                let rows = i..(i + 4).min(11);
                let cols = j..(j + 2).min(3);
                let block = reader
                    .read_block(rows.clone(), cols.clone(), &mut buffer)
                    .unwrap();
                assert_eq!(block.layout(), layout, "{name}");
                for r in rows {
                    for c in cols.clone() {
                        assert_eq!(
                            block.get(r - i, c - j).to_bits(),
                            x[(r, c)].to_bits(),
                            "{name} at ({r}, {c})"
                        );
                    }
                }
            }
        }
        check_binary_fit(&reader, &x);
    }
}

fn check_binary_fit(reader: &BinaryMatrix<f64>, x: &faer::Mat<f64>) {
    let y: Vec<_> = (0..11).map(|i| 2. + x[(i, 0)] - 0.3 * x[(i, 2)]).collect();
    let options = ProximalGradient::new().tolerance(1e-8);
    let mut buffer = [f64::NAN; 9];
    for supplied in [false, true] {
        let mut dense = PenalizedProblem::new(x, Gaussian::new(&y), Ridge::new(0.1))
            .normalize(Normalization::Standardize);
        let mut binary = PenalizedProblem::new(reader, Gaussian::new(&y), Ridge::new(0.1))
            .normalize(Normalization::Standardize);
        if supplied {
            dense = dense.with_centers(vec![5.; 3]).with_scales(vec![4.; 3]);
            binary = binary.with_centers(vec![5.; 3]).with_scales(vec![4.; 3]);
        }
        let expected = dense.fit_with(&options).unwrap();
        let fit = fit_buffered(&binary, &options, [4, 2], &mut buffer).unwrap();
        assert!(buffer[8].is_nan());
        assert_eq!(fit.termination(), Termination::Converged);
        assert_eq!(fit.termination(), expected.termination());
        assert!((fit.objective() - expected.objective()).abs() < 1e-10);
        assert!((fit.intercept() - expected.intercept()).abs() < 1e-7);
        for (a, b) in fit.coefficients().iter().zip(expected.coefficients()) {
            assert!((a - b).abs() < 1e-7);
        }
        for (a, b) in fit
            .predict(x)
            .unwrap()
            .iter()
            .zip(expected.predict(x).unwrap())
        {
            assert!((a - b).abs() < 1e-7);
        }
    }
}

#[test]
fn truncated_binary_reports_the_failed_operation() {
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(64).unwrap();
    let reader = BinaryMatrix::<f64>::open(file.path(), [4, 2], BinaryLayout::ColumnMajor).unwrap();
    file.as_file().set_len(63).unwrap();
    let problem = PenalizedProblem::new(&reader, Gaussian::new(&[1.; 4]), Ridge::new(0.1));
    let err = fit_buffered(&problem, &ProximalGradient::new(), [2, 2], &mut [0.; 4]).unwrap_err();
    let FitError::Backend { operation, source } = err else {
        panic!("expected a backend error, got {err:?}");
    };
    assert_eq!(operation, "validating buffered matrix entries");
    assert_eq!(source.kind(), std::io::ErrorKind::UnexpectedEof);
}

#[test]
fn validation_reports_logical_coordinates_in_a_clipped_column_block() {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    for j in 0..4 {
        for i in 0..7 {
            let v = if (i, j) == (5, 2) { f64::NAN } else { 1. };
            file.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    let reader = BinaryMatrix::<f64>::open(file.path(), [7, 4], BinaryLayout::ColumnMajor).unwrap();
    let problem = PenalizedProblem::new(&reader, Gaussian::new(&[1.; 7]), Ridge::new(0.1));
    let err = fit_buffered(&problem, &ProximalGradient::new(), [4, 2], &mut [0.; 8]).unwrap_err();
    assert!(
        matches!(err, FitError::InvalidInput { message } if message.contains("row 5, column 2"))
    );
}

#[test]
fn packed_scans_use_whole_rows_or_columns_within_budget() {
    use shrinkage::experimental::buffered_block_shape;
    use shrinkage::lazymatrix::BufferedMatrix;
    use std::ops::ControlFlow;
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(11 * 7 * 8).unwrap();
    for (layout, budget, expected, reads) in [
        (BinaryLayout::RowMajor, 23, [3, 7], 4),
        (BinaryLayout::ColumnMajor, 23, [11, 2], 4),
        (BinaryLayout::RowMajor, 5, [1, 5], 22),
        (BinaryLayout::ColumnMajor, 5, [5, 1], 21),
    ] {
        let reader = BinaryMatrix::<f64>::open(file.path(), [11, 7], layout).unwrap();
        let shape = buffered_block_shape(&reader, budget);
        assert_eq!(shape, expected);
        let mut count = 0;
        let mut cells = 0;
        let _ = BufferedMatrix::new(reader, shape)
            .scan(|_, _, block| {
                count += 1;
                cells += block.values().len();
                ControlFlow::<()>::Continue(())
            })
            .unwrap();
        assert_eq!((count, cells), (reads, 77));
    }
}

#[test]
fn streamed_folds_match_dense_paths_across_block_boundaries() {
    use shrinkage::experimental::{BufferedPath, cross_validate_buffered};
    use shrinkage::{CrossValidation, FoldAssignments, L1, PathOptions};
    let x = faer::Mat::from_fn(11, 3, |i, j| ((i + 1) * (j + 3) % 13) as f64);
    let y: Vec<_> = (0..11).map(|i| x[(i, 0)] - x[(i, 1)] + i as f64).collect();
    let cv = CrossValidation::new(FoldAssignments::new((0..11).map(|i| i % 3).collect()).unwrap());
    let solver = ProximalGradient::new();
    let options = PathOptions::new().nlambda(5).lambda_min_ratio(0.1);
    let template = L1::new(1.);
    let dense = PenalizedProblem::new(&x, Gaussian::new(&y), template)
        .cross_validate_regularization_path_with(&solver, &options, &cv)
        .unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/buffered");
    for (name, layout) in [
        ("array-C.npy", BinaryLayout::RowMajor),
        ("array-F.npy", BinaryLayout::ColumnMajor),
    ] {
        let reader = BinaryMatrix::<f64>::open_with_options(
            dir.join(name),
            [11, 3],
            layout,
            if layout == BinaryLayout::RowMajor {
                ByteOrder::LittleEndian
            } else {
                ByteOrder::BigEndian
            },
            128,
        )
        .unwrap();
        let problem = PenalizedProblem::new(&reader, Gaussian::new(&y), template);
        for block in [[1, 1], [4, 2], [11, 3]] {
            let mut buffer = vec![99.; block[0] * block[1] + 1];
            let streamed = cross_validate_buffered(
                &problem,
                &solver,
                BufferedPath::Automatic(options),
                &cv,
                block,
                &mut buffer,
            )
            .unwrap();
            assert_eq!(buffer.last(), Some(&99.));
            assert_eq!(streamed.relative_strengths(), dense.relative_strengths());
            assert_eq!(streamed.selected_index(), dense.selected_index());
            for (a, b) in streamed.folds().iter().zip(dense.folds()) {
                assert_eq!(a.validation_rows(), b.validation_rows());
                for (u, v) in a.scores().iter().zip(b.scores()) {
                    assert!((u - v).abs() < 1e-6);
                }
                for (u, v) in a
                    .path()
                    .lambdas()
                    .unwrap()
                    .iter()
                    .zip(b.path().lambdas().unwrap())
                {
                    assert!((u - v).abs() < 1e-10);
                }
            }
        }
        let supplied = problem.with_centers(vec![0.; 3]);
        let err = cross_validate_buffered(
            &supplied,
            &solver,
            BufferedPath::Automatic(options),
            &cv,
            [1, 1],
            &mut [0.],
        )
        .unwrap_err();
        assert!(err.to_string().contains("supplied centers"));
    }
}

#[test]
fn streamed_fold_read_failure_retains_context_and_allows_retry() {
    use shrinkage::experimental::{BufferedPath, cross_validate_buffered};
    use shrinkage::lazymatrix::{DenseBlock, MatrixErrorType, MatrixShape};
    use shrinkage::{CrossValidation, CrossValidationError, FoldAssignments};
    use std::{cell::Cell, io, ops::Range};

    struct FailOnce(Cell<usize>);
    impl MatrixShape for FailOnce {
        fn nrows(&self) -> usize {
            8
        }
        fn ncols(&self) -> usize {
            1
        }
    }
    impl MatrixErrorType for FailOnce {
        type Error = io::Error;
    }
    impl ReadBlock<f64> for FailOnce {
        fn read_block<'a>(
            &self,
            rows: Range<usize>,
            cols: Range<usize>,
            buf: &'a mut [f64],
        ) -> io::Result<DenseBlock<'a, f64>> {
            assert_eq!(cols, 0..1);
            assert!(rows.len() <= 4);
            self.0.set(self.0.get() + 1);
            // Two validation blocks succeed before the first training read.
            if self.0.get() == 3 {
                return Err(io::Error::other("training read failed"));
            }
            for (dst, i) in buf.iter_mut().zip(rows.clone()) {
                *dst = i as f64;
            }
            Ok(DenseBlock::new(&buf[..rows.len()], rows.len(), 1))
        }
    }
    let source = FailOnce(Cell::new(0));
    let y = [1., 2., 3., 4., 5., 6., 7., 8.];
    let problem = PenalizedProblem::new(&source, Gaussian::new(&y), Ridge::new(0.1));
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 1, 0, 1, 0, 1, 0, 1]).unwrap());
    let mut buffer = [0.; 4];
    let mut run = || {
        cross_validate_buffered(
            &problem,
            &ProximalGradient::new(),
            BufferedPath::Explicit(vec![Ridge::new(0.1)]),
            &cv,
            [4, 1],
            &mut buffer,
        )
    };
    assert!(matches!(
        run(),
        Err(CrossValidationError::Fold {
            fold: 0,
            source: FitError::Backend { .. }
        })
    ));
    assert_eq!(run().unwrap().folds().len(), 2);
}

#[test]
fn buffered_lasso_matches_dense_fold_paths_and_supplied_normalization() {
    use shrinkage::experimental::{
        BufferedPath, cross_validate_buffered_lasso, fit_buffered_lasso_path,
    };
    use shrinkage::{CoordinateDescent, CrossValidation, FoldAssignments, L1, PathOptions};
    let x = faer::Mat::from_fn(11, 3, |i, j| ((i + 1) * (j + 3) % 13) as f64);
    let y: Vec<_> = (0..11)
        .map(|i| x[(i, 0)] - 0.7 * x[(i, 1)] + i as f64)
        .collect();
    let cv = CrossValidation::new(FoldAssignments::new((0..11).map(|i| i % 3).collect()).unwrap());
    let solver = CoordinateDescent::new().tolerance(1e-9);
    // Exercise a full prediction batch and a shorter final batch.
    let options = PathOptions::new().nlambda(11).lambda_min_ratio(0.1);
    let template = L1::new(1.);
    let dense = PenalizedProblem::new(&x, Gaussian::new(&y), template)
        .cross_validate_regularization_path_with(&solver, &options, &cv)
        .unwrap();
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/buffered");
    for (name, layout, order) in [
        (
            "array-C.npy",
            BinaryLayout::RowMajor,
            ByteOrder::LittleEndian,
        ),
        (
            "array-F.npy",
            BinaryLayout::ColumnMajor,
            ByteOrder::BigEndian,
        ),
    ] {
        let reader =
            BinaryMatrix::<f64>::open_with_options(dir.join(name), [11, 3], layout, order, 128)
                .unwrap();
        let problem = PenalizedProblem::new(&reader, Gaussian::new(&y), template);
        for block in [[1, 1], [4, 2], [11, 3]] {
            let mut buffer = vec![99.; block[0] * block[1] + 1];
            let streamed = cross_validate_buffered_lasso(
                &problem,
                &solver,
                BufferedPath::Automatic(options),
                &cv,
                block,
                &mut buffer,
            )
            .unwrap();
            assert_eq!(streamed.selected_index(), dense.selected_index());
            assert_eq!(buffer.last(), Some(&99.));
            for (a, b) in streamed.folds().iter().zip(dense.folds()) {
                assert_eq!(a.scores().len(), 11);
                for (u, v) in a.scores().iter().zip(b.scores()) {
                    assert!((u - v).abs() < 1e-7);
                }
                for (u, v) in a.path().fits().iter().zip(b.path().fits()) {
                    assert!((u.objective() - v.objective()).abs() < 1e-9);
                    assert!(u.kkt_violation() <= 1e-9);
                    assert!((u.duality_gap() - v.duality_gap()).abs() < 1e-8);
                }
            }
        }
        let datafit = Gaussian::new(&y).fit_intercept(false);
        let points = vec![template, L1::new(0.1), L1::new(0.)];
        let reference = PenalizedProblem::new(&x, datafit, template)
            .with_centers(vec![1.; 3])
            .with_scales(vec![2.; 3])
            .fit_path_with(&solver, points.clone())
            .unwrap();
        let problem = PenalizedProblem::new(&reader, datafit, template)
            .with_centers(vec![1.; 3])
            .with_scales(vec![2.; 3]);
        let result = fit_buffered_lasso_path(
            &problem,
            &solver,
            BufferedPath::Explicit(points),
            [3, 2],
            &mut [0.; 6],
        )
        .unwrap();
        for (u, v) in result.fits().iter().zip(reference.fits()) {
            assert_eq!(u.termination(), Termination::Converged);
            for (a, b) in u.coefficients().iter().zip(v.coefficients()) {
                assert!((a - b).abs() < 1e-8);
            }
        }
    }
}

#[test]
fn buffered_lasso_reads_active_columns_and_retries_failed_sweeps() {
    use shrinkage::experimental::{BufferedPath, fit_buffered_lasso_path};
    use shrinkage::lazymatrix::{DenseBlock, MatrixErrorType, MatrixShape};
    use shrinkage::{CoordinateDescent, L1};
    use std::{cell::Cell, io, ops::Range};
    struct Source {
        column_reads: Cell<usize>,
        fail_once: Cell<bool>,
        check_reads: Cell<usize>,
    }
    impl MatrixShape for Source {
        fn nrows(&self) -> usize {
            64
        }
        fn ncols(&self) -> usize {
            32
        }
    }
    impl MatrixErrorType for Source {
        type Error = io::Error;
    }
    fn value(i: usize, j: usize) -> f64 {
        if (i & (j + 1)).count_ones() % 2 == 0 {
            1.
        } else {
            -1.
        }
    }
    impl ReadBlock<f64> for Source {
        fn read_block<'a>(
            &self,
            rows: Range<usize>,
            cols: Range<usize>,
            buf: &'a mut [f64],
        ) -> io::Result<DenseBlock<'a, f64>> {
            assert!(rows.len() * cols.len() <= 128);
            // After column summaries, only full checks read two columns.
            if self.column_reads.get() >= 32 && cols.len() == 2 {
                self.check_reads.set(self.check_reads.get() + 1);
            }
            if cols.len() == 1 {
                self.column_reads.set(self.column_reads.get() + 1);
                // After the summaries, only the first column can be active.
                if self.column_reads.get() > 32 {
                    assert_eq!(cols, 0..1);
                }
                if self.column_reads.get() == 33 && self.fail_once.replace(false) {
                    return Err(io::Error::other("sweep failed"));
                }
            }
            for (i, r) in rows.clone().enumerate() {
                for (j, c) in cols.clone().enumerate() {
                    buf[i * cols.len() + j] = value(r, c);
                }
            }
            Ok(DenseBlock::new(
                &buf[..rows.len() * cols.len()],
                rows.len(),
                cols.len(),
            ))
        }
    }
    let source = Source {
        column_reads: Cell::new(0),
        fail_once: Cell::new(true),
        check_reads: Cell::new(0),
    };
    let y: Vec<_> = (0..64).map(|i| value(i, 0)).collect();
    let problem = PenalizedProblem::new(&source, Gaussian::new(&y), L1::new(0.8));
    let mut buf = [0.; 128];
    let mut run = || {
        fit_buffered_lasso_path(
            &problem,
            &CoordinateDescent::new(),
            BufferedPath::Explicit(vec![L1::new(0.8), L1::new(0.7), L1::new(0.7)]),
            [64, 2],
            &mut buf,
        )
    };
    assert!(matches!(
        run(),
        Err(FitError::Backend {
            operation: "reading a coordinate column",
            ..
        })
    ));
    source.column_reads.set(0);
    source.check_reads.set(0);
    // Retry with the same read buffer after the injected error.
    let result = run().unwrap();
    let checks: usize = result
        .fits()
        .iter()
        .map(|fit| fit.working_set_diagnostics().full_checks)
        .sum();
    // Every point still checks all features. Only the two warm starts
    // can use the preceding final check without rereading the design.
    assert_eq!(
        source.check_reads.get(),
        (checks - 2) * (source.ncols() / 2)
    );
    assert_eq!(result.fits()[2].iterations(), 0);
    assert_eq!(
        result.fits()[2].dual_certificate(),
        result.fits()[1].dual_certificate()
    );
    assert_eq!(
        result.fits()[2].duality_gap(),
        result.fits()[1].duality_gap()
    );
    for fit in result.fits() {
        assert_eq!(fit.termination(), Termination::Converged);
        let expected = if fit.iterations() == 0 { 1 } else { 2 };
        assert_eq!(fit.working_set_diagnostics().full_checks, expected);
        assert!(fit.working_set_diagnostics().feature_visits < 32);
    }
}

#[test]
fn buffered_warm_starts_rebuild_certificates_after_zero_penalty() {
    use shrinkage::experimental::{BufferedPath, fit_buffered_lasso_path};
    use shrinkage::{CoordinateDescent, L1};
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/buffered/bigmemory.bin");
    let reader = BinaryMatrix::<f64>::open_with_options(
        file,
        [11, 3],
        BinaryLayout::ColumnMajor,
        ByteOrder::LittleEndian,
        0,
    )
    .unwrap();
    // The null iterate meets the KKT tolerance at all three strengths.
    // The first certificate is zero, so scaling it back cannot recover the
    // correlations needed by the two subsequent penalties.
    let y: Vec<_> = (0..11).map(|i| ((i + 1) * 3 % 13) as f64 * 1e-8).collect();
    for intercept in [false, true] {
        let problem = PenalizedProblem::new(
            &reader,
            Gaussian::new(&y).fit_intercept(intercept),
            L1::new(1.),
        );
        let fit = |points| {
            fit_buffered_lasso_path(
                &problem,
                &CoordinateDescent::new().tolerance(1e-6),
                BufferedPath::Explicit(points),
                [4, 2],
                &mut [0.; 8],
            )
            .unwrap()
        };
        let penalties = [L1::new(0.), L1::new(1e-9), L1::new(1.)];
        let path = fit(penalties.to_vec());
        assert!(path.fits()[0].dual_certificate().iter().all(|&d| d == 0.));
        for (warm, penalty) in path.fits().iter().zip(penalties).skip(1) {
            let cold = fit(vec![penalty]);
            let cold = &cold.fits()[0];
            assert_eq!(warm.iterations(), 0);
            assert!(warm.dual_certificate().iter().any(|&d| d != 0.));
            assert_eq!(warm.dual_certificate(), cold.dual_certificate());
            assert_eq!(warm.kkt_violation(), cold.kkt_violation());
            assert_eq!(warm.duality_gap(), cold.duality_gap());
        }
    }
}

#[test]
fn buffered_lasso_borrows_training_columns_without_gathering() {
    use shrinkage::experimental::{BufferedPath, cross_validate_buffered_lasso};
    use shrinkage::lazymatrix::{BlockColumn, DenseBlock, MatrixErrorType, MatrixShape};
    use shrinkage::{CoordinateDescent, CrossValidation, FoldAssignments, L1};
    use std::{cell::Cell, convert::Infallible, ops::Range};

    struct Source {
        columns: [Vec<f64>; 3],
        direct: bool,
        reads: Cell<usize>,
    }
    impl MatrixShape for Source {
        fn nrows(&self) -> usize {
            self.columns[0].len()
        }
        fn ncols(&self) -> usize {
            self.columns.len()
        }
    }
    impl MatrixErrorType for Source {
        type Error = Infallible;
    }
    impl ReadBlock<f64> for Source {
        fn borrow_column(&self, j: usize) -> Option<BlockColumn<'_, f64>> {
            self.direct.then(|| BlockColumn::new(&self.columns[j]))
        }
        fn read_block<'a>(
            &self,
            rows: Range<usize>,
            cols: Range<usize>,
            buf: &'a mut [f64],
        ) -> Result<DenseBlock<'a, f64>, Infallible> {
            if cols.len() == 1 {
                self.reads.set(self.reads.get() + 1);
            }
            let len = rows.len() * cols.len();
            for (dst, i) in buf[..len]
                .chunks_exact_mut(cols.len().max(1))
                .zip(rows.clone())
            {
                for (value, j) in dst.iter_mut().zip(cols.clone()) {
                    *value = self.columns[j][i];
                }
            }
            Ok(DenseBlock::new(&buf[..len], rows.len(), cols.len()))
        }
    }

    let mut source = Source {
        columns: std::array::from_fn(|j| {
            (0..97).map(|i| ((i * (j + 3)) % 23) as f64 / 7.).collect()
        }),
        direct: false,
        reads: Cell::new(0),
    };
    let y: Vec<_> = (0..97)
        .map(|i| source.columns[0][i] - 0.7 * source.columns[2][i])
        .collect();
    let cv = CrossValidation::new(FoldAssignments::new((0..97).map(|i| i % 3).collect()).unwrap());
    let run = |source: &Source, bytes| {
        let problem = PenalizedProblem::new(source, Gaussian::new(&y), L1::new(1.));
        cross_validate_buffered_lasso(
            &problem,
            &CoordinateDescent::new().buffered_cache_bytes(bytes),
            BufferedPath::Explicit(vec![L1::new(0.25), L1::new(0.05)]),
            &cv,
            [97, 3],
            &mut [0.; 97 * 3],
        )
        .unwrap()
    };
    let packed = run(&source, 0);
    let uncached = source.reads.replace(0);
    // One slot cannot hold both signal columns. A larger budget fits both.
    let partial = run(&source, 97 * 8);
    let limited = source.reads.replace(0);
    let cached = run(&source, 97 * 8 * 2);
    let full = source.reads.replace(0);
    assert!(
        full < limited && limited < uncached,
        "{full} {limited} {uncached}"
    );
    source.direct = true;
    let borrowed = run(&source, usize::MAX);
    assert_eq!(source.reads.get(), 0);
    for actual in [partial, cached, borrowed] {
        assert_eq!(actual.selected_index(), packed.selected_index());
        assert_eq!(actual.fit().coefficients(), packed.fit().coefficients());
        for (a, b) in actual.folds().iter().zip(packed.folds()) {
            assert_eq!(a.scores(), b.scores());
            for (u, v) in a.path().fits().iter().zip(b.path().fits()) {
                assert_eq!(u.coefficients(), v.coefficients());
                assert_eq!(u.kkt_violation(), v.kkt_violation());
                assert_eq!(u.duality_gap(), v.duality_gap());
                assert_eq!(u.iterations(), v.iterations());
                assert_eq!(
                    u.working_set_diagnostics().full_checks,
                    v.working_set_diagnostics().full_checks
                );
            }
        }
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_buffered_folds_preserve_paths_and_report_the_first_failure() {
    use shrinkage::experimental::{
        BufferedPath, cross_validate_buffered_lasso, cross_validate_buffered_lasso_parallel,
    };
    use shrinkage::lazymatrix::{DenseBlock, MatrixErrorType, MatrixShape};
    use shrinkage::{
        CoordinateDescent, CrossValidation, CrossValidationError, FoldAssignments, L1, PathOptions,
    };
    use std::{
        io,
        ops::Range,
        sync::atomic::{AtomicUsize, Ordering},
    };

    struct Reader {
        fail: bool,
        failures: AtomicUsize,
    }
    impl MatrixShape for Reader {
        fn nrows(&self) -> usize {
            8
        }
        fn ncols(&self) -> usize {
            1
        }
    }
    impl MatrixErrorType for Reader {
        type Error = io::Error;
    }
    impl ReadBlock<f64> for Reader {
        fn read_block<'a>(
            &self,
            rows: Range<usize>,
            cols: Range<usize>,
            output: &'a mut [f64],
        ) -> io::Result<DenseBlock<'a, f64>> {
            assert_eq!(cols, 0..1);
            // Validation reads all eight rows. Each training set is a contiguous half.
            if self.fail && rows.len() == 4 {
                self.failures.fetch_add(1, Ordering::Relaxed);
                return Err(io::Error::other("training read failed"));
            }
            for (dst, i) in output.iter_mut().zip(rows.clone()) {
                *dst = i as f64;
            }
            Ok(DenseBlock::new(&output[..rows.len()], rows.len(), 1))
        }
    }
    let mut source = Reader {
        fail: true,
        failures: AtomicUsize::new(0),
    };
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 0, 0, 0, 1, 1, 1, 1]).unwrap());
    let solver = CoordinateDescent::new();
    let y = [2., 4., 1., 8., 7., 8., 9., 10.];
    let run = |reader: &Reader, workers: usize, path| {
        let problem = PenalizedProblem::new(reader, Gaussian::new(&y), L1::new(1.));
        let mut buffer = [f64::NAN; 9];
        let result = if workers == 0 {
            cross_validate_buffered_lasso(&problem, &solver, path, &cv, [8, 1], &mut buffer)
        } else {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    cross_validate_buffered_lasso_parallel(
                        &problem,
                        &solver,
                        path,
                        &cv,
                        [8, 1],
                        &mut buffer,
                    )
                })
        };
        assert!(buffer[8].is_nan());
        result
    };
    let explicit = BufferedPath::Explicit(vec![L1::new(0.2), L1::new(0.1)]);
    assert!(matches!(
        run(&source, 2, explicit.clone()),
        Err(CrossValidationError::Fold {
            fold: 0,
            source: FitError::Backend { .. }
        })
    ));
    assert_eq!(source.failures.load(Ordering::Relaxed), 2);
    source.fail = false;
    for path in [
        explicit,
        BufferedPath::Automatic(PathOptions::new().nlambda(4).lambda_min_ratio(0.1)),
    ] {
        let serial = run(&source, 0, path.clone()).unwrap();
        for workers in [1, 2, 4] {
            let fit = run(&source, workers, path.clone()).unwrap();
            assert_eq!(fit.selected_index(), serial.selected_index());
            assert_eq!(fit.mean_scores(), serial.mean_scores());
            assert_eq!(fit.standard_errors(), serial.standard_errors());
            assert_eq!(fit.fit().coefficients(), serial.fit().coefficients());
            for (a, b) in fit.folds().iter().zip(serial.folds()) {
                assert_eq!(a.validation_rows(), b.validation_rows());
                assert_eq!(a.scores(), b.scores());
                assert_eq!(a.path().lambdas(), b.path().lambdas());
                for (u, v) in a.path().fits().iter().zip(b.path().fits()) {
                    assert_eq!(u.coefficients(), v.coefficients());
                }
            }
        }
    }
}

#[test]
fn buffered_first_sweep_defers_zeros_and_full_checks_reactivate_them() {
    use shrinkage::experimental::{BufferedPath, fit_buffered_lasso_path};
    use shrinkage::{CoordinateDescent, L1, WorkingSetPolicy};

    // x0 is orthogonal to y, so its first update is zero. Updating x1
    // changes the residual enough that x0 must enter the solution later.
    let mut file = tempfile::NamedTempFile::new().unwrap();
    let y = [1_f64, 1., -1., -1.];
    let x = [1_f64, -1., 1., -1.];
    for j in 0..16 {
        for i in 0..4 {
            let value = match j {
                0 => x[i],
                1 => 0.8 * x[i] + 0.6 * y[i],
                _ => x[i] * y[i],
            };
            file.write_all(&value.to_le_bytes()).unwrap();
        }
    }
    let reader =
        BinaryMatrix::<f64>::open(file.path(), [4, 16], BinaryLayout::ColumnMajor).unwrap();
    let problem = PenalizedProblem::new(&reader, Gaussian::new(&y), L1::new(0.1));
    let run = |policy| {
        fit_buffered_lasso_path(
            &problem,
            &CoordinateDescent::new()
                .screening(false)
                .working_set_policy(policy)
                .tolerance(1e-10),
            BufferedPath::Explicit(vec![L1::new(0.1)]),
            [4, 1],
            &mut [0.; 4],
        )
        .unwrap()
    };
    let auto = run(WorkingSetPolicy::Auto);
    let explicit = run(WorkingSetPolicy::EverActive);
    let full = run(WorkingSetPolicy::Disabled);
    let fit = &auto.fits()[0];
    let stats = fit.working_set_diagnostics();
    assert!(stats.reactivations > 0);
    assert!(stats.feature_visits < explicit.fits()[0].working_set_diagnostics().feature_visits);
    assert!(fit.coefficients()[0] < -0.1);
    assert_eq!(fit.termination(), Termination::Converged);
    assert!(fit.kkt_violation() <= 1e-10);
    for (&a, &b) in fit.coefficients().iter().zip(full.fits()[0].coefficients()) {
        assert!((a - b).abs() < 1e-9);
    }
}

#[cfg(feature = "parallel")]
#[test]
fn parallel_lasso_shares_cache_during_folds_and_restores_it_for_refit() {
    use shrinkage::experimental::{BufferedPath, cross_validate_buffered_lasso_parallel};
    use shrinkage::lazymatrix::{DenseBlock, MatrixErrorType, MatrixShape};
    use shrinkage::{CoordinateDescent, CrossValidation, FoldAssignments, L1};
    use std::{
        convert::Infallible,
        ops::Range,
        sync::atomic::{AtomicUsize, Ordering},
    };

    // Large enough to split full-data paired scans even with four workers.
    const N: usize = 65_536;
    #[derive(Default)]
    struct Reader {
        folds: AtomicUsize,
        full: AtomicUsize,
    }
    impl MatrixShape for Reader {
        fn nrows(&self) -> usize {
            N
        }
        fn ncols(&self) -> usize {
            4
        }
    }
    impl MatrixErrorType for Reader {
        type Error = Infallible;
    }
    fn value(i: usize, j: usize) -> f64 {
        if i & (1 << j) == 0 { 1.0 } else { -1.0 }
    }
    impl ReadBlock<f64> for Reader {
        fn read_block<'a>(
            &self,
            rows: Range<usize>,
            cols: Range<usize>,
            dst: &'a mut [f64],
        ) -> Result<DenseBlock<'a, f64>, Infallible> {
            // Both training and scoring use contiguous half matrices.
            let counter = if rows.len() == N / 2 {
                &self.folds
            } else {
                &self.full
            };
            counter.fetch_add(1, Ordering::Relaxed);
            for (i, r) in rows.clone().enumerate() {
                for (j, c) in cols.clone().enumerate() {
                    dst[i * cols.len() + j] = value(r, c);
                }
            }
            Ok(DenseBlock::new(
                &dst[..rows.len() * cols.len()],
                rows.len(),
                cols.len(),
            ))
        }
    }
    let cv =
        CrossValidation::new(FoldAssignments::new((0..N).map(|i| i / (N / 2)).collect()).unwrap());
    let y: Vec<f64> = (0..N).map(|i| (0..4).map(|j| value(i, j)).sum()).collect();
    let run = |workers, bytes| {
        let reader = Reader::default();
        let problem = PenalizedProblem::new(&reader, Gaussian::new(&y), L1::new(0.1));
        let solver = CoordinateDescent::new().buffered_cache_bytes(bytes);
        let fit = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| {
                cross_validate_buffered_lasso_parallel(
                    &problem,
                    &solver,
                    BufferedPath::Explicit(vec![L1::new(0.1), L1::new(0.05)]),
                    &cv,
                    [N, 1],
                    &mut vec![0.; N],
                )
                .unwrap()
            });
        (
            reader.folds.into_inner(),
            reader.full.into_inner(),
            fit.mean_scores().to_vec(),
            fit.fit().coefficients().to_vec(),
        )
    };
    let budget = 2 * N * size_of::<f64>();
    let full = run(1, budget);
    let half = run(1, budget / 2);
    assert!(full.0 < half.0 && full.1 < half.1);
    // Even a larger pool can run only two folds concurrently.
    for workers in [2, 3, 4] {
        let result = run(workers, budget);
        assert_eq!(result.0, half.0);
        assert_eq!(result.1, full.1);
        assert_eq!(result.2, full.2);
        assert_eq!(result.3, full.3);
    }
}

#[test]
fn buffered_scoring_cancels_the_intercept_before_small_features() {
    use shrinkage::experimental::{BufferedPath, cross_validate_buffered};
    use shrinkage::{CrossValidation, FoldAssignments, L1};
    let r = [-4., 4., -4., 4.];
    let s = [-1., -1., 1., 1.];
    let x = faer::Mat::from_fn(8, 2, |i, j| {
        if j == 0 {
            2_f64.powi(53) + r[i % 4]
        } else {
            s[i % 4]
        }
    });
    let y: Vec<_> = (0..8).map(|i| r[i % 4] + s[i % 4]).collect();
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 0, 0, 0, 1, 1, 1, 1]).unwrap());
    let solver = ProximalGradient::new();
    let points = vec![L1::new(0.4), L1::new(0.)];
    let dense = PenalizedProblem::new(&x, Gaussian::new(&y), points[0])
        .cross_validate_path_with(&solver, points.clone(), &cv)
        .unwrap();
    assert_eq!(dense.selected_index(), 1);
    for layout in [BinaryLayout::RowMajor, BinaryLayout::ColumnMajor] {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        for k in 0..16 {
            let (i, j) = match layout {
                BinaryLayout::RowMajor => (k / 2, k % 2),
                BinaryLayout::ColumnMajor => (k % 8, k / 8),
            };
            file.write_all(&x[(i, j)].to_le_bytes()).unwrap();
        }
        let reader = BinaryMatrix::<f64>::open(file.path(), [8, 2], layout).unwrap();
        let problem = PenalizedProblem::new(&reader, Gaussian::new(&y), points[0]);
        for block in [[3, 1], [8, 2]] {
            let fit = cross_validate_buffered(
                &problem,
                &solver,
                BufferedPath::Explicit(points.clone()),
                &cv,
                block,
                &mut [0.; 16],
            )
            .unwrap();
            assert_eq!(fit.mean_scores(), dense.mean_scores());
            assert_eq!(fit.selected_index(), dense.selected_index());
        }
    }
}

#[test]
fn invalid_buffered_requests_do_not_read_the_design() {
    use shrinkage::experimental::{
        BufferedPath, cross_validate_buffered, fit_buffered_lasso_path, fit_buffered_path,
    };
    use shrinkage::{CoordinateDescent, CrossValidation, FoldAssignments, L1, PathOptions};
    let file = tempfile::NamedTempFile::new().unwrap();
    file.as_file().set_len(64).unwrap();
    let reader = BinaryMatrix::<f64>::open(file.path(), [8, 1], BinaryLayout::ColumnMajor).unwrap();
    file.as_file().set_len(0).unwrap();
    let problem = PenalizedProblem::new(&reader, Gaussian::new(&[1.; 8]), L1::new(1.));
    let invalid = BufferedPath::Automatic(PathOptions::new().nlambda(0));
    let solver = ProximalGradient::new();
    let cv = CrossValidation::new(FoldAssignments::new(vec![0, 0, 0, 0, 1, 1, 1, 1]).unwrap());
    let mut buffer = [0.; 8];
    let a = fit_buffered_path(&problem, &solver, invalid.clone(), [8, 1], &mut buffer).unwrap_err();
    let b = fit_buffered_lasso_path(
        &problem,
        &CoordinateDescent::new(),
        invalid,
        [8, 1],
        &mut buffer,
    )
    .unwrap_err();
    let c = cross_validate_buffered(
        &problem,
        &solver,
        BufferedPath::Explicit(vec![]),
        &cv,
        [8, 1],
        &mut buffer,
    )
    .unwrap_err();
    for error in [a, b] {
        assert!(error.to_string().contains("nlambda"));
    }
    let valid = BufferedPath::Explicit(vec![L1::new(1.)]);
    let short = PenalizedProblem::new(&reader, Gaussian::new(&[1.; 7]), L1::new(1.));
    assert!(matches!(
        fit_buffered_path(&short, &solver, valid.clone(), [8, 1], &mut buffer),
        Err(FitError::InvalidInput { .. })
    ));
    assert!(matches!(
        fit_buffered_lasso_path(
            &short,
            &CoordinateDescent::new(),
            valid.clone(),
            [8, 1],
            &mut buffer
        ),
        Err(FitError::InvalidInput { .. })
    ));
    assert!(matches!(
        fit_buffered_path(
            &problem,
            &solver.max_iterations(0),
            valid.clone(),
            [8, 1],
            &mut buffer
        ),
        Err(FitError::InvalidInput { .. })
    ));
    assert!(matches!(
        fit_buffered_lasso_path(
            &problem,
            &CoordinateDescent::new().max_iterations(0),
            valid,
            [8, 1],
            &mut buffer
        ),
        Err(FitError::InvalidInput { .. })
    ));
    assert!(c.to_string().contains("at least one candidate"));
}
