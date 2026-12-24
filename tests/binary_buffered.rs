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
