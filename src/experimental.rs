//! Experimental buffered input for proximal gradient and Gaussian lasso.
//!
//! Use [`lazymatrix::BinaryMatrix`] for packed floating-point files or a
//! [`ReadBlock`] implementation for other storage formats.

use std::ops::ControlFlow;

use lazymatrix::{BufferedMatrix, MatrixShape, ReadBlock};

use crate::error::invalid;
use crate::solver::proximal::{NativeDesign, iterate};
use crate::{
    FitError, PenalizedProblem, ProximalFit, ProximalGradient, ProximalPenalty, SmoothDatafit,
};

/// Number of doubles in the 256 KiB read buffer used by the language bindings.
pub const DEFAULT_BLOCK_ELEMENTS: usize = 256 * 1024 / size_of::<f64>();

/// Choose a positive scan shape for a buffer of at most `max_elements` doubles.
///
/// Prefer complete columns for column-major files and complete rows for
/// row-major files or readers without hints. Split a longer row or column
/// across blocks. For regular chunk grids, read one logical chunk at a time,
/// clipping to the matrix dimensions. A smaller buffer can cause repeated
/// decoding. Backend decoding workspace and solver vectors are additional.
///
/// # Panics
/// Panics if `max_elements` is zero.
pub fn buffered_block_shape<M: ReadBlock<f64> + ?Sized>(
    reader: &M,
    max_elements: usize,
) -> [usize; 2] {
    use lazymatrix::{BlockAccess, BlockLayout};
    assert!(
        max_elements > 0,
        "block buffer must hold at least one value"
    );
    let (rows, cols) = (reader.nrows(), reader.ncols());
    if rows == 0 || cols == 0 {
        return [1, 1];
    }
    let row_major = |height: usize, width: usize| {
        let width = width.min(max_elements);
        [height.min(max_elements / width), width]
    };
    match reader.block_access() {
        Some(BlockAccess::Packed(BlockLayout::ColumnMajor)) => {
            let [width, height] = row_major(cols, rows);
            [height, width]
        }
        Some(BlockAccess::Chunked([h, w])) if h > 0 && w > 0 => row_major(h.min(rows), w.min(cols)),
        _ => row_major(rows, cols),
    }
}

/// Fit with existing proximal-gradient iteration over caller-buffered blocks.
///
/// Finite-entry validation and product passes reuse `buffer`. Normalization
/// statistics stream the same blocks unless the reader provides native statistics.
/// Partial products and failed blocks are discarded; a retry can reuse the same
/// buffer. The returned fit retains original-scale coefficients and training
/// preprocessing. Its regular `predict` method still requires borrowed columns.
///
/// # Example
///
/// Fit a column-major file written from a numeric R matrix with
/// `writeBin(as.double(x), "design.bin", size = 8, endian = "little")`.
/// Read complete columns when they fit in the buffer.
///
/// ```no_run
/// use shrinkage::experimental::fit_buffered;
/// use shrinkage::lazymatrix::{BinaryLayout, BinaryMatrix};
/// use shrinkage::{Gaussian, PenalizedProblem, ProximalGradient, Ridge};
///
/// # fn fit(y: &[f64]) -> Result<(), Box<dyn std::error::Error>> {
/// let x = BinaryMatrix::<f64>::open("design.bin", [y.len(), 128], BinaryLayout::ColumnMajor)?;
/// let problem = PenalizedProblem::new(&x, Gaussian::new(y), Ridge::new(0.1));
/// let mut buffer = vec![0.0; y.len() * 4];
/// let fit = fit_buffered(&problem, &ProximalGradient::new(), [y.len(), 4], &mut buffer)?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
/// Preserves backend errors during validation, statistics, and products, and
/// forwards the regular proximal solver's input and numerical errors.
///
/// # Panics
/// Panics for invalid block dimensions or insufficient buffer length, as in
/// [`BufferedMatrix::with_buffer`].
pub fn fit_buffered<M, D, P>(
    problem: &PenalizedProblem<&M, D, P>,
    options: &ProximalGradient,
    block_shape: [usize; 2],
    buffer: &mut [f64],
) -> Result<ProximalFit, FitError<M::Error>>
where
    M: ReadBlock<f64> + ?Sized,
    D: SmoothDatafit,
    P: ProximalPenalty,
{
    let threshold = options.validate()?;
    if problem.datafit().n_obs() != problem.design().nrows() {
        return Err(invalid(
            "datafit observation count must match training rows",
        ));
    }
    if problem.design().nrows() == 0 {
        return Err(invalid("training data must have at least one observation"));
    }
    let design = BufferedMatrix::with_buffer(*problem.design(), block_shape, buffer);
    validate_buffered(&design)?;
    let prepared = crate::problem::prepare_normalization(
        &design,
        problem.normalization(),
        problem.centers(),
        problem.scales(),
        problem.datafit().fits_intercept(),
    )?;
    let mut design = NativeDesign::new(prepared);
    let solution = iterate(
        &mut design,
        problem.datafit(),
        problem.penalty(),
        options,
        threshold,
    )?;
    ProximalFit::from_solution(solution, design.into_preprocessing())
}

pub(crate) fn validate_buffered<M: ReadBlock<f64>, B: AsMut<[f64]>>(
    design: &BufferedMatrix<M, f64, B>,
) -> Result<(), FitError<M::Error>> {
    let validation = design
        .scan(|row, col, block| {
            if let Some(k) = block.values().iter().position(|v| !v.is_finite()) {
                let (i, j) = block.coordinates(k);
                return ControlFlow::Break((row + i, col + j));
            }
            ControlFlow::Continue(())
        })
        .map_err(|source| FitError::Backend {
            operation: "validating buffered matrix entries",
            source,
        })?;
    if let ControlFlow::Break((row, col)) = validation {
        return Err(invalid(format!(
            "invalid matrix entry at row {row}, column {col}: expected a finite value"
        )));
    }
    Ok(())
}

pub use crate::cross_validation::buffered::cross_validate_buffered;
pub use crate::cross_validation::buffered::cross_validate_buffered_lasso;
#[cfg(feature = "parallel")]
pub use crate::cross_validation::buffered::{
    cross_validate_buffered_lasso_parallel, cross_validate_buffered_parallel,
};
pub use crate::path::coordinate::buffered::fit_buffered_lasso_path;
pub use crate::path::proximal::{BufferedPath, fit_buffered_path};
