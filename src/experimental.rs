//! Experimental buffered input for proximal gradient.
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
