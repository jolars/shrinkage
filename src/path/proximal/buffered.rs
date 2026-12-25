use super::*;
use crate::{PenalizedProblem, experimental::validate_buffered};
use lazymatrix::{BufferedMatrix, MatrixShape, ReadBlock};

/// Candidates for a streamed regularization path.
#[derive(Clone)]
pub enum BufferedPath<P> {
    /// Complete penalties in fitting order.
    Explicit(Vec<P>),
    /// Derive strengths from the problem's template penalty.
    Automatic(PathOptions),
}

/// Fit a warm-start path with a reusable block buffer.
///
/// # Errors
/// Returns input, backend or solver errors without a partial path.
///
/// # Panics
/// Panics for invalid block dimensions or insufficient buffer space.
pub fn fit_buffered_path<M, D, P>(
    problem: &PenalizedProblem<&M, D, P>,
    solver: &ProximalGradient,
    path: BufferedPath<P>,
    block: [usize; 2],
    buffer: &mut [f64],
) -> Result<PathFit<ProximalFit, P>, FitError<M::Error>>
where
    M: ReadBlock<f64> + ?Sized,
    D: SmoothDatafit + NullModelDatafit,
    P: ProximalPenalty + PathPenalty<AtStrength = P> + Clone,
{
    let design = BufferedMatrix::with_buffer(*problem.design(), block, buffer);
    validate_rows(design.nrows(), problem.datafit())?;
    solver.validate()?;
    if let BufferedPath::Automatic(options) = &path {
        options.validate()?;
    }
    if matches!(&path, BufferedPath::Explicit(points) if points.is_empty()) {
        return Ok(PathFit::explicit(Vec::new(), Vec::new()));
    }
    validate_buffered(&design)?;
    solve(problem, solver, &path, &design)
}

pub(crate) fn solve<M, D, P>(
    problem: &PenalizedProblem<&M, D, P>,
    solver: &ProximalGradient,
    path: &BufferedPath<P>,
    matrix: &BufferedMatrix<&M, f64, &mut [f64]>,
) -> Result<PathFit<ProximalFit, P>, FitError<M::Error>>
where
    M: ReadBlock<f64> + ?Sized,
    D: SmoothDatafit + NullModelDatafit,
    P: ProximalPenalty + PathPenalty<AtStrength = P> + Clone,
{
    let datafit = problem.datafit();
    validate_rows(matrix.nrows(), datafit)?;
    let threshold = solver.validate()?;
    let prepared = crate::problem::prepare_normalization(
        matrix,
        problem.normalization(),
        problem.centers(),
        problem.scales(),
        datafit.fits_intercept(),
    )?;
    let mut design = NativeDesign::new(prepared);
    let result = match path {
        BufferedPath::Explicit(points) => fit_prepared(
            &mut design,
            datafit,
            solver,
            threshold,
            0.,
            PathPlan::Explicit(points.clone()),
            |_| Ok(None),
        )?,
        BufferedPath::Automatic(options) => automatic(
            &mut design,
            datafit,
            problem.penalty(),
            solver,
            options,
            threshold,
        )?,
    };
    let preprocessing = design.into_preprocessing();
    result.try_map_fits(|solution| ProximalFit::from_solution(solution, preprocessing.clone()))
}
