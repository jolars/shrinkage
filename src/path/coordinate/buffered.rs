use super::*;
use crate::{
    PenalizedProblem,
    experimental::{BufferedPath, validate_buffered},
    solver::coordinate::{FileColumns, PairScan},
};
use lazymatrix::{BufferedMatrix, MatTransposeVecInto, MatrixShape, ReadBlock};

/// Fit a Gaussian lasso path with serial, file-backed coordinate descent.
///
/// Sweeps borrow columns when the reader supports it, including indexed
/// training rows. Otherwise they reuse one extra column of length `nrows`.
/// Use [`CoordinateDescent::buffered_cache_bytes`] to retain active columns
/// across sweeps. Working-set checks and residual updates can reuse these
/// columns by feature index. Only sweeps fill the cache, which never holds
/// all columns.
///
/// With automatic working sets and a positive penalty, a first sweep over
/// all eligible features can narrow later sweeps to previously active
/// features and initial optimality violations. Full checks can bring back
/// excluded features and always certify convergence.
/// After a path point converges, the next initial check reuses its full
/// correlations and recomputes the certificate for the new penalty. Checks
/// for convergence cover all features. Paired scans can reuse cached raw
/// columns for single-column blocks and packed column-major readers.
/// Keep the matrix unchanged throughout the path. Gram precomputation is
/// disabled. Prefer column-major storage for contiguous coordinate reads.
///
/// # Errors
/// Returns input, read or solver errors without a partial path.
///
/// # Panics
/// Panics for invalid block dimensions or insufficient buffer space.
pub fn fit_buffered_lasso_path<M: ReadBlock<f64> + ?Sized>(
    problem: &PenalizedProblem<&M, Gaussian<'_>, L1>,
    solver: &CoordinateDescent,
    path: BufferedPath<L1>,
    block: [usize; 2],
    buffer: &mut [f64],
) -> Result<PathFit<LassoFit, L1>, FitError<M::Error>> {
    let matrix = BufferedMatrix::with_buffer(*problem.design(), block, buffer);
    problem.datafit().validate(matrix.nrows())?;
    validate_path(solver, &path)?;
    if matches!(&path, BufferedPath::Explicit(points) if points.is_empty()) {
        return Ok(PathFit::explicit(Vec::new(), Vec::new()));
    }
    validate_buffered(&matrix)?;
    solve(problem, solver, &path, &matrix, None)
}

pub(crate) fn validate_path<E>(
    solver: &CoordinateDescent,
    path: &BufferedPath<L1>,
) -> Result<(), FitError<E>> {
    let solver = solver.precompute_gram(false);
    solver.validate(solver.criterion(L1::new(1.)))?;
    match path {
        BufferedPath::Explicit(points) => validate_penalties(&solver, points),
        BufferedPath::Automatic(options) => options.validate(),
    }
}

// Standalone paths and CV validate the response, path and design before fitting.
pub(crate) fn solve<M: ReadBlock<f64> + ?Sized>(
    problem: &PenalizedProblem<&M, Gaussian<'_>, L1>,
    solver: &CoordinateDescent,
    path: &BufferedPath<L1>,
    matrix: &BufferedMatrix<&M, f64, &mut [f64]>,
    scan: Option<PairScan<M>>,
) -> Result<PathFit<LassoFit, L1>, FitError<M::Error>> {
    let datafit = *problem.datafit();
    let solver = solver.precompute_gram(false);
    let prepared = crate::problem::prepare_normalization(
        matrix,
        problem.normalization(),
        problem.centers(),
        problem.scales(),
        datafit.fits_intercept(),
    )?;
    let plan = match path {
        BufferedPath::Explicit(points) => PathPlan::Explicit(points.clone()),
        BufferedPath::Automatic(options) => {
            let derivative = null_derivative(datafit)?;
            let mut gradient = vec![0.; matrix.ncols()];
            prepared
                .matrix
                .mat_transpose_vec_into(&derivative, &mut gradient)
                .map_err(|source| FitError::Backend {
                    operation: "computing the null gradient",
                    source,
                })?;
            let sequence = options
                .sequence(problem.penalty(), &gradient, matrix.nrows(), matrix.ncols())
                .map_err(|e| FitError::from_component(e, 0))?;
            validate_penalties(&solver, &sequence.penalties)?;
            PathPlan::Automatic {
                sequence,
                options: *options,
                null_deviance: crate::path::null_deviance(&datafit, matrix.nrows())?,
            }
        }
    };
    let design = FileColumns(&prepared.matrix, scan);
    let mut work = Workspace::new(&design, datafit, &solver, plan.penalties().len())?;
    let path = plan.fit(|point, measure_deviance| {
        let solution = solve_with_workspace(&design, None, datafit, point, &solver, &mut work)?;
        let deviance = measure_deviance.then(|| work.deviance()).transpose()?;
        let termination = solution.termination;
        Ok((solution, deviance, termination))
    })?;
    let preprocessing = prepared.into_preprocessing();
    path.try_map_fits(|solution| LassoFit::from_solution(solution, preprocessing.clone()))
}
