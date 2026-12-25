//! Streamed cross-validation with independent training and scoring workspaces.
use super::*;
use crate::experimental::{BufferedPath, validate_buffered};
use crate::{CoordinateDescent, Gaussian, L1, LassoFit};
use crate::{NullModelDatafit, ProximalFit, ProximalGradient, ProximalPenalty};
use lazymatrix::{BufferedMatrix, MatrixRead, MatrixShape, ReadBlock, SelectedRows};

/// Fit and score a streamed path on each fold, then refit on all rows.
///
/// The full design is validated once. Training statistics and automatic path
/// anchors use only training observations. Each selection may read through
/// gaps using an additional scratch block no larger than the caller's buffer.
/// Folds run serially and retain their fitted paths and validation scores.
/// Scoring batches up to eight path points, using at most 1 MiB per fold
/// for predictions or one prediction vector if it is larger.
///
/// # Errors
/// Returns configuration, backend, convergence, fitting or scoring failures.
///
/// # Panics
/// Panics for invalid block dimensions or insufficient buffer space.
pub fn cross_validate_buffered<M, D, P>(
    problem: &PenalizedProblem<&M, D, P>,
    solver: &ProximalGradient,
    path: BufferedPath<P>,
    cv: &CrossValidation,
    block: [usize; 2],
    buffer: &mut [f64],
) -> Result<CrossValidationFit<ProximalFit, P>, CrossValidationError<M::Error>>
where
    M: ReadBlock<f64> + ?Sized,
    D: CrossValidationDatafit + NullModelDatafit,
    for<'a> D::WithResponse<'a>: NullModelDatafit,
    P: ProximalPenalty + PathPenalty<AtStrength = P> + Clone,
{
    run(
        problem,
        solver,
        path,
        cv,
        (block, buffer),
        serial_folds,
        |path, matrix| solver.solve(problem, path, matrix),
    )
}

/// Cross-validate a serial Gaussian lasso path using file-backed working sets.
///
/// Each fold fits its own normalization and automatic path anchor. The solver
/// reuses a single column in addition to the scan and row-selection buffers.
/// Scoring uses the same prediction batches as [`cross_validate_buffered`].
///
/// # Errors
/// Returns configuration, backend, convergence, fitting or scoring failures.
///
/// # Panics
/// Panics for invalid block dimensions or insufficient buffer space.
pub fn cross_validate_buffered_lasso<M: ReadBlock<f64> + ?Sized>(
    problem: &PenalizedProblem<&M, Gaussian<'_>, L1>,
    solver: &CoordinateDescent,
    path: BufferedPath<L1>,
    cv: &CrossValidation,
    block: [usize; 2],
    buffer: &mut [f64],
) -> Result<CrossValidationFit<LassoFit, L1>, CrossValidationError<M::Error>> {
    run(
        problem,
        solver,
        path,
        cv,
        (block, buffer),
        serial_folds,
        |path, matrix| solver.solve(problem, path, matrix),
    )
}

/// Run buffered proximal CV folds on the active Rayon pool.
///
/// Each active fold allocates a private block buffer and row-selection scratch.
/// Validation and the final refit reuse the caller's buffer. Each path is
/// serial. With one worker the entire operation uses the serial implementation.
///
/// # Errors
/// As for [`cross_validate_buffered`]. Returns the first error in fold order.
///
/// # Panics
/// Panics for invalid block dimensions or insufficient buffer space.
#[cfg(feature = "parallel")]
pub fn cross_validate_buffered_parallel<M, D, P>(
    problem: &PenalizedProblem<&M, D, P>,
    solver: &ProximalGradient,
    path: BufferedPath<P>,
    cv: &CrossValidation,
    block: [usize; 2],
    buffer: &mut [f64],
) -> Result<CrossValidationFit<ProximalFit, P>, CrossValidationError<M::Error>>
where
    M: ReadBlock<f64> + Sync + ?Sized,
    M::Error: Send,
    D: CrossValidationDatafit + NullModelDatafit + Sync,
    for<'a> D::WithResponse<'a>: NullModelDatafit,
    P: ProximalPenalty + PathPenalty<AtStrength = P> + Clone + Send,
{
    run(
        problem,
        solver,
        path,
        cv,
        (block, buffer),
        parallel_folds,
        |path, matrix| solver.solve(problem, path, matrix),
    )
}

/// Run buffered Gaussian lasso CV folds on the active Rayon pool.
///
/// Folds share the reader and own their block buffers, working sets and
/// residuals. Validation and the final refit reuse the caller's buffer.
/// Penalty points run in order within each fold. Concurrent folds split
/// [the column cache budget](CoordinateDescent::buffered_cache_bytes)
/// equally. The full-data refit uses the entire budget. For large matrices
/// with single-column blocks or packed column-major storage, workers share
/// the cached columns and compute paired correlations over disjoint column
/// ranges. Each worker uses one extra block. Coordinate updates stay serial.
///
/// # Errors
/// As for [`cross_validate_buffered_lasso`]. Returns the first error in fold order.
///
/// # Panics
/// Panics for invalid block dimensions or insufficient buffer space.
#[cfg(feature = "parallel")]
pub fn cross_validate_buffered_lasso_parallel<M>(
    problem: &PenalizedProblem<&M, Gaussian<'_>, L1>,
    solver: &CoordinateDescent,
    path: BufferedPath<L1>,
    cv: &CrossValidation,
    block: [usize; 2],
    buffer: &mut [f64],
) -> Result<CrossValidationFit<LassoFit, L1>, CrossValidationError<M::Error>>
where
    M: ReadBlock<f64> + Sync + ?Sized,
    M::Error: Send,
{
    use crate::solver::coordinate::PairScan;

    // The refit starts after the fold workspaces have been dropped.
    let workers = rayon::current_num_threads();
    let fold_solver = solver.for_concurrent_folds(workers.min(cv.folds.nfolds()));
    run(
        problem,
        &fold_solver,
        path,
        cv,
        (block, buffer),
        parallel_folds,
        |path, matrix| {
            let scan = (workers > 1).then_some::<PairScan<M>>(|design, cache, inputs, outputs| {
                design.parallel_pairs(cache, inputs, outputs)
            });
            crate::path::coordinate::buffered::solve(problem, solver, path, matrix, scan)
        },
    )
}

trait FoldSolver<D, P> {
    type Fit: ValidationFit;
    fn validate_path<E>(&self, path: &BufferedPath<P>) -> Result<(), FitError<E>>;
    fn solve<M: ReadBlock<f64> + ?Sized>(
        &self,
        problem: &PenalizedProblem<&M, D, P>,
        path: &BufferedPath<P>,
        matrix: &BufferedMatrix<&M, f64, &mut [f64]>,
    ) -> Result<PathFit<Self::Fit, P>, FitError<M::Error>>;
    fn parameters(fit: &Self::Fit) -> (&[f64], f64);
}

impl<
    D: NullModelDatafit + crate::SmoothDatafit,
    P: ProximalPenalty + PathPenalty<AtStrength = P> + Clone,
> FoldSolver<D, P> for ProximalGradient
{
    type Fit = ProximalFit;
    fn validate_path<E>(&self, _: &BufferedPath<P>) -> Result<(), FitError<E>> {
        self.validate().map(|_| ())
    }
    fn solve<M: ReadBlock<f64> + ?Sized>(
        &self,
        problem: &PenalizedProblem<&M, D, P>,
        path: &BufferedPath<P>,
        matrix: &BufferedMatrix<&M, f64, &mut [f64]>,
    ) -> Result<PathFit<Self::Fit, P>, FitError<M::Error>> {
        crate::path::proximal::solve(problem, self, path, matrix)
    }
    fn parameters(fit: &Self::Fit) -> (&[f64], f64) {
        (fit.coefficients(), fit.intercept())
    }
}

impl<'y> FoldSolver<Gaussian<'y>, L1> for CoordinateDescent {
    type Fit = LassoFit;
    fn validate_path<E>(&self, path: &BufferedPath<L1>) -> Result<(), FitError<E>> {
        crate::path::coordinate::buffered::validate_path(self, path)
    }
    fn solve<M: ReadBlock<f64> + ?Sized>(
        &self,
        problem: &PenalizedProblem<&M, Gaussian<'y>, L1>,
        path: &BufferedPath<L1>,
        matrix: &BufferedMatrix<&M, f64, &mut [f64]>,
    ) -> Result<PathFit<Self::Fit, L1>, FitError<M::Error>> {
        crate::path::coordinate::buffered::solve(problem, self, path, matrix, None)
    }
    fn parameters(fit: &Self::Fit) -> (&[f64], f64) {
        (fit.coefficients(), fit.intercept())
    }
}

fn run<M, D, P, S, F>(
    problem: &PenalizedProblem<&M, D, P>,
    solver: &S,
    mut path: BufferedPath<P>,
    cv: &CrossValidation,
    (block, buffer): ([usize; 2], &mut [f64]),
    schedule: impl FnOnce(
        &FoldPlan<'_, M, D, S>,
        &P,
        &BufferedPath<P>,
        &mut [f64],
    ) -> FoldResults<F, P, M::Error>,
    refit: impl FnOnce(
        &BufferedPath<P>,
        &BufferedMatrix<&M, f64, &mut [f64]>,
    ) -> Result<PathFit<F, P>, FitError<M::Error>>,
) -> Result<CrossValidationFit<F, P>, CrossValidationError<M::Error>>
where
    M: ReadBlock<f64> + ?Sized,
    D: CrossValidationDatafit,
    P: PathPenalty<AtStrength = P> + Clone,
    F: ValidationFit,
    S: FoldSolver<D, P, Fit = F> + for<'a> FoldSolver<D::WithResponse<'a>, P, Fit = F>,
{
    let validation = problem.validation_inputs(cv)?;
    let (count, fractions) = match &mut path {
        BufferedPath::Explicit(points) => (explicit_count(points)?, None),
        BufferedPath::Automatic(options) => {
            let (aligned, fractions) = validation.path_options(options)?;
            *options = aligned;
            (fractions.len(), Some(fractions))
        }
    };
    <S as FoldSolver<D, P>>::validate_path(solver, &path)?;
    validate_buffered(&BufferedMatrix::with_buffer(
        validation.design,
        block,
        &mut *buffer,
    ))?;
    let plan = FoldPlan {
        validation: &validation,
        solver,
        cv,
        block,
        count,
    };
    let folds = schedule(&plan, problem.penalty(), &path, buffer)?;
    finish(cv, validation.metric, folds, fractions, || {
        let matrix = BufferedMatrix::with_buffer(validation.design, block, buffer);
        refit(&path, &matrix)
    })
}

type FoldResults<F, P, E> = Result<Vec<FoldPath<F, P>>, CrossValidationError<E>>;

struct FoldPlan<'a, M: ?Sized, D, S> {
    validation: &'a ValidationFolds<'a, M, D>,
    solver: &'a S,
    cv: &'a CrossValidation,
    block: [usize; 2],
    count: usize,
}

fn serial_folds<M, D, P, S, F>(
    plan: &FoldPlan<'_, M, D, S>,
    penalty: &P,
    path: &BufferedPath<P>,
    buffer: &mut [f64],
) -> FoldResults<F, P, M::Error>
where
    M: ReadBlock<f64> + ?Sized,
    D: CrossValidationDatafit,
    P: Clone,
    F: ValidationFit,
    S: for<'a> FoldSolver<D::WithResponse<'a>, P, Fit = F>,
{
    (0..plan.cv.folds.nfolds())
        .map(|fold| plan.fit(fold, penalty.clone(), path, buffer))
        .collect()
}

#[cfg(feature = "parallel")]
fn parallel_folds<M, D, P, S, F>(
    plan: &FoldPlan<'_, M, D, S>,
    penalty: &P,
    path: &BufferedPath<P>,
    buffer: &mut [f64],
) -> FoldResults<F, P, M::Error>
where
    M: ReadBlock<f64> + Sync + ?Sized,
    M::Error: Send,
    D: CrossValidationDatafit + Sync,
    P: Clone + Send,
    F: ValidationFit + Send,
    S: for<'a> FoldSolver<D::WithResponse<'a>, P, Fit = F> + Sync,
{
    if rayon::current_num_threads() == 1 {
        return serial_folds(plan, penalty, path, buffer);
    }
    // Some proximal penalties carry non-Sync scratch. Hold the lock only
    // while cloning the fold's inputs, never during fitting or storage reads.
    let inputs = std::sync::Mutex::new((penalty.clone(), path.clone()));
    super::parallel::fit_folds(plan.cv, |fold| {
        let (penalty, path) = inputs.lock().unwrap().clone();
        let mut scratch = vec![0.; plan.block[0] * plan.block[1]];
        plan.fit(fold, penalty, &path, &mut scratch)
    })
}

// Each path point already owns a coefficient vector. Borrow these as
// matrix columns so scoring does not copy a potentially wide design's fits.
struct Coefficients<'a>(&'a [(&'a [f64], f64)]);

impl MatrixShape for Coefficients<'_> {
    fn nrows(&self) -> usize {
        self.0[0].0.len()
    }
    fn ncols(&self) -> usize {
        self.0.len()
    }
}

impl MatrixRead<f64> for Coefficients<'_> {
    fn get(&self, row: usize, column: usize) -> f64 {
        self.0[column].0[row]
    }
}

impl<M: ReadBlock<f64> + ?Sized, D: CrossValidationDatafit, S> FoldPlan<'_, M, D, S> {
    fn fit<P, F: ValidationFit>(
        &self,
        fold: usize,
        penalty: P,
        path: &BufferedPath<P>,
        buffer: &mut [f64],
    ) -> Result<FoldPath<F, P>, CrossValidationError<M::Error>>
    where
        S: for<'a> FoldSolver<D::WithResponse<'a>, P, Fit = F>,
    {
        let Self {
            validation,
            solver,
            cv,
            block,
            count,
        } = *self;
        let capacity = block[0] * block[1];
        let result = (|| {
            let (train, held) = cv.folds.rows(fold);
            let response = |rows: &[usize]| {
                rows.iter()
                    .map(|&i| validation.datafit.response()[i])
                    .collect::<Vec<_>>()
            };
            let fits = {
                let reader = SelectedRows::new(validation.design, &train).with_read_ahead(capacity);
                let y = response(&train);
                let datafit = validation.datafit.with_response(&y);
                datafit
                    .validate_training()
                    .map_err(|e| FitError::from_component(e, 0))?;
                let training = PenalizedProblem::new(&reader, datafit, penalty)
                    .normalize(validation.normalization);
                let matrix = BufferedMatrix::with_buffer(&reader, block, &mut *buffer);
                solver.solve(&training, path, &matrix)?
            };
            if fits.len() != count {
                return Err(invalid(
                    "every cross-validation path must fit the complete candidate sequence",
                ));
            }
            let reader = SelectedRows::new(validation.design, &held).with_read_ahead(capacity);
            let matrix = BufferedMatrix::with_buffer(reader, block, &mut *buffer);
            let y = response(&held);
            // Keep at most eight predictions and limit their total size to
            // 1 MiB per fold, or one prediction if that is larger.
            const PREDICTION_VALUES: usize = 1024 * 1024 / size_of::<f64>();
            let batch = (PREDICTION_VALUES / held.len()).clamp(1, 8).min(count);
            let mut predictors = vec![0.; held.len() * batch];
            let mut scores = Vec::with_capacity(count);
            for points in fits.fits().chunks(batch) {
                let parameters: Vec<_> = points
                    .iter()
                    .map(<S as FoldSolver<D::WithResponse<'_>, P>>::parameters)
                    .collect();
                let output = &mut predictors[..held.len() * points.len()];
                // Cancel large feature offsets against the intercept before
                // smaller contributions can be rounded away.
                for (predictor, &(_, intercept)) in
                    output.chunks_exact_mut(held.len()).zip(&parameters)
                {
                    predictor.fill(intercept);
                }
                matrix
                    .matmat_add_into(
                        &Coefficients(&parameters),
                        &mut faer::MatMut::from_column_major_slice_mut(
                            output,
                            held.len(),
                            points.len(),
                        ),
                    )
                    .map_err(|source| FitError::Backend {
                        operation: "predicting held-out rows",
                        source,
                    })?;
                for predictor in output.chunks_exact(held.len()) {
                    scores.push(
                        validation
                            .metric
                            .score(&y, predictor)
                            .map_err(|e| FitError::from_component(e, 0))?,
                    );
                }
            }
            Ok(FoldPath {
                validation_rows: held,
                path: fits,
                scores,
            })
        })()
        .map_err(|source| CrossValidationError::Fold { fold, source })?;
        check_convergence(&result.path, Some(fold))?;
        Ok(result)
    }
}
