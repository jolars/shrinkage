//! Serial folds sharing one caller-owned read buffer.
use super::*;
use crate::experimental::{BufferedPath, validate_buffered};
use crate::{NullModelDatafit, ProximalFit, ProximalGradient, ProximalPenalty};
use lazymatrix::{BufferedMatrix, MatVecInto, ReadBlock, SelectedRows};

/// Fit and score a streamed path on each fold, then refit on all rows.
///
/// The full design is validated once. Training statistics and automatic path
/// anchors use only training observations. Each selection may read through
/// gaps using an additional scratch block no larger than the caller's buffer.
/// Folds run serially and retain their fitted paths and validation scores.
///
/// # Errors
/// Returns configuration, backend, convergence, fitting or scoring failures.
///
/// # Panics
/// Panics for invalid block dimensions or insufficient buffer space.
pub fn cross_validate_buffered<M, D, P>(
    problem: &PenalizedProblem<&M, D, P>,
    solver: &ProximalGradient,
    mut path: BufferedPath<P>,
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
    let validation = problem.validation_with(cv, |reader| {
        validate_buffered(&BufferedMatrix::with_buffer(reader, block, &mut *buffer))
    })?;
    let (count, fractions) = match &mut path {
        BufferedPath::Explicit(points) => (explicit_count(points)?, None),
        BufferedPath::Automatic(options) => {
            let (aligned, fractions) = validation.path_options(options)?;
            *options = aligned;
            (fractions.len(), Some(fractions))
        }
    };
    let capacity = block[0] * block[1];
    let mut folds = Vec::with_capacity(cv.folds.nfolds());
    for fold in 0..cv.folds.nfolds() {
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
                let training = PenalizedProblem::new(&reader, datafit, problem.penalty().clone())
                    .normalize(validation.normalization);
                let matrix = BufferedMatrix::with_buffer(&reader, block, &mut *buffer);
                crate::path::proximal::solve(&training, solver, &path, &matrix)?
            };
            if fits.len() != count {
                return Err(invalid(
                    "every cross-validation path must fit the complete candidate sequence",
                ));
            }
            let reader = SelectedRows::new(validation.design, &held).with_read_ahead(capacity);
            let matrix = BufferedMatrix::with_buffer(reader, block, &mut *buffer);
            let y = response(&held);
            let mut predictor = vec![0.; held.len()];
            let mut scores = Vec::with_capacity(count);
            for fit in fits.fits() {
                matrix
                    .matvec_into(
                        &faer::ColRef::from_slice(fit.coefficients()),
                        &mut predictor,
                    )
                    .map_err(|source| FitError::Backend {
                        operation: "predicting held-out rows",
                        source,
                    })?;
                for value in &mut predictor {
                    *value += fit.intercept();
                }
                scores.push(
                    validation
                        .metric
                        .score(&y, &predictor)
                        .map_err(|e| FitError::from_component(e, 0))?,
                );
            }
            Ok(FoldPath {
                validation_rows: held,
                path: fits,
                scores,
            })
        })()
        .map_err(|source| CrossValidationError::Fold { fold, source })?;
        check_convergence(&result.path, Some(fold))?;
        folds.push(result);
    }
    finish(cv, validation.metric, folds, fractions, || {
        let matrix = BufferedMatrix::with_buffer(validation.design, block, buffer);
        crate::path::proximal::solve(problem, solver, &path, &matrix)
    })
}
