use std::sync::Mutex;

use rayon::prelude::*;

use super::{
    CrossValidation, CrossValidationDatafit, CrossValidationError, CrossValidationFit, FoldPath,
    RowSubset, ValidationFit, explicit_count, finish,
};
use crate::{FitError, PathOptions, PathPenalty, PathSolver, Problem, RegularizationPathSolver};

impl<M, D, P> Problem<&M, D, P>
where
    M: RowSubset + Sync + ?Sized,
    M::Error: Send,
    D: CrossValidationDatafit + Sync,
{
    /// Cross-validate an explicit penalty sequence across folds on the active Rayon pool.
    ///
    /// Available with the `parallel` Cargo feature. Each fold fits its path in
    /// candidate order. Use `rayon::ThreadPool::install` to limit how many folds
    /// run concurrently. Selection and the full-data refit follow the fold fits.
    ///
    /// # Errors
    /// Returns the same validation and fitting errors as [`Self::cross_validate_path_with`].
    /// If multiple folds fail, returns the error from the lowest-numbered fold.
    pub fn cross_validate_path_parallel_with<S, Q, F>(
        &self,
        solver: &S,
        penalties: Vec<Q>,
        cv: &CrossValidation,
    ) -> Result<CrossValidationFit<F, Q>, CrossValidationError<M::Error>>
    where
        Q: Clone + Send,
        F: ValidationFit + Send,
        S: PathSolver<Self, Q, Fit = F, Error = FitError<M::Error>> + Sync,
        for<'a> S: PathSolver<
                Problem<&'a M::Subset, D::WithResponse<'a>, ()>,
                Q,
                Fit = F,
                Error = FitError<M::Error>,
            >,
    {
        if rayon::current_num_threads() == 1 {
            return self.cross_validate_path_with(solver, penalties, cv);
        }
        let validation = self.validation_folds(cv)?;
        let count = explicit_count(&penalties)?;
        let penalties = Mutex::new(penalties);
        let folds = fit_folds(cv, |fold| {
            validation.fit_fold(
                fold,
                count,
                || (),
                |problem| {
                    let candidates = penalties.lock().unwrap().clone();
                    solver.solve_path(problem, candidates)
                },
            )
        })?;
        finish(cv, validation.metric, folds, None, || {
            solver.solve_path(self, penalties.into_inner().unwrap())
        })
    }

    /// Cross-validate automatic regularization paths across folds on the active Rayon pool.
    ///
    /// Available with the `parallel` Cargo feature. Each fold fits its own
    /// preprocessing and anchor and follows the shared sequence of relative
    /// strengths. Use `rayon::ThreadPool::install` to set the worker budget.
    ///
    /// # Errors
    /// Returns the same validation and fitting errors as
    /// [`Self::cross_validate_regularization_path_with`]. If multiple folds fail,
    /// returns the error from the lowest-numbered fold.
    pub fn cross_validate_regularization_path_parallel_with<S, F>(
        &self,
        solver: &S,
        options: &PathOptions,
        cv: &CrossValidation,
    ) -> Result<CrossValidationFit<F, P::AtStrength>, CrossValidationError<M::Error>>
    where
        P: PathPenalty + Clone + Send,
        P::AtStrength: Send,
        F: ValidationFit + Send,
        S: RegularizationPathSolver<
                Self,
                Fit = F,
                Penalty = P::AtStrength,
                Error = FitError<M::Error>,
            > + Sync,
        for<'a> S: RegularizationPathSolver<
                Problem<&'a M::Subset, D::WithResponse<'a>, P>,
                Fit = F,
                Penalty = P::AtStrength,
                Error = FitError<M::Error>,
            >,
    {
        if rayon::current_num_threads() == 1 {
            return self.cross_validate_regularization_path_with(solver, options, cv);
        }
        let validation = self.validation_folds(cv)?;
        let (options, fractions) = validation.path_options(options)?;
        // Clone under the lock so penalties with interior scratch storage need only Send.
        let penalty = Mutex::new(self.penalty().clone());
        let folds = fit_folds(cv, |fold| {
            validation.fit_fold(
                fold,
                fractions.len(),
                || penalty.lock().unwrap().clone(),
                |problem| solver.solve_regularization_path(problem, &options),
            )
        })?;
        finish(cv, validation.metric, folds, Some(fractions), || {
            solver.solve_regularization_path(self, &options)
        })
    }
}

fn fit_folds<F: Send, P: Send, E: Send>(
    cv: &CrossValidation,
    fit: impl Fn(usize) -> Result<FoldPath<F, P>, CrossValidationError<E>> + Send + Sync,
) -> Result<Vec<FoldPath<F, P>>, CrossValidationError<E>> {
    // Collect individual results in fold order before returning the first error.
    let results: Vec<_> = (0..cv.folds.nfolds()).into_par_iter().map(fit).collect();
    results.into_iter().collect()
}
