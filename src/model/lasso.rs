//! Gaussian lasso convenience configuration.

use crate::{CoordinateDescent, Gaussian, L1, Normalization, PenalizedProblem, WorkingSetPolicy};
pub use crate::{
    error::FitError as LassoError,
    fit::{LassoFit, Preprocessing, Termination},
    solver::StoppingCriterion,
};
use lazymatrix::{ColumnStats, RawColumns};

/// Gaussian lasso configuration.
///
/// Fits `||y - X_tilde * beta - beta_0||² / (2n) + lambda * ||beta||₁`.
/// The intercept is unpenalized. By default, `X_tilde` uses training-column
/// means and population standard deviations, and the penalty acts on the
/// normalized coefficients. Reported coefficients and predictions use the
/// original input scale.
///
/// Residual updates use `O(n + p)` storage. Eligible tall dense paths can
/// automatically cache column cross-products. Use [`Self::precompute_gram`]
/// to select the update mode explicitly.
/// Options are validated when [`Self::fit`] is called.
///
/// ```
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// # #[cfg(feature = "faer_v0_24")] {
/// use faer::Mat;
/// use shrinkage::{Lasso, Termination};
///
/// let x = Mat::from_fn(3, 1, |i, _| i as f64);
/// let fit = Lasso::new(0.1).fit(&x, &[1.0, 3.0, 5.0])?;
/// assert_eq!(fit.termination(), Termination::Converged);
/// let predictions = fit.predict(&x)?;
/// # }
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
#[must_use]
pub struct Lasso {
    lambda: f64,
    fit_intercept: bool,
    normalization: Normalization,
    supplied_centers: Option<Vec<f64>>,
    supplied_scales: Option<Vec<f64>>,
    stopping_criterion: Option<StoppingCriterion>,
    max_iterations: usize,
    precompute_gram: Option<bool>,
    working_set_policy: WorkingSetPolicy,
}

impl Lasso {
    /// Configure a fit with a finite, nonnegative penalty strength.
    ///
    /// Defaults to an intercept, [`Normalization::Auto`], a relative duality
    /// gap tolerance of `1e-6`, and at most `10_000` coordinate sweeps over the current working set.
    /// At zero penalty, the default is absolute KKT tolerance `1e-6`: scaling
    /// a residual cannot generally construct a useful zero-penalty dual vector.
    pub fn new(lambda: f64) -> Self {
        Self {
            lambda,
            fit_intercept: true,
            normalization: Normalization::Auto,
            supplied_centers: None,
            supplied_scales: None,
            stopping_criterion: None,
            max_iterations: 10_000,
            precompute_gram: None,
            working_set_policy: WorkingSetPolicy::Auto,
        }
    }

    /// Enable or disable the unpenalized intercept.
    ///
    /// With [`Normalization::Auto`], disabling the intercept also disables
    /// centering while retaining population-standard-deviation scaling.
    /// Explicit normalization choices are honored independently. Explicit
    /// centering can induce a fixed original-scale intercept even when this
    /// option is disabled.
    pub fn fit_intercept(mut self, enabled: bool) -> Self {
        self.fit_intercept = enabled;
        self
    }

    /// Select a training-column normalization preset or custom specification.
    ///
    /// Defaults to [`Normalization::Auto`]. Use [`Normalization::None`] for
    /// the raw design or [`Normalization::Custom`] to choose centering and
    /// scaling independently. Computed zero scales are replaced with one.
    /// Penalties act on normalized coefficients; reported parameters and
    /// predictions use the original scale.
    pub fn normalize(mut self, normalization: Normalization) -> Self {
        self.normalization = normalization;
        self
    }

    /// Supply column centers instead of computing them from the training data.
    ///
    /// This overrides the centering rule selected by [`Self::normalize`]. Each
    /// center must be finite, and the vector must have one entry per column.
    /// The values are checked by [`Self::fit`]. If scales are computed using
    /// L1, L2, or maximum-absolute scaling, they use these centers.
    pub fn with_centers(mut self, centers: Vec<f64>) -> Self {
        self.supplied_centers = Some(centers);
        self
    }

    /// Supply column scales instead of computing them from the training data.
    ///
    /// This overrides the scaling rule selected by [`Self::normalize`]. Each
    /// scale must be finite and strictly positive, and the vector must have one
    /// entry per column. The values are checked by [`Self::fit`].
    pub fn with_scales(mut self, scales: Vec<f64>) -> Self {
        self.supplied_scales = Some(scales);
        self
    }

    /// Set a finite, strictly positive absolute KKT tolerance.
    ///
    /// With `c_j = X_tilde_j' * residual / n`, the violation is
    /// `|c_j - lambda * sign(beta_j)|` for nonzero coefficients and
    /// `max(|c_j| - lambda, 0)` otherwise. When fitting an intercept, include
    /// `|mean(residual)|`. Convergence requires the largest violation to be at
    /// most this tolerance, confirmed after reconstructing the residual.
    pub fn tolerance(mut self, tolerance: f64) -> Self {
        self.stopping_criterion = Some(StoppingCriterion::kkt_violation(tolerance));
        self
    }

    /// Select the stopping criterion and its tolerances.
    ///
    /// The duality gap uses a fixed reference loss from the zero-coefficient
    /// model, with the intercept optimized when enabled. The legacy
    /// [`Self::tolerance`] setter selects absolute KKT violation.
    pub fn terminate_on(mut self, criterion: StoppingCriterion) -> Self {
        self.stopping_criterion = Some(criterion);
        self
    }

    /// Set a strictly positive limit on coordinate sweeps over the current working set.
    ///
    /// An initially optimal fit takes zero sweeps. Reaching the limit returns
    /// a finite fit with [`Termination::IterationLimit`], not convergence.
    pub fn max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Precompute dense column cross-products and reuse them across a path.
    ///
    /// See [`CoordinateDescent::precompute_gram`] for storage and eligibility.
    pub fn precompute_gram(mut self, enabled: bool) -> Self {
        self.precompute_gram = Some(enabled);
        self
    }

    /// Enable automatic working sets, or disable heuristic restrictions.
    /// The last working-set setter wins.
    pub fn working_sets(mut self, enabled: bool) -> Self {
        self.working_set_policy = WorkingSetPolicy::enabled(enabled);
        self
    }

    /// Select the working-set policy for single fits and paths.
    pub fn working_set_policy(mut self, policy: WorkingSetPolicy) -> Self {
        self.working_set_policy = policy;
        self
    }

    /// Fit against raw training columns and a response slice.
    ///
    /// Zero-feature designs are supported. Zero-norm normalized columns stay
    /// at zero. The fitted result owns its parameters and does not borrow `x`.
    ///
    /// # Errors
    /// Returns [`LassoError::InvalidInput`] for invalid dimensions, empty
    /// observations, nonfinite inputs, or invalid options. A preprocessing
    /// failure retains its backend source in [`LassoError::Backend`]. Finite
    /// inputs whose arithmetic produces nonfinite values return
    /// [`LassoError::NumericalFailure`]. Iteration limits return a fit instead.
    pub fn fit<M>(&self, x: &M, y: &[f64]) -> Result<LassoFit, LassoError<M::Error>>
    where
        M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
    {
        self.problem(x, y).fit_with(&self.solver())
    }

    /// Fit explicit strengths in caller order with warm starts and reused storage.
    /// The builder's single-fit lambda is replaced by these values. Defaults
    /// resolve the stopping criterion separately for each point.
    ///
    /// # Errors
    /// Returns validation or fitting errors without a partial path.
    pub fn fit_path<M>(
        &self,
        x: &M,
        y: &[f64],
        lambdas: &[f64],
    ) -> Result<crate::PathFit<LassoFit, L1>, LassoError<M::Error>>
    where
        M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
    {
        Ok(self
            .problem(x, y)
            .fit_path_with(
                &self.solver(),
                lambdas.iter().map(|&v| L1::new(v)).collect(),
            )?
            .with_lambdas(lambdas.to_vec()))
    }

    /// Generate and fit a decreasing regularization path with one preparation.
    ///
    /// # Errors
    /// Returns invalid sequence options, input failures, or numerical errors.
    pub fn fit_regularization_path<M>(
        &self,
        x: &M,
        y: &[f64],
        options: &crate::PathOptions,
    ) -> Result<crate::PathFit<LassoFit, L1>, LassoError<M::Error>>
    where
        M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
    {
        self.problem(x, y)
            .fit_regularization_path_with(&self.solver(), options)
    }

    /// Calculate the smallest lambda with optimal zero optimization coefficients.
    /// Uses the builder's intercept and normalization settings.
    ///
    /// # Errors
    /// Returns validation, preprocessing, or arithmetic failures.
    pub fn lambda_max<M>(&self, x: &M, y: &[f64]) -> Result<f64, LassoError<M::Error>>
    where
        M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
    {
        match self.problem(x, y).maximum_penalty_with(&self.solver())? {
            crate::PenaltyMaximum::Finite(value) => Ok(value),
            crate::PenaltyMaximum::Unbounded => unreachable!("L1 has a finite threshold"),
        }
    }

    /// Cross-validate explicit lambda candidates in caller preference order.
    ///
    /// Each fold reuses coordinate-descent storage across its entire path.
    /// The result retains fold paths and a fresh full-data path after selection.
    ///
    /// # Errors
    /// Reject invalid folds, empty candidates, supplied preprocessing vectors,
    /// and failed or nonconverged fits, with fold context when available.
    pub fn cross_validate_path<M>(
        &self,
        x: &M,
        y: &[f64],
        lambdas: &[f64],
        cv: &crate::CrossValidation,
    ) -> Result<crate::CrossValidationFit<LassoFit, L1>, crate::CrossValidationError<M::Error>>
    where
        M: crate::RowSubset + ?Sized,
    {
        self.problem(x, y)
            .with_refit_gram()
            .cross_validate_path_with(
                &self.solver(),
                lambdas.iter().copied().map(L1::new).collect(),
                cv,
            )
    }

    /// Cross-validate automatic paths using training-fold anchors and preprocessing.
    ///
    /// Paths share relative strengths, and every fold fits the entire sequence.
    /// The selected fraction is refitted with the full-data anchor and preprocessing.
    ///
    /// # Errors
    /// Reject invalid options or folds, supplied preprocessing vectors, and any
    /// failed or nonconverged fit. Errors identify the fold when available.
    pub fn cross_validate_regularization_path<M>(
        &self,
        x: &M,
        y: &[f64],
        options: &crate::PathOptions,
        cv: &crate::CrossValidation,
    ) -> Result<crate::CrossValidationFit<LassoFit, L1>, crate::CrossValidationError<M::Error>>
    where
        M: crate::RowSubset + ?Sized,
    {
        self.problem(x, y)
            .with_refit_gram()
            .cross_validate_regularization_path_with(&self.solver(), options, cv)
    }

    /// Cross-validate explicit lambda candidates across folds on the active Rayon pool.
    ///
    /// Available with the `parallel` Cargo feature. Each fold fits its path in
    /// caller preference order. Use `rayon::ThreadPool::install` to set the
    /// worker budget.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::cross_validate_path`]. If multiple
    /// folds fail, returns the error from the lowest-numbered fold.
    #[cfg(feature = "parallel")]
    pub fn cross_validate_path_parallel<M>(
        &self,
        x: &M,
        y: &[f64],
        lambdas: &[f64],
        cv: &crate::CrossValidation,
    ) -> Result<crate::CrossValidationFit<LassoFit, L1>, crate::CrossValidationError<M::Error>>
    where
        M: crate::RowSubset + Sync + ?Sized,
        M::Error: Send,
    {
        self.problem(x, y)
            .with_refit_gram()
            .cross_validate_path_parallel_with(
                &self.solver(),
                lambdas.iter().copied().map(L1::new).collect(),
                cv,
            )
    }

    /// Cross-validate automatic regularization paths across folds on the active Rayon pool.
    ///
    /// Available with the `parallel` Cargo feature. Each fold fits its own
    /// preprocessing and anchor. Use `rayon::ThreadPool::install` to set the
    /// worker budget.
    ///
    /// # Errors
    /// Returns the same errors as [`Self::cross_validate_regularization_path`].
    /// If multiple folds fail, returns the error from the lowest-numbered fold.
    #[cfg(feature = "parallel")]
    pub fn cross_validate_regularization_path_parallel<M>(
        &self,
        x: &M,
        y: &[f64],
        options: &crate::PathOptions,
        cv: &crate::CrossValidation,
    ) -> Result<crate::CrossValidationFit<LassoFit, L1>, crate::CrossValidationError<M::Error>>
    where
        M: crate::RowSubset + Sync + ?Sized,
        M::Error: Send,
    {
        self.problem(x, y)
            .with_refit_gram()
            .cross_validate_regularization_path_parallel_with(&self.solver(), options, cv)
    }

    /// Fit explicit lambda values in caller order with the interval pool.
    ///
    /// Available with the `parallel` Cargo feature. Use
    /// `rayon::ThreadPool::install` to set the worker budget.
    ///
    /// # Errors
    /// Returns invalid options, input failures, or numerical errors without a partial path.
    #[cfg(feature = "parallel")]
    pub fn fit_path_parallel<M>(
        &self,
        x: &M,
        y: &[f64],
        lambdas: &[f64],
        parallel: &crate::ParallelPathOptions,
    ) -> Result<crate::PathFit<LassoFit, L1>, LassoError<M::Error>>
    where
        M: RawColumns<f64> + ColumnStats<f64> + Sync + ?Sized,
    {
        Ok(self
            .problem(x, y)
            .fit_path_parallel_with(
                &self.solver(),
                lambdas.iter().copied().map(L1::new).collect(),
                parallel,
            )?
            .with_lambdas(lambdas.to_vec()))
    }

    /// Generate and fit a decreasing lasso path with the interval pool.
    ///
    /// Available with the `parallel` Cargo feature. Early stopping follows
    /// `options` in strength order.
    ///
    /// # Errors
    /// Returns invalid options, input failures, or numerical errors without a partial path.
    #[cfg(feature = "parallel")]
    pub fn fit_regularization_path_parallel<M>(
        &self,
        x: &M,
        y: &[f64],
        options: &crate::PathOptions,
        parallel: &crate::ParallelPathOptions,
    ) -> Result<crate::PathFit<LassoFit, L1>, LassoError<M::Error>>
    where
        M: RawColumns<f64> + ColumnStats<f64> + Sync + ?Sized,
    {
        self.problem(x, y)
            .fit_regularization_path_parallel_with(&self.solver(), options, parallel)
    }

    /// Cross-validate explicit lambda candidates with fold and interval parallelism.
    ///
    /// Available with the `parallel` Cargo feature. The active Rayon pool gives
    /// each active fold a worker, with spare workers shared across paths.
    ///
    /// # Errors
    /// Returns the same errors as fold-parallel cross-validation, plus invalid interval options.
    #[cfg(feature = "parallel")]
    pub fn cross_validate_path_with_parallel_paths<M>(
        &self,
        x: &M,
        y: &[f64],
        lambdas: &[f64],
        cv: &crate::CrossValidation,
        parallel: &crate::ParallelPathOptions,
    ) -> Result<crate::CrossValidationFit<LassoFit, L1>, crate::CrossValidationError<M::Error>>
    where
        M: crate::RowSubset + Sync + ?Sized,
        M::Subset: Sync,
        M::Error: Send,
    {
        self.problem(x, y)
            .with_refit_gram()
            .cross_validate_path_with_parallel_paths(
                &self.solver(),
                lambdas.iter().copied().map(L1::new).collect(),
                cv,
                parallel,
            )
    }

    /// Cross-validate automatic paths with fold and interval parallelism.
    ///
    /// Available with the `parallel` Cargo feature. The active Rayon pool gives
    /// each active fold a worker, with spare workers shared across paths.
    ///
    /// # Errors
    /// Returns the same errors as fold-parallel cross-validation, plus invalid interval options.
    #[cfg(feature = "parallel")]
    pub fn cross_validate_regularization_path_with_parallel_paths<M>(
        &self,
        x: &M,
        y: &[f64],
        options: &crate::PathOptions,
        cv: &crate::CrossValidation,
        parallel: &crate::ParallelPathOptions,
    ) -> Result<crate::CrossValidationFit<LassoFit, L1>, crate::CrossValidationError<M::Error>>
    where
        M: crate::RowSubset + Sync + ?Sized,
        M::Subset: Sync,
        M::Error: Send,
    {
        self.problem(x, y)
            .with_refit_gram()
            .cross_validate_regularization_path_with_parallel_paths(
                &self.solver(),
                options,
                cv,
                parallel,
            )
    }

    fn solver(&self) -> CoordinateDescent {
        let mut solver = CoordinateDescent::new()
            .max_iterations(self.max_iterations)
            .working_set_policy(self.working_set_policy);
        if let Some(enabled) = self.precompute_gram {
            solver = solver.precompute_gram(enabled);
        }
        if let Some(criterion) = self.stopping_criterion {
            solver = solver.terminate_on(criterion);
        }
        solver
    }

    fn problem<'a, M: ?Sized>(
        &self,
        x: &'a M,
        y: &'a [f64],
    ) -> PenalizedProblem<&'a M, Gaussian<'a>, L1> {
        let mut problem = PenalizedProblem::new(
            x,
            Gaussian::new(y).fit_intercept(self.fit_intercept),
            L1::new(self.lambda),
        )
        .normalize(self.normalization);
        if let Some(centers) = &self.supplied_centers {
            problem = problem.with_centers(centers.clone());
        }
        if let Some(scales) = &self.supplied_scales {
            problem = problem.with_scales(scales.clone());
        }
        problem
    }
}
