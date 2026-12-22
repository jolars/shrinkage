//! Bound objectives for callers that retain one complete penalty.

use super::Problem;
use crate::{
    Normalization, ObservedSolver, PathFit, PathOptions, PathSolver, PenaltyMaximum,
    RegularizationPathSolver, Solver, SolverObserver,
};

/// A problem paired with an owned penalty, for APIs that reuse a complete objective.
#[derive(Clone, Debug)]
pub struct PenalizedProblem<X, D, P> {
    pub(super) problem: Problem<X, D>,
    pub(super) penalty: P,
}

impl<X, D, P> std::ops::Deref for PenalizedProblem<X, D, P> {
    type Target = Problem<X, D>;

    fn deref(&self) -> &Self::Target {
        &self.problem
    }
}

impl<M: crate::RowSubset + ?Sized, D, P> PenalizedProblem<&M, D, P> {
    pub(crate) fn with_refit_gram(self) -> Self {
        if self.design().ncols() < crate::cross_validation::MIN_GRAM_COLUMNS {
            return self;
        }
        self.problem
            .with_gram_kernel(crate::solver::gram::GramKernel::for_refit())
            .with_penalty(self.penalty)
    }
}

impl<X, D, P> PenalizedProblem<X, D, P> {
    /// Compose a design, datafit, and complete objective penalty.
    pub fn new(design: X, datafit: D, penalty: P) -> Self {
        Problem::new(design, datafit).with_penalty(penalty)
    }

    /// Borrow the complete penalty.
    pub fn penalty(&self) -> &P {
        &self.penalty
    }

    /// Select lazy training-column normalization.
    pub fn normalize(self, normalization: Normalization) -> Self {
        self.problem
            .normalize(normalization)
            .with_penalty(self.penalty)
    }

    /// Use the backend's weighted Gram kernel when the solver precomputes a large dense Gram matrix.
    #[must_use]
    pub fn with_native_gram(self) -> Self
    where
        X: lazymatrix::WeightedGramKernel<f64>,
    {
        self.problem.with_native_gram().with_penalty(self.penalty)
    }

    /// Supply centers in training-column order, checked when fitting.
    pub fn with_centers(self, centers: Vec<f64>) -> Self {
        self.problem
            .with_centers(centers)
            .with_penalty(self.penalty)
    }

    /// Supply positive scales in training-column order, checked when fitting.
    pub fn with_scales(self, scales: Vec<f64>) -> Self {
        self.problem.with_scales(scales).with_penalty(self.penalty)
    }

    /// Fit this objective with the supplied solver.
    ///
    /// # Errors
    /// Returns validation, numerical, or backend failures.
    pub fn fit_with<S: Solver<Problem<X, D>, P>>(&self, solver: &S) -> Result<S::Fit, S::Error> {
        self.with_solver(solver).fit(&self.penalty)
    }

    /// Fit this objective while observing accepted optimization states.
    ///
    /// # Errors
    /// Returns the same validation, numerical, and backend failures as fitting.
    pub fn fit_with_observer<S: ObservedSolver<Problem<X, D>, P>, O: SolverObserver + ?Sized>(
        &self,
        solver: &S,
        observer: &mut O,
    ) -> Result<S::Fit, S::Error> {
        self.with_solver(solver)
            .fit_observed(&self.penalty, observer)
    }

    /// Fit this objective from an explicit optimization-scale initial point.
    ///
    /// # Errors
    /// Forwards fitting errors and rejects invalid initial parameters.
    pub fn fit_from_with_observer<
        S: ObservedSolver<Problem<X, D>, P>,
        O: SolverObserver + ?Sized,
    >(
        &self,
        solver: &S,
        initial: crate::InitialPoint<'_>,
        observer: &mut O,
    ) -> Result<S::Fit, S::Error> {
        self.with_solver(solver)
            .fit_from_with_observer(&self.penalty, initial, observer)
    }

    /// Fit explicit penalties in caller order with the supplied solver.
    ///
    /// # Errors
    /// Forwards fitting errors without a partial path.
    pub fn fit_path_with<S: PathSolver<Problem<X, D>, Q>, Q>(
        &self,
        solver: &S,
        penalties: Vec<Q>,
    ) -> Result<PathFit<S::Fit, Q>, S::Error> {
        self.with_solver(solver)
            .fit_path(crate::Explicit::new(penalties))
    }

    /// Generate and fit a path using this objective's penalty as a template.
    ///
    /// # Errors
    /// Forwards invalid options, undefined null models, and fitting errors.
    pub fn fit_regularization_path_with<S: RegularizationPathSolver<Problem<X, D>, P>>(
        &self,
        solver: &S,
        options: &PathOptions,
    ) -> Result<PathFit<S::Fit, S::Penalty>, S::Error> {
        solver.solve_regularization_path(&self.problem, &self.penalty, options)
    }

    /// Calculate the zero-coefficient threshold on the optimization scale.
    ///
    /// # Errors
    /// Forwards null-model, component, and backend validation failures.
    pub fn maximum_penalty_with<S: RegularizationPathSolver<Problem<X, D>, P>>(
        &self,
        solver: &S,
    ) -> Result<PenaltyMaximum, S::Error> {
        self.with_solver(solver).maximum_penalty(&self.penalty)
    }
}
