//! Composition and validated preparation of training problems.

mod default_solver;
mod penalized;
pub mod runtime;
pub use default_solver::{DefaultPathSolver, DefaultSolverFor};
pub use penalized::PenalizedProblem;
pub use runtime::{
    MatrixDesign, RuntimeDesign, RuntimeMultivariateProblem, RuntimePathPenalty,
    RuntimePathProblem, RuntimeProblem,
};

use crate::error::{finite, invalid};
use crate::solver::gram::GramKernel;
use crate::solver::{ObservedSolver, Solver, SolverObserver, coordinate};
use crate::{
    LassoError, LassoFit, Normalization, PathFit, PathPenalty, PathRequest, PenaltyMaximum,
    Preprocessing, RegularizationPathSolver,
};
pub use crate::{datafit::Gaussian, penalty::L1, solver::CoordinateDescent};
use lazymatrix::{
    ColumnNormalizationFitError, ColumnNormalizationOverrides, ColumnStats, LazyMatrix, RawColumn,
    RawColumns,
};

/// A typed design and datafit with training normalization settings.
/// Supply the penalty or path request when fitting.
///
/// [`CoordinateDescent`] supports a borrowed [`RawColumns`] design with
/// [`Gaussian`] and [`L1`], returning [`LassoFit`]. [`crate::ProximalGradient`]
/// uses native forward and transposed products with [`crate::SmoothDatafit`]
/// and a complete [`crate::ProximalPenalty`], returning [`crate::ProximalFit`].
/// Both results retain original-scale parameters and training normalization.
/// [`crate::Irls`] uses column access with [`crate::DiagonalHessianDatafit`] and
/// [`crate::CoordinatePenalty`], returning [`crate::IrlsFit`] with full KKT checks.
/// [`crate::HybridCoordinateDescent`] fits Gaussian [`crate::ClusteredLasso`],
/// [`crate::ChainFusedLasso`], [`crate::GraphFusedLasso`],
/// [`crate::GroupLinf`], [`crate::HypergraphTotalVariation`], and [`crate::Slope`]
/// with dense aggregates,
/// returning [`crate::HybridFit`] with full PG mapping checks.
/// [`crate::MultivariateGaussian`] with [`crate::AxisPenalty`] uses the same
/// proximal iteration and returns [`crate::MultivariateFit`]. Its coefficient
/// feature and response dimensions and penalty axis are explicit.
///
/// ```
/// # #[cfg(feature = "faer_v0_24")] {
/// use faer::Mat;
/// use shrinkage::{CoordinateDescent, Gaussian, L1, Normalization, Problem};
///
/// let x = Mat::from_fn(3, 1, |i, _| i as f64);
/// let y = [1.0, 3.0, 5.0];
/// let problem = Problem::new(&x, Gaussian::new(&y)).normalize(Normalization::Standardize);
/// let fit = problem.fit(&L1::new(0.1))?;
/// let tighter = problem.with_solver(&CoordinateDescent::new().tolerance(1e-8))
///     .fit(&L1::new(0.1))?;
/// let predictions = fit.predict(&x)?;
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct Problem<X, D> {
    design: X,
    datafit: D,
    normalization: Normalization,
    supplied_centers: Option<Vec<f64>>,
    supplied_scales: Option<Vec<f64>>,
    gram_kernel: Option<GramKernel<X>>,
}

impl<X, D> Problem<X, D> {
    /// Compose a design and predictor datafit.
    pub fn new(design: X, datafit: D) -> Self {
        Self {
            design,
            datafit,
            normalization: Normalization::Auto,
            supplied_centers: None,
            supplied_scales: None,
            gram_kernel: None,
        }
    }

    /// Borrow the design component.
    pub fn design(&self) -> &X {
        &self.design
    }

    /// Borrow the predictor datafit.
    pub fn datafit(&self) -> &D {
        &self.datafit
    }

    /// Selected training normalization policy.
    pub fn normalization(&self) -> Normalization {
        self.normalization
    }

    /// Explicit training centers, if supplied.
    pub fn centers(&self) -> Option<&[f64]> {
        self.supplied_centers.as_deref()
    }

    /// Explicit training scales, if supplied.
    pub fn scales(&self) -> Option<&[f64]> {
        self.supplied_scales.as_deref()
    }

    /// Select lazy training-column normalization.
    pub fn normalize(mut self, normalization: Normalization) -> Self {
        self.normalization = normalization;
        self
    }

    /// Use the backend's weighted Gram kernel when precomputing a large dense Gram matrix.
    ///
    /// The solver still decides whether to precompute the Gram matrix. Designs can
    /// use this method when they implement LazyMatrix's normalized Gram capability.
    #[must_use]
    pub fn with_native_gram(self) -> Self
    where
        X: lazymatrix::WeightedGramKernel<f64>,
    {
        self.with_gram_kernel(GramKernel::native())
    }

    pub(crate) fn with_gram_kernel(mut self, kernel: GramKernel<X>) -> Self {
        self.gram_kernel = Some(kernel);
        self
    }

    /// Supply centers in training-column order, checked when fitting.
    pub fn with_centers(mut self, centers: Vec<f64>) -> Self {
        self.supplied_centers = Some(centers);
        self
    }

    /// Supply positive scales in training-column order, checked when fitting.
    pub fn with_scales(mut self, scales: Vec<f64>) -> Self {
        self.supplied_scales = Some(scales);
        self
    }

    /// Bind an explicit solver for one or more fits.
    pub fn with_solver<'a, S>(&'a self, solver: &'a S) -> ConfiguredProblem<'a, X, D, S> {
        ConfiguredProblem {
            problem: self,
            solver,
        }
    }

    /// Bind a penalty to the problem for APIs that take a complete objective.
    pub fn with_penalty<P>(self, penalty: P) -> PenalizedProblem<X, D, P> {
        PenalizedProblem {
            problem: self,
            penalty,
        }
    }

    /// Fit one model using the default solver for the datafit and penalty.
    ///
    /// # Errors
    /// Returns validation, numerical, or backend failures.
    pub fn fit<P, S>(&self, penalty: &P) -> Result<S::Fit, S::Error>
    where
        D: DefaultSolverFor<P, Solver = S>,
        S: Default + Solver<Self, P>,
    {
        self.with_solver(&S::default()).fit(penalty)
    }

    /// Fit explicit or automatic candidates using their default solver.
    ///
    /// # Errors
    /// Returns validation, numerical, or backend failures without a partial path.
    pub fn fit_path<R, S>(&self, request: R) -> Result<PathFit<R::Fit, R::Penalty>, R::Error>
    where
        R: DefaultPathSolver<Self, Solver = S> + PathRequest<Self, S>,
        S: Default,
    {
        self.with_solver(&S::default()).fit_path(request)
    }

    /// Calculate the zero-coefficient threshold using the default solver.
    ///
    /// # Errors
    /// Forwards null-model, component, and backend validation failures.
    pub fn maximum_penalty<P, S>(&self, template: &P) -> Result<PenaltyMaximum, S::Error>
    where
        P: PathPenalty,
        D: DefaultSolverFor<P::AtStrength, Solver = S>,
        S: Default + RegularizationPathSolver<Self, P>,
    {
        self.with_solver(&S::default()).maximum_penalty(template)
    }
}

/// A problem with an explicitly selected solver.
#[derive(Debug)]
pub struct ConfiguredProblem<'a, X, D, S> {
    pub(crate) problem: &'a Problem<X, D>,
    pub(crate) solver: &'a S,
}

impl<X, D, S> ConfiguredProblem<'_, X, D, S> {
    /// Fit one model with this solver.
    ///
    /// # Errors
    /// Returns validation, numerical, or backend failures.
    pub fn fit<P>(&self, penalty: &P) -> Result<S::Fit, S::Error>
    where
        S: Solver<Problem<X, D>, P>,
    {
        self.solver.solve(self.problem, penalty)
    }

    /// Fit one model while observing accepted optimization states.
    ///
    /// # Errors
    /// Returns the same validation, numerical, and backend errors as fitting.
    pub fn fit_observed<P, O>(&self, penalty: &P, observer: &mut O) -> Result<S::Fit, S::Error>
    where
        S: ObservedSolver<Problem<X, D>, P>,
        O: SolverObserver + ?Sized,
    {
        self.solver
            .solve_with_observer(self.problem, penalty, observer)
    }

    /// Fit from an explicit optimization-scale point while observing updates.
    ///
    /// # Errors
    /// Forwards fitting errors and rejects invalid initial parameters.
    pub fn fit_from_with_observer<P, O>(
        &self,
        penalty: &P,
        initial: crate::InitialPoint<'_>,
        observer: &mut O,
    ) -> Result<S::Fit, S::Error>
    where
        S: ObservedSolver<Problem<X, D>, P>,
        O: SolverObserver + ?Sized,
    {
        self.solver
            .solve_from_with_observer(self.problem, penalty, Some(initial), observer)
    }

    /// Fit explicit or automatic candidates with this solver.
    ///
    /// # Errors
    /// Returns validation, numerical, or backend failures without a partial path.
    pub fn fit_path<R>(&self, request: R) -> Result<PathFit<R::Fit, R::Penalty>, R::Error>
    where
        R: PathRequest<Problem<X, D>, S>,
    {
        request.fit_path(self.problem, self.solver)
    }

    /// Calculate the zero-coefficient threshold on the optimization scale.
    ///
    /// # Errors
    /// Forwards null-model, component, and backend validation failures.
    pub fn maximum_penalty<P>(&self, template: &P) -> Result<PenaltyMaximum, S::Error>
    where
        S: RegularizationPathSolver<Problem<X, D>, P>,
    {
        self.solver.maximum_penalty(self.problem, template)
    }
}

impl<M> Solver<Problem<&M, Gaussian<'_>>, L1> for CoordinateDescent
where
    M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
{
    type Fit = LassoFit;
    type Error = LassoError<M::Error>;

    fn solve(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        penalty: &L1,
    ) -> Result<Self::Fit, Self::Error> {
        penalty.validate()?;
        self.validate(self.criterion(*penalty))?;
        let datafit = *problem.datafit();
        datafit.validate(problem.design.nrows())?;
        let prepared = problem.prepare(datafit.fit_intercept)?;
        let solution = coordinate::solve(
            &prepared.matrix,
            prepared.gram_kernel,
            datafit,
            *penalty,
            self,
        )?;
        LassoFit::from_solution(solution, prepared.into_preprocessing())
    }
}

impl<M> ObservedSolver<Problem<&M, Gaussian<'_>>, L1> for CoordinateDescent
where
    M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
{
    fn solve_from_with_observer<O: SolverObserver + ?Sized>(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        penalty: &L1,
        initial: Option<crate::InitialPoint<'_>>,
        observer: &mut O,
    ) -> Result<Self::Fit, Self::Error> {
        penalty.validate()?;
        self.validate(self.criterion(*penalty))?;
        let datafit = *problem.datafit();
        datafit.validate(problem.design.nrows())?;
        let prepared = problem.prepare(datafit.fit_intercept)?;
        if let Some(initial) = initial {
            initial.validate(prepared.matrix.ncols(), datafit.fit_intercept)?;
        }
        let solution = coordinate::solve_observed(
            &prepared.matrix,
            prepared.gram_kernel,
            datafit,
            *penalty,
            self,
            initial,
            observer,
        )?;
        LassoFit::from_solution(solution, prepared.into_preprocessing())
    }
}

impl<'a, M, D> Problem<&'a M, D>
where
    M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
{
    pub(crate) fn prepare(
        &self,
        fit_intercept: bool,
    ) -> Result<Prepared<&'a M>, LassoError<M::Error>> {
        let x = self.design;
        if x.nrows() == 0 {
            return Err(invalid("training data must have at least one observation"));
        }
        validate_matrix(x)?;
        self.prepare_normalization(fit_intercept)
    }
}

impl<'a, M, D> Problem<&'a M, D>
where
    M: lazymatrix::MatrixShape + ColumnStats<f64> + ?Sized,
{
    pub(crate) fn prepare_normalization(
        &self,
        fit_intercept: bool,
    ) -> Result<Prepared<&'a M>, LassoError<M::Error>> {
        let mut prepared = prepare_normalization(
            self.design,
            self.normalization,
            self.centers(),
            self.scales(),
            fit_intercept,
        )?;
        prepared.gram_kernel = self.gram_kernel;
        Ok(prepared)
    }
}

pub(crate) fn prepare_normalization<'a, M>(
    x: &'a M,
    normalization: Normalization,
    supplied_centers: Option<&[f64]>,
    supplied_scales: Option<&[f64]>,
    fit_intercept: bool,
) -> Result<Prepared<&'a M>, LassoError<M::Error>>
where
    M: lazymatrix::MatrixShape + ColumnStats<f64> + ?Sized,
{
    if x.nrows() == 0 {
        return Err(invalid("training data must have at least one observation"));
    }
    let spec = normalization.specification(fit_intercept);
    validate_supplied(supplied_centers, x.ncols(), false)?;
    validate_supplied(supplied_scales, x.ncols(), true)?;
    let params = spec
        .fit_with_overrides(
            x,
            ColumnNormalizationOverrides {
                centers: supplied_centers,
                scales: supplied_scales,
            },
        )
        .map_err(|error| match error {
            ColumnNormalizationFitError::Backend(source) => LassoError::Backend {
                operation: "computing training normalization statistics",
                source,
            },
            ColumnNormalizationFitError::InvalidStatistics {
                expected_centers,
                actual_centers,
                ..
            } => {
                let statistic = if expected_centers != actual_centers {
                    "column centers"
                } else {
                    "column scales"
                };
                invalid(format!("matrix backend returned unexpected {statistic}"))
            }
            error => invalid(error.to_string()),
        })?;
    for (values, operation) in [
        (params.centers(), "column centers"),
        (params.scales(), "column scales"),
    ] {
        for &value in values.into_iter().flatten() {
            finite(value, operation, 0)?;
        }
    }
    if params
        .scales()
        .is_some_and(|scales| scales.iter().any(|&scale| scale < 0.0))
    {
        return Err(invalid(
            "matrix backend returned a negative normalization scale",
        ));
    }
    Ok(Prepared {
        matrix: params.apply(x),
        gram_kernel: None,
        spec,
        supplied_centers: supplied_centers.is_some(),
        supplied_scales: supplied_scales.is_some(),
    })
}

pub(crate) struct Prepared<M> {
    pub matrix: LazyMatrix<M>,
    pub(crate) gram_kernel: Option<GramKernel<M>>,
    spec: lazymatrix::ColumnNormalization,
    supplied_centers: bool,
    supplied_scales: bool,
}

impl<M: lazymatrix::MatrixShape> Prepared<M> {
    #[cfg(feature = "experimental-block-reader")]
    pub(crate) fn map_data<N: lazymatrix::MatrixShape>(
        self,
        transform: impl FnOnce(M) -> N,
    ) -> Prepared<N> {
        let (matrix, params) = self.matrix.into_parts();
        Prepared {
            matrix: LazyMatrix::from_parts(transform(matrix), params),
            gram_kernel: None,
            spec: self.spec,
            supplied_centers: self.supplied_centers,
            supplied_scales: self.supplied_scales,
        }
    }

    pub fn into_preprocessing(self) -> Preprocessing {
        let (_, params) = self.matrix.into_parts();
        let (_, centers, scales) = params.into_parts();
        Preprocessing {
            spec: self.spec,
            centers,
            scales,
            supplied_centers: self.supplied_centers,
            supplied_scales: self.supplied_scales,
        }
    }
}

pub(crate) fn validate_matrix<M: RawColumns<f64> + ?Sized, E>(x: &M) -> Result<(), LassoError<E>> {
    for j in 0..x.ncols() {
        let column = x.raw_column(j);
        if column.len() != x.nrows() || column.stored_len() > x.nrows() {
            return Err(invalid(format!(
                "matrix backend returned invalid dimensions for column {j}"
            )));
        }
        let mut valid = true;
        column.for_each_stored(|i, value| {
            valid &= i < x.nrows() && value.is_finite();
        });
        if !valid {
            // Keep error-location tracking out of the valid-input reduction so
            // dense backends can vectorize their finite-value checks.
            let mut invalid_row = None;
            column.for_each_stored(|i, value| {
                if (i >= x.nrows() || !value.is_finite()) && invalid_row.is_none() {
                    invalid_row = Some(i);
                }
            });
            let i = invalid_row.unwrap();
            return Err(invalid(format!(
                "invalid matrix entry at row {i}, column {j}: expected an in-bounds, finite value"
            )));
        }
    }
    Ok(())
}

fn validate_supplied<E>(
    values: Option<&[f64]>,
    ncols: usize,
    scales: bool,
) -> Result<(), LassoError<E>> {
    if let Some(values) = values {
        let name = if scales { "scales" } else { "centers" };
        if values.len() != ncols {
            return Err(invalid(format!(
                "supplied {name} length {} does not match {ncols} columns",
                values.len()
            )));
        }
        for (j, &value) in values.iter().enumerate() {
            if !value.is_finite() || (scales && value <= 0.0) {
                return Err(invalid(format!("invalid supplied {name} at column {j}")));
            }
        }
    }
    Ok(())
}
