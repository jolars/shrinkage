//! Backtracking proximal gradient over concrete or object-safe design oracles.

mod design;
mod multivariate;
pub(crate) use design::NativeDesign;
pub use design::{ProximalDesign, SelectedColumns};

use super::observer::{NoObserver, notify};
use super::point::{self, Check, CheckContext, Kernel, Limits};
use super::strong::StrongSet;
use super::working_set::{WorkingSetPolicy, Workspace as WorkingSet};
use super::{ObservedSolver, SolverObserver, StepKind, WorkingSetDiagnostics, gap_unavailable};

use lazymatrix::{
    ColumnStats, DotSlice, ElemDivAssign, MatTransposeVecInto, MatVecInto, RawColumns,
    ScaledSubSlice, SubScalarAssign, SumEntries, VectorOwned, VectorView, VectorViewMut,
};

use crate::error::{finite, invalid, unsupported};
use crate::path::{PathPoint, fit_explicit};
use crate::{
    FitError, Problem, ProximalFit, ProximalPenalty, SmoothDatafit, Solver, StoppingCriterion,
    Termination,
};

const CHECK_INTERVAL: usize = 10;

pub(super) fn screened_prox<P: ProximalPenalty + ?Sized>(
    penalty: &P,
    input: &[f64],
    zeroed: &[bool],
    step: f64,
    output: &mut [f64],
) -> Result<(), FitError> {
    if !zeroed.is_empty() {
        if let Some(capability) = penalty.fixed_zero() {
            return capability.prox_zeroed(input, zeroed, step, output);
        }
    }
    penalty.prox(input, step, output)
}

/// Owned CPU storage for a backend's product vectors.
///
/// Matrix products and normalization remain in LazyMatrix. This capability
/// supplies reusable buffers and bridges native vectors to the slice-based
/// predictor and proximal capabilities. It does not represent device storage.
///
/// LazyMatrix vectors with `VectorOwned<Owned = Self>`, mutable indexed access,
/// and the normalization operations below implement this trait automatically.
/// Indexed access may be strided; it does not require contiguous storage.
pub trait ProximalVector:
    Clone
    + ElemDivAssign<f64>
    + DotSlice<f64>
    + SubScalarAssign<f64>
    + SumEntries<f64>
    + ScaledSubSlice<f64>
{
    /// Allocate a zero vector of the requested length.
    fn zeros(length: usize) -> Self;
    /// Read an entry in constant time.
    fn get(&self, index: usize) -> f64;
    /// Write an entry in constant time.
    fn set(&mut self, index: usize, value: f64);
}

impl<V> ProximalVector for V
where
    V: Clone
        + VectorOwned<f64, Owned = V>
        + VectorViewMut<f64>
        + ElemDivAssign<f64>
        + DotSlice<f64>
        + SubScalarAssign<f64>
        + SumEntries<f64>
        + ScaledSubSlice<f64>,
{
    fn zeros(length: usize) -> Self {
        V::owned_from_fn(length, |_| 0.0)
    }
    fn get(&self, index: usize) -> f64 {
        VectorView::get(self, index)
    }
    fn set(&mut self, index: usize, value: f64) {
        VectorViewMut::set(self, index, value);
    }
}

/// Matrix products used by proximal gradient and hybrid coordinate descent.
///
/// Implement this trait once for a custom matrix to select the owned buffer
/// used for forward and transposed products. For example, a matrix that
/// implements both products on `Vec<f64>` can use `type Vector = Vec<f64>;`.
pub trait ProximalMatrix: MatVecInto<Self::Vector> + MatTransposeVecInto<Self::Vector> {
    /// Owned work vector for this matrix's products.
    type Vector: ProximalVector;
}

impl<M: ProximalMatrix + ?Sized> ProximalMatrix for &M {
    type Vector = M::Vector;
}

impl<M: ProximalMatrix + ?Sized> ProximalMatrix for &mut M {
    type Vector = M::Vector;
}

impl<M: ProximalMatrix> ProximalMatrix for lazymatrix::WithExecution<M> {
    type Vector = M::Vector;
}

impl<M: lazymatrix::IndexedRowSource<f64>> ProximalMatrix for lazymatrix::IndexedRows<'_, M> {
    type Vector = Vec<f64>;
}

#[cfg(feature = "faer_v0_24")]
mod faer_matrices {
    use super::ProximalMatrix;
    use faer::{
        Col, Mat, MatMut, MatRef,
        sparse::{
            SparseColMat, SparseColMatMut, SparseColMatRef, SparseRowMat, SparseRowMatMut,
            SparseRowMatRef,
        },
    };

    macro_rules! native_columns {
        ($($matrix:ty),+ $(,)?) => {
            $(impl ProximalMatrix for $matrix {
                type Vector = Col<f64>;
            })+
        };
    }

    native_columns!(
        Mat<f64>, MatRef<'_, f64>, MatMut<'_, f64>,
        SparseColMat<usize, f64>, SparseColMatRef<'_, usize, f64>, SparseColMatMut<'_, usize, f64>,
        SparseRowMat<usize, f64>, SparseRowMatRef<'_, usize, f64>, SparseRowMatMut<'_, usize, f64>,
    );
}

/// Proximal gradient with backtracking for convex smooth predictor losses and
/// complete convex proximal penalties.
///
/// The matrix selects its work vector through [`ProximalMatrix`].
/// No normalized design or Gram matrix is formed. LazyMatrix centers dense
/// products before accumulation. Its generic scaled forward product still
/// clones the input when the backend does not specialize normalization.
/// [`crate::MultivariateGaussian`] with [`crate::AxisPenalty`] fits joint
/// matrix coefficients and response-specific unpenalized intercepts through
/// the same iteration, returning [`crate::MultivariateFit`].
///
/// ```
/// # #[cfg(feature = "faer_v0_24")] {
/// use faer::Mat;
/// use shrinkage::{Gaussian, Problem, ProximalGradient, Ridge};
/// let x = Mat::from_fn(3, 1, |i, _| i as f64);
/// let y = [1.0, 3.0, 5.0];
/// let fit = Problem::new(&x, Gaussian::new(&y))
///     .with_solver(&ProximalGradient::new())
///     .fit(&Ridge::new(0.1))?;
/// let predictions = fit.predict(&x)?;
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct ProximalGradient {
    criterion: StoppingCriterion,
    max_iterations: usize,
    initial_step: f64,
    max_backtracks: usize,
    screening: bool,
    working_set_policy: WorkingSetPolicy,
}

impl ProximalGradient {
    /// Use an absolute mapping tolerance of `1e-6`, 10,000 iterations, initial
    /// step one, and at most 100 step halvings per iteration.
    pub fn new() -> Self {
        Self {
            criterion: StoppingCriterion::proximal_gradient_mapping(1e-6),
            max_iterations: 10_000,
            initial_step: 1.0,
            max_backtracks: 100,
            screening: true,
            working_set_policy: WorkingSetPolicy::Auto,
        }
    }

    /// Set the absolute infinity-norm proximal-gradient mapping tolerance.
    pub fn tolerance(mut self, absolute: f64) -> Self {
        self.criterion = StoppingCriterion::proximal_gradient_mapping(absolute);
        self
    }

    /// Select proximal-gradient mapping or, for supported single-response
    /// problems, a duality gap against the complete original objective.
    pub fn terminate_on(mut self, criterion: StoppingCriterion) -> Self {
        self.criterion = criterion;
        self
    }

    /// Set the maximum number of accepted proximal updates.
    pub fn max_iterations(mut self, count: usize) -> Self {
        self.max_iterations = count;
        self
    }

    /// Set a finite positive initial step, halved until the smooth loss obeys
    /// its quadratic upper bound. Accepted steps are retained across iterations.
    pub fn initial_step(mut self, step: f64) -> Self {
        self.initial_step = step;
        self
    }

    /// Set the maximum number of step halvings for each line search.
    pub fn max_backtracks(mut self, count: usize) -> Self {
        self.max_backtracks = count;
        self
    }

    /// Enable dynamic Gap Safe zero screening when every component supports it.
    ///
    /// Enabled by default. Certificates use the original loss and penalty;
    /// unsupported compositions retain ordinary proximal-gradient fitting.
    pub fn screening(mut self, enabled: bool) -> Self {
        self.screening = enabled;
        self
    }

    /// Enable automatic working sets for supported designs and penalties.
    pub fn working_sets(self, enabled: bool) -> Self {
        self.working_set_policy(WorkingSetPolicy::enabled(enabled))
    }

    /// Select a policy for exact fixed-zero updates with selected-column products.
    pub fn working_set_policy(mut self, policy: WorkingSetPolicy) -> Self {
        self.working_set_policy = policy;
        self
    }

    /// Fit penalties in the supplied order, preparing the design once.
    ///
    /// The problem's penalty is replaced by each path entry. Native product
    /// buffers and iteration storage are reused; each point starts from the
    /// preceding optimization-scale coefficients and intercept. Each point
    /// resets its step and iteration budget. Results own independent parameters
    /// and preprocessing. An empty path returns no fits.
    ///
    /// # Errors
    /// Returns validation, component, line-search, or backend errors without
    /// returning a partial path. Iteration-limit results remain in the path and
    /// provide the next warm start.
    pub fn solve_path<M, D, Q>(
        &self,
        problem: &Problem<&M, D>,
        penalties: &[Q],
    ) -> Result<Vec<ProximalFit>, FitError<M::Error>>
    where
        M: RawColumns<f64> + ColumnStats<f64> + ProximalMatrix + ?Sized,
        D: SmoothDatafit,
        Q: ProximalPenalty,
    {
        let threshold = self.stopping_threshold(problem.datafit())?;
        if problem.datafit().n_obs() != problem.design().nrows() {
            return Err(invalid(
                "datafit observation count must match training rows",
            ));
        }
        if penalties.is_empty() {
            return Ok(Vec::new());
        }
        let prepared = problem.prepare(problem.datafit().fits_intercept())?;
        let mut design = NativeDesign::new_screenable(prepared);
        let solutions = iterate_path(&mut design, problem.datafit(), penalties, self, threshold)?;
        let preprocessing = design.into_preprocessing();
        solutions
            .into_iter()
            .map(|solution| ProximalFit::from_solution(solution, preprocessing.clone()))
            .collect()
    }

    pub(crate) fn validate<E>(&self) -> Result<f64, FitError<E>> {
        let StoppingCriterion::ProximalGradientMapping { absolute } = self.criterion else {
            return Err(unsupported(
                "ProximalGradient",
                format!(
                    "stopping criterion {:?} is unavailable for this problem",
                    self.criterion
                ),
                "select StoppingCriterion::proximal_gradient_mapping",
            ));
        };
        if !absolute.is_finite() || absolute <= 0.0 {
            return Err(invalid(
                "proximal-gradient mapping tolerance must be finite and strictly positive",
            ));
        }
        self.validate_options()?;
        Ok(absolute)
    }

    pub(crate) fn stopping_threshold<D: SmoothDatafit + ?Sized, E>(
        &self,
        datafit: &D,
    ) -> Result<f64, FitError<E>> {
        self.validate_options()?;
        self.criterion
            .proximal_threshold(datafit, "ProximalGradient")
    }

    pub(crate) fn validate_gap_penalty<P: ProximalPenalty + ?Sized, E>(
        &self,
        penalty: &P,
    ) -> Result<(), FitError<E>> {
        if self.criterion.uses_gap() && penalty.gap_safe().is_none() {
            return Err(gap_unavailable("ProximalGradient"));
        }
        Ok(())
    }

    fn validate_options<E>(&self) -> Result<(), FitError<E>> {
        self.working_set_policy.validate()?;
        if self.max_iterations == 0 {
            return Err(invalid("max_iterations must be strictly positive"));
        }
        if !self.initial_step.is_finite() || self.initial_step <= 0.0 {
            return Err(invalid("initial step must be finite and strictly positive"));
        }
        Ok(())
    }
}

impl super::DesignLayout for ProximalGradient {
    fn prefers_column_major(&self, nrows: usize, ncols: usize) -> bool {
        // Selected products visit individual features. Full products can
        // benefit from keeping contiguous rows on tall designs.
        self.screening || self.working_set_policy != WorkingSetPolicy::Disabled || nrows <= ncols
    }
}

impl Default for ProximalGradient {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) struct Solution {
    pub coefficients: Vec<f64>,
    pub intercept: f64,
    pub termination: Termination,
    pub iterations: usize,
    pub approximate_prox_steps: usize,
    pub objective: f64,
    pub stopping_criterion: StoppingCriterion,
    pub stopping_value: f64,
    pub stopping_threshold: f64,
    pub step: f64,
    pub certificate: Option<crate::DualCertificate>,
    pub screening: crate::ScreeningDiagnostics,
    pub working_set: WorkingSetDiagnostics,
}

impl<M, D, P> Solver<Problem<&M, D>, P> for ProximalGradient
where
    M: RawColumns<f64> + ColumnStats<f64> + ProximalMatrix + ?Sized,
    D: SmoothDatafit,
    P: ProximalPenalty,
{
    type Fit = ProximalFit;
    type Error = FitError<M::Error>;

    fn solve(&self, problem: &Problem<&M, D>, penalty: &P) -> Result<Self::Fit, Self::Error> {
        let threshold = self.stopping_threshold(problem.datafit())?;
        self.validate_gap_penalty(penalty)?;
        if problem.datafit().n_obs() != problem.design().nrows() {
            return Err(invalid(
                "datafit observation count must match training rows",
            ));
        }
        let prepared = problem.prepare(problem.datafit().fits_intercept())?;
        let mut design = NativeDesign::new_screenable(prepared);
        let solution = iterate(&mut design, problem.datafit(), penalty, self, threshold)?;
        ProximalFit::from_solution(solution, design.into_preprocessing())
    }
}

impl<M, D, P> ObservedSolver<Problem<&M, D>, P> for ProximalGradient
where
    M: RawColumns<f64> + ColumnStats<f64> + ProximalMatrix + ?Sized,
    D: SmoothDatafit,
    P: ProximalPenalty,
{
    fn solve_from_with_observer<O: SolverObserver + ?Sized>(
        &self,
        problem: &Problem<&M, D>,
        penalty: &P,
        initial: Option<crate::InitialPoint<'_>>,
        observer: &mut O,
    ) -> Result<Self::Fit, Self::Error> {
        let threshold = self.stopping_threshold(problem.datafit())?;
        self.validate_gap_penalty(penalty)?;
        if problem.datafit().n_obs() != problem.design().nrows() {
            return Err(invalid(
                "datafit observation count must match training rows",
            ));
        }
        let prepared = problem.prepare(problem.datafit().fits_intercept())?;
        let mut design = NativeDesign::new_screenable(prepared);
        let mut work = Workspace::new(design.nrows(), design.ncols());
        if let Some(initial) = initial {
            initial.apply(
                &mut work.coefficients,
                &mut work.intercept,
                problem.datafit().fits_intercept(),
            )?;
        }
        let solution = iterate_with_workspace_observed(
            &mut design,
            problem.datafit(),
            PathPoint::single(penalty),
            self,
            threshold,
            &mut work,
            observer,
        )?;
        ProximalFit::from_solution(solution, design.into_preprocessing())
    }
}

// Slice buffers keep scalar loops concrete even when components are erased.
// Native product buffers belong to the design adapter.
pub(crate) struct Workspace {
    pub(crate) coefficients: Vec<f64>,
    pub(crate) intercept: f64,
    pub(crate) eta: Vec<f64>,
    predictor_gradient: Vec<f64>,
    gradient: Vec<f64>,
    input: Vec<f64>,
    candidate: Vec<f64>,
    full_candidate: Vec<f64>,
    screening: crate::screening::ScreeningWorkspace,
    working: Option<WorkingSet>,
    strong: StrongSet,
}

impl Workspace {
    pub(crate) fn new(n: usize, p: usize) -> Self {
        Self {
            coefficients: vec![0.0; p],
            intercept: 0.0,
            eta: vec![0.0; n],
            predictor_gradient: vec![0.0; n],
            gradient: vec![0.0; p],
            input: vec![0.0; p],
            candidate: vec![0.0; p],
            full_candidate: Vec::new(),
            screening: crate::screening::ScreeningWorkspace::new(n, p),
            working: None,
            strong: StrongSet::default(),
        }
    }
}

pub(crate) fn iterate<O, D, P>(
    design: &mut O,
    datafit: &D,
    penalty: &P,
    options: &ProximalGradient,
    threshold: f64,
) -> Result<Solution, FitError<O::Error>>
where
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit + ?Sized,
    P: ProximalPenalty + ?Sized,
{
    iterate_observed(
        design,
        datafit,
        penalty,
        options,
        threshold,
        &mut NoObserver,
    )
}

pub(crate) fn iterate_observed<O, D, P, T>(
    design: &mut O,
    datafit: &D,
    penalty: &P,
    options: &ProximalGradient,
    threshold: f64,
    observer: &mut T,
) -> Result<Solution, FitError<O::Error>>
where
    T: SolverObserver + ?Sized,
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit + ?Sized,
    P: ProximalPenalty + ?Sized,
{
    let mut work = Workspace::new(design.nrows(), design.ncols());
    iterate_with_workspace_observed(
        design,
        datafit,
        PathPoint::single(penalty),
        options,
        threshold,
        &mut work,
        observer,
    )
}

pub(crate) fn iterate_path<O, D, P>(
    design: &mut O,
    datafit: &D,
    penalties: &[P],
    options: &ProximalGradient,
    threshold: f64,
) -> Result<Vec<Solution>, FitError<O::Error>>
where
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit + ?Sized,
    P: ProximalPenalty,
{
    let mut work = Workspace::new(design.nrows(), design.ncols());
    fit_explicit(penalties, |point| {
        let solution =
            iterate_with_workspace(design, datafit, point, options, threshold, &mut work)?;
        let termination = solution.termination;
        Ok((solution, termination))
    })
}

pub(crate) fn iterate_with_workspace<O, D, P>(
    design: &mut O,
    datafit: &D,
    path_point: PathPoint<'_, P>,
    options: &ProximalGradient,
    threshold: f64,
    work: &mut Workspace,
) -> Result<Solution, FitError<O::Error>>
where
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit + ?Sized,
    P: ProximalPenalty + ?Sized,
{
    iterate_with_workspace_observed(
        design,
        datafit,
        path_point,
        options,
        threshold,
        work,
        &mut NoObserver,
    )
}

pub(crate) fn iterate_with_workspace_observed<O, D, P, T>(
    design: &mut O,
    datafit: &D,
    path_point: PathPoint<'_, P>,
    options: &ProximalGradient,
    threshold: f64,
    work: &mut Workspace,
    observer: &mut T,
) -> Result<Solution, FitError<O::Error>>
where
    T: SolverObserver + ?Sized,
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit + ?Sized,
    P: ProximalPenalty + ?Sized,
{
    let penalty = path_point.penalty;
    if options.criterion.uses_gap() {
        options.validate_gap_penalty(penalty)?;
        if design.screening_design().is_none() {
            return Err(gap_unavailable("ProximalGradient"));
        }
    }
    let stationarity_tolerance = options.criterion.stationarity_tolerance(threshold);
    let coefficients = std::mem::take(&mut work.coefficients);
    let intercept = work.intercept;
    work.screening.reset();
    let use_working = options.working_set_policy != WorkingSetPolicy::Disabled
        && penalty.fixed_zero().is_some()
        && design.selected_columns().is_some()
        && (options.working_set_policy != WorkingSetPolicy::Auto
            || penalty.gap_safe().is_some_and(|term| term.has_sparsity())
            || penalty.strong_rule().is_some());
    let policy = if use_working {
        let working = work
            .working
            .get_or_insert_with(|| WorkingSet::new(coefficients.len()));
        working.begin(
            options.working_set_policy,
            path_point.on_path,
            &coefficients,
        );
        working.diagnostics.policy
    } else {
        WorkingSetPolicy::Disabled
    };
    work.strong.begin(&path_point, policy, &work.gradient);
    notify(observer, &coefficients, intercept, 0, StepKind::Initial);
    let mut kernel = ProximalKernel {
        design,
        datafit,
        penalty,
        options,
        work,
        observer,
        coefficients,
        intercept,
        step: options.initial_step,
        stationarity_tolerance,
        use_working,
        on_path: path_point.on_path,
        trial: None,
        eta_current: false,
        approximate_prox_steps: 0,
        full_checks: 0,
        feature_visits: 0,
        next_screening: 0,
        screening_interval: CHECK_INTERVAL,
    };
    let outcome = point::solve(
        &mut kernel,
        Limits {
            iterations: options.max_iterations,
            tolerance: threshold,
            stationarity: stationarity_tolerance,
        },
    )?;
    let approximate_prox_steps = kernel.approximate_prox_steps;
    let step = kernel.step;
    let mut working_set = if kernel.use_working {
        kernel.work.working.as_ref().unwrap().diagnostics.clone()
    } else {
        let active = kernel.work.screening.active.len();
        WorkingSetDiagnostics {
            policy: WorkingSetPolicy::Disabled,
            active_dimension: active,
            peak_active_dimension: kernel.coefficients.len(),
            feature_visits: kernel.feature_visits,
            ..Default::default()
        }
    };
    working_set.full_checks = kernel.full_checks;
    kernel.work.coefficients = kernel.coefficients;
    kernel.work.intercept = kernel.intercept;
    notify(
        observer,
        &work.coefficients,
        work.intercept,
        outcome.iteration,
        StepKind::Final(outcome.termination),
    );
    Ok(Solution {
        coefficients: work.coefficients.clone(),
        intercept: work.intercept,
        termination: outcome.termination,
        iterations: outcome.iteration,
        approximate_prox_steps,
        objective: outcome.check.diagnostics,
        stopping_criterion: options.criterion,
        stopping_value: outcome.check.value,
        stopping_threshold: threshold,
        step,
        certificate: work.screening.certificate_owned(),
        screening: work.screening.diagnostics(),
        working_set,
    })
}

#[derive(Clone, Copy)]
struct Trial {
    intercept: f64,
    mapping: f64,
    objective: f64,
    approximate: bool,
    restricted: bool,
}

struct ProximalKernel<'a, O: ?Sized, D: ?Sized, P: ?Sized, T: ?Sized> {
    design: &'a mut O,
    datafit: &'a D,
    penalty: &'a P,
    options: &'a ProximalGradient,
    work: &'a mut Workspace,
    observer: &'a mut T,
    coefficients: Vec<f64>,
    intercept: f64,
    step: f64,
    stationarity_tolerance: f64,
    use_working: bool,
    on_path: bool,
    trial: Option<Trial>,
    eta_current: bool,
    approximate_prox_steps: usize,
    full_checks: usize,
    feature_visits: usize,
    next_screening: usize,
    screening_interval: usize,
}

fn predict<O: ProximalDesign + ?Sized>(
    design: &mut O,
    screening: &crate::screening::ScreeningWorkspace,
    active: Option<&[usize]>,
    coefficients: &[f64],
    intercept: f64,
    output: &mut [f64],
    iteration: usize,
) -> Result<(), FitError<O::Error>> {
    if let Some((columns, active)) =
        active.and_then(|active| design.selected_columns().map(|c| (c, active)))
    {
        columns.forward_active(coefficients, active, output)?;
    } else {
        screening.forward(design, coefficients, output)?;
    }
    for value in output {
        *value = finite(
            *value + intercept,
            "computing the linear predictor",
            iteration,
        )?;
    }
    Ok(())
}

impl<O, D, P, T> ProximalKernel<'_, O, D, P, T>
where
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit + ?Sized,
    P: ProximalPenalty + ?Sized,
    T: SolverObserver + ?Sized,
{
    fn restore_predictor(&mut self, iteration: usize) -> Result<(), FitError<O::Error>> {
        if !self.eta_current {
            self.design
                .forward(&self.coefficients, &mut self.work.eta)?;
            for value in &mut self.work.eta {
                *value = finite(
                    *value + self.intercept,
                    "refreshing the accepted predictor",
                    iteration,
                )?;
            }
            self.eta_current = true;
        }
        Ok(())
    }

    fn prepare_trial(&mut self, iteration: usize) -> Result<Trial, FitError<O::Error>> {
        if let Some(trial) = self.trial {
            return Ok(trial);
        }
        let work = &mut *self.work;
        let working = work
            .working
            .as_ref()
            .filter(|w| self.use_working && w.initialized);
        let active = working
            .filter(|w| w.active.len() < self.coefficients.len())
            .map(|w| w.active.as_slice());
        let coefficients = &self.coefficients;
        let datafit = self.datafit;
        let penalty = self.penalty;
        let options = self.options;
        let intercept = self.intercept;
        let mut step = self.step;
        if !self.eta_current {
            predict(
                self.design,
                &work.screening,
                active,
                coefficients,
                intercept,
                &mut work.eta,
                iteration,
            )?;
        }
        let loss = datafit
            .value(&work.eta)
            .map_err(|error| FitError::from_component(error, iteration))?;
        let objective = finite(
            loss + penalty
                .value(coefficients)
                .map_err(|error| FitError::from_component(error, iteration))?,
            "computing the objective",
            iteration,
        )?;
        if options.screening
            && !options.criterion.uses_gap()
            && !self.use_working
            && iteration % CHECK_INTERVAL == 0
        {
            work.screening.check(
                self.design,
                datafit,
                penalty,
                coefficients,
                &work.eta,
                objective,
                iteration,
                penalty.fixed_zero().is_some(),
            )?;
        }
        let mask = if let (Some(working), Some(_)) = (working, active) {
            working.zeroed.as_slice()
        } else {
            work.screening.zero_mask()
        };
        datafit
            .gradient(&work.eta, &mut work.predictor_gradient)
            .map_err(|error| FitError::from_component(error, iteration))?;
        for &value in &work.predictor_gradient {
            finite(value, "checking the predictor gradient", iteration)?;
        }
        if let Some((columns, active)) =
            active.and_then(|active| self.design.selected_columns().map(|c| (c, active)))
        {
            columns.transpose_active(&work.predictor_gradient, active, &mut work.gradient)?;
        } else {
            work.screening
                .transpose(self.design, &work.predictor_gradient, &mut work.gradient)?;
        }
        let intercept_gradient = if datafit.fits_intercept() {
            finite(
                work.predictor_gradient.iter().sum(),
                "computing the intercept gradient",
                iteration,
            )?
        } else {
            0.0
        };
        let mut accepted = None;
        for backtrack in 0..=options.max_backtracks {
            for (j, (&coefficient, value)) in coefficients.iter().zip(&mut work.input).enumerate() {
                *value = finite(
                    coefficient - step * work.gradient[j],
                    "taking a gradient step",
                    iteration,
                )?;
            }
            let approximate = iteration < options.max_iterations
                && penalty.try_approximate_prox(
                    &work.input,
                    coefficients,
                    mask,
                    step,
                    &mut work.candidate,
                );
            if !approximate {
                screened_prox(penalty, &work.input, mask, step, &mut work.candidate)
                    .map_err(|error| FitError::from_component(error, iteration))?;
            }
            let candidate_intercept = finite(
                intercept - step * intercept_gradient,
                "updating the intercept",
                iteration,
            )?;
            let intercept_delta = candidate_intercept - intercept;
            let mut linear = intercept_gradient * intercept_delta;
            let mut quadratic = intercept_delta * (intercept_delta / step);
            let mut mapping = intercept_gradient.abs();
            for (j, (&current, &candidate)) in coefficients.iter().zip(&work.candidate).enumerate()
            {
                let delta = finite(
                    candidate - current,
                    "computing a proximal update",
                    iteration,
                )?;
                let entry = finite(
                    delta / step,
                    "computing the proximal-gradient mapping",
                    iteration,
                )?;
                mapping = mapping.max(entry.abs());
                linear += work.gradient[j] * delta;
                quadratic += delta * entry;
            }
            predict(
                self.design,
                &work.screening,
                active,
                &work.candidate,
                candidate_intercept,
                &mut work.eta,
                iteration,
            )?;
            let candidate_loss = datafit
                .value(&work.eta)
                .map_err(|error| FitError::from_component(error, iteration))?;
            let bound = finite(
                loss + linear + 0.5 * quadratic,
                "checking the smooth loss bound",
                iteration,
            )?;
            // Loss evaluation and the bound can round in opposite directions
            // near a fixed point; this slack is limited to arithmetic precision.
            let slack = 32.0 * f64::EPSILON * loss.abs().max(bound.abs());
            if candidate_loss <= bound + slack {
                accepted = Some((candidate_intercept, mapping, approximate));
                break;
            }
            if backtrack < options.max_backtracks {
                step *= 0.5;
                if step == 0.0 {
                    break;
                }
            }
        }
        let Some((candidate_intercept, mapping, approximate)) = accepted else {
            return Err(FitError::LineSearchFailure { iteration, step });
        };
        self.step = step;
        self.eta_current = false;
        let trial = Trial {
            intercept: candidate_intercept,
            mapping,
            objective,
            approximate,
            restricted: !mask.is_empty(),
        };
        self.trial = Some(trial);
        Ok(trial)
    }

    // Exact mappings use the accepted iterate and the current line-search step.
    fn exact_mapping(&mut self, strong: bool, iteration: usize) -> Result<f64, FitError<O::Error>> {
        self.restore_predictor(iteration)?;
        let work = &mut *self.work;
        let mask = if strong {
            if let Some(columns) = self.design.selected_columns() {
                columns.transpose_active(
                    &work.predictor_gradient,
                    &work.strong.active,
                    &mut work.gradient,
                )?;
            } else {
                self.design
                    .transpose(&work.predictor_gradient, &mut work.gradient)?;
            }
            work.strong.zeroed.as_slice()
        } else {
            self.datafit
                .gradient(&work.eta, &mut work.predictor_gradient)
                .map_err(|error| FitError::from_component(error, iteration))?;
            self.design
                .transpose(&work.predictor_gradient, &mut work.gradient)?;
            &[]
        };
        for ((input, &coefficient), &gradient) in work
            .input
            .iter_mut()
            .zip(&self.coefficients)
            .zip(&work.gradient)
        {
            *input = finite(
                coefficient - self.step * gradient,
                "taking a diagnostic gradient step",
                iteration,
            )?;
        }
        work.full_candidate.resize(self.coefficients.len(), 0.0);
        screened_prox(
            self.penalty,
            &work.input,
            mask,
            self.step,
            &mut work.full_candidate,
        )
        .map_err(|error| FitError::from_component(error, iteration))?;
        let mut mapping = if self.datafit.fits_intercept() {
            finite(
                work.predictor_gradient.iter().sum::<f64>().abs(),
                "checking the full intercept derivative",
                iteration,
            )?
        } else {
            0.0
        };
        for (&current, &candidate) in self.coefficients.iter().zip(&work.full_candidate) {
            let score = finite(
                ((candidate - current) / self.step).abs(),
                "computing the diagnostic mapping",
                iteration,
            )?;
            mapping = mapping.max(score);
        }
        Ok(mapping)
    }

    fn original_objective(&self, iteration: usize) -> Result<f64, FitError<O::Error>> {
        Ok(finite(
            self.datafit
                .value(&self.work.eta)
                .map_err(|error| FitError::from_component(error, iteration))?
                + self
                    .penalty
                    .value(&self.coefficients)
                    .map_err(|error| FitError::from_component(error, iteration))?,
            "computing the original objective",
            iteration,
        )?)
    }

    fn check_mapping(&mut self, iteration: usize) -> Result<(f64, f64), FitError<O::Error>> {
        let trial = self.prepare_trial(iteration)?;
        let needs_exact = trial.restricted || trial.approximate;
        let mapping = if needs_exact {
            self.exact_mapping(false, iteration)?
        } else {
            trial.mapping
        };
        let objective = if needs_exact {
            self.original_objective(iteration)?
        } else {
            trial.objective
        };
        if self.use_working {
            let work = &mut *self.work;
            let candidate = if needs_exact {
                &work.full_candidate
            } else {
                &work.candidate
            };
            let working = work.working.as_mut().unwrap();
            for ((score, &beta), &next) in working
                .scores
                .iter_mut()
                .zip(&self.coefficients)
                .zip(candidate)
            {
                *score = ((next - beta) / self.step).abs();
            }
        }
        Ok((objective, mapping))
    }
}

impl<O, D, P, T> Kernel for ProximalKernel<'_, O, D, P, T>
where
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit + ?Sized,
    P: ProximalPenalty + ?Sized,
    T: SolverObserver + ?Sized,
{
    type Error = FitError<O::Error>;
    type Diagnostics = f64;

    fn initial_check(&mut self) -> Result<bool, Self::Error> {
        Ok(self.options.criterion.uses_gap()
            || self.use_working
            || self.prepare_trial(0)?.mapping <= self.stationarity_tolerance)
    }

    fn full_check_due(&self, iteration: usize, _moved: bool) -> bool {
        self.options.criterion.uses_gap() && iteration % CHECK_INTERVAL == 0
    }

    fn check_full(&mut self, iteration: usize) -> Result<Check<f64>, Self::Error> {
        let uses_gap = self.options.criterion.uses_gap();
        let (objective, mapping) = if uses_gap && !self.use_working {
            self.restore_predictor(iteration)?;
            (self.original_objective(iteration)?, 0.0)
        } else {
            self.check_mapping(iteration)?
        };
        let value = if uses_gap {
            self.restore_predictor(iteration)?;
            self.work
                .screening
                .certify(
                    self.design,
                    self.datafit,
                    self.penalty,
                    &self.coefficients,
                    &self.work.eta,
                    objective,
                    iteration,
                    self.options.screening,
                )?
                .ok_or_else(|| gap_unavailable("ProximalGradient"))?
        } else {
            mapping
        };
        self.full_checks += 1;
        Ok(Check {
            value,
            stationarity: if self.use_working { mapping } else { 0.0 },
            diagnostics: objective,
        })
    }

    fn update_set(
        &mut self,
        check: &Check<f64>,
        context: CheckContext,
    ) -> Result<bool, Self::Error> {
        let finished = context.termination.is_some();
        let iteration = context.iteration;
        if finished && self.on_path {
            self.restore_predictor(iteration)?;
        }
        let mut changed_restriction = false;
        let uses_gap = self.options.criterion.uses_gap();
        if self.options.screening
            && (finished || ((uses_gap || self.use_working) && iteration >= self.next_screening))
        {
            let reduce = (!finished || iteration == 0) && self.penalty.fixed_zero().is_some();
            if uses_gap {
                if reduce {
                    changed_restriction =
                        self.work
                            .screening
                            .screen(self.penalty, &self.coefficients, iteration)?;
                }
            } else {
                self.restore_predictor(iteration)?;
                changed_restriction = self.work.screening.check(
                    self.design,
                    self.datafit,
                    self.penalty,
                    &self.coefficients,
                    &self.work.eta,
                    check.diagnostics,
                    iteration,
                    reduce,
                )?;
            }
            self.next_screening = iteration.saturating_add(self.screening_interval);
            self.screening_interval = self.screening_interval.saturating_mul(2);
        }
        if self.use_working {
            let work = &mut *self.work;
            let working = work.working.as_mut().unwrap();
            if iteration == 0
                && !self.on_path
                && self.options.working_set_policy == WorkingSetPolicy::Auto
            {
                working.size_from_violations(self.stationarity_tolerance);
            }
            let was_restricted =
                working.initialized && working.active.len() < self.coefficients.len();
            let (changed, _) = working.select_after_check(
                &self.coefficients,
                &work.screening.zeroed,
                &work.strong,
                context,
                self.stationarity_tolerance,
            );
            changed_restriction |=
                changed && (was_restricted || working.active.len() < self.coefficients.len());
        }
        if !finished && changed_restriction {
            self.trial = None;
        }
        Ok(false)
    }

    fn advance(&mut self, iteration: usize) -> Result<bool, Self::Error> {
        let trial = self.prepare_trial(iteration)?;
        let moved = trial.intercept != self.intercept || self.work.candidate != self.coefficients;
        std::mem::swap(&mut self.coefficients, &mut self.work.candidate);
        self.intercept = trial.intercept;
        self.approximate_prox_steps += usize::from(trial.approximate);
        self.trial = None;
        // A wide check may have overwritten the trial predictor.
        self.eta_current = !self.eta_current;
        if self.use_working {
            let working = self.work.working.as_mut().unwrap();
            working.record(&self.coefficients);
            working.diagnostics.feature_visits += working.active.len();
        } else {
            self.feature_visits += self.work.screening.active.len();
        }
        notify(
            self.observer,
            &self.coefficients,
            self.intercept,
            iteration + 1,
            StepKind::ProximalGradient,
        );
        Ok(moved)
    }

    fn check_working(
        &mut self,
        iteration: usize,
        _moved: bool,
    ) -> Result<Option<f64>, Self::Error> {
        if self.options.criterion.uses_gap() && !self.use_working {
            return Ok(None);
        }
        let trial = self.prepare_trial(iteration)?;
        if self.use_working && trial.restricted {
            self.work
                .working
                .as_mut()
                .unwrap()
                .diagnostics
                .restricted_checks += 1;
        }
        Ok(Some(trial.mapping))
    }

    fn expand_strong(&mut self, iteration: usize) -> Result<Option<f64>, Self::Error> {
        if !self.use_working
            || !self.work.strong.prepare_check(
                self.work.working.as_ref().unwrap(),
                &self.work.screening.zeroed,
                self.work.screening.active.len(),
            )
        {
            return Ok(None);
        }
        let mapping = self.exact_mapping(true, iteration)?;
        let work = &mut *self.work;
        let working = work.working.as_mut().unwrap();
        for &j in &work.strong.active {
            working.scores[j] = ((work.full_candidate[j] - self.coefficients[j]) / self.step).abs();
        }
        working.diagnostics.restricted_checks += 1;
        if working.add_violations(&work.strong.active, self.stationarity_tolerance) {
            self.trial = None;
            Ok(Some(mapping))
        } else {
            Ok(None)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Gaussian, Preprocessing, Ridge};
    use std::convert::Infallible;

    struct Identity;
    impl ProximalDesign for Identity {
        type Error = Infallible;
        fn nrows(&self) -> usize {
            2
        }
        fn ncols(&self) -> usize {
            2
        }
        fn forward(
            &mut self,
            input: &[f64],
            output: &mut [f64],
        ) -> Result<(), FitError<Infallible>> {
            output.copy_from_slice(input);
            Ok(())
        }
        fn transpose(
            &mut self,
            input: &[f64],
            output: &mut [f64],
        ) -> Result<(), FitError<Infallible>> {
            output.copy_from_slice(input);
            Ok(())
        }
        fn into_preprocessing(self: Box<Self>) -> Preprocessing {
            unreachable!()
        }
    }

    #[test]
    fn path_points_retain_all_iteration_buffers_and_warm_start() {
        let mut design = Identity;
        let mut work = Workspace::new(2, 2);
        let fixed = (
            work.eta.as_ptr(),
            work.predictor_gradient.as_ptr(),
            work.gradient.as_ptr(),
            work.input.as_ptr(),
        );
        let mut rotating = [work.coefficients.as_ptr(), work.candidate.as_ptr()];
        rotating.sort();
        let datafit = Gaussian::new(&[1.0, 3.0]).fit_intercept(false);
        let options = ProximalGradient::new().tolerance(1e-10);
        let first = iterate_with_workspace(
            &mut design,
            &datafit,
            PathPoint::single(&Ridge::new(0.2)),
            &options,
            1e-10,
            &mut work,
        )
        .unwrap();
        assert!(first.iterations > 0);
        let second = iterate_with_workspace(
            &mut design,
            &datafit,
            PathPoint::single(&Ridge::new(0.2)),
            &options,
            1e-10,
            &mut work,
        )
        .unwrap();
        assert_eq!(second.iterations, 0);
        assert_eq!(first.coefficients, second.coefficients);
        assert_eq!(
            fixed,
            (
                work.eta.as_ptr(),
                work.predictor_gradient.as_ptr(),
                work.gradient.as_ptr(),
                work.input.as_ptr()
            )
        );
        let mut after = [work.coefficients.as_ptr(), work.candidate.as_ptr()];
        after.sort();
        assert_eq!(rotating, after);
    }
}

#[cfg(all(test, feature = "faer_v0_24"))]
mod layout_benchmark;
