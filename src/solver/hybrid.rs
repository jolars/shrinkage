//! Quadratic PG transitions interleaved with exact cluster or segment sweeps.

use super::point::{self, Check, CheckContext, Kernel, Limits};
use super::strong::StrongSet;
use super::working_set::{WorkingSetPolicy, Workspace as WorkingSet};
mod aggregate;
mod cluster;
mod gram;
mod graph;
mod group_linf;
mod hypergraph;
mod irls;
mod path;
mod quadratic;
mod residual;
#[cfg(test)]
mod screening_tests;
mod segment;
mod slope;
#[cfg(test)]
mod tests;

use super::observer::{InnerObserver, NoObserver, notify};
use super::{ObservedSolver, SolverObserver, StepKind, gap_unavailable};
use std::marker::PhantomData;

use gram::CompactGaussian;
use quadratic::{Model, Weights};

use lazymatrix::{ColumnStats, MatTransposeVecInto, MatVecInto, MatrixShape, RawColumns};

use crate::error::{finite, invalid, unsupported};
use crate::solver::proximal::{NativeDesign, Solution as ProximalSolution, screened_prox};
use crate::{
    BackendError, ChainFusedLasso, ClusteredLasso, DifferentiableDatafit, FitError, Gaussian,
    GraphFusedLasso, GroupLinf, HybridFit, HypergraphTotalVariation, Problem, ProximalDesign,
    ProximalVector, RuntimeDesign, Slope, SmoothDatafit, Solver, StoppingCriterion, Termination,
};
use crate::{path::PathPoint, screening::ScreeningWorkspace};

// Periodic certification limits how long the mapping can defer a gap check.
const GAP_CHECK_PERIOD: usize = 4;

/// A convex penalty supporting exact scalar updates along reduced-coordinate directions.
trait ReducedCoordinatePenalty: crate::FixedZeroPenalty + Sized {
    type State: Partition<Self>;

    fn gram_feature_limit(_on_path: bool) -> usize {
        usize::MAX
    }

    fn screening_possible(&self, _features: usize) -> bool {
        true
    }
}

trait Partition<P>: Sized {
    fn new(n: usize, p: usize) -> Self;
    fn set_weights(&mut self, weights: &[f64]);
    fn set_screened(&mut self, zeroed: &[bool]);
    fn reset_residual(&mut self, residual: &[f64]);
    fn rebuild<M: RawColumns<f64> + lazymatrix::MatrixErrorType>(
        &mut self,
        matrix: &lazymatrix::LazyMatrix<M>,
        coefficients: &[f64],
        residual: &[f64],
        penalty: &P,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>>;
    fn prepare_sweep<M: RawColumns<f64> + lazymatrix::MatrixErrorType>(
        &mut self,
        _matrix: &lazymatrix::LazyMatrix<M>,
        _coefficients: &[f64],
        _penalty: &P,
        _iteration: usize,
    ) -> Result<(), FitError<M::Error>> {
        Ok(())
    }
    #[cfg(test)]
    fn sweep<E>(
        &mut self,
        coefficients: &mut [f64],
        intercept: &mut f64,
        fit_intercept: bool,
        penalty: &P,
        iteration: usize,
    ) -> Result<(), FitError<E>> {
        self.sweep_observed(
            coefficients,
            intercept,
            fit_intercept,
            penalty,
            iteration,
            &mut NoObserver,
        )
    }
    fn sweep_observed<E, T: SolverObserver + ?Sized>(
        &mut self,
        coefficients: &mut [f64],
        intercept: &mut f64,
        fit_intercept: bool,
        penalty: &P,
        iteration: usize,
        observer: &mut T,
    ) -> Result<(), FitError<E>>;
    fn sweep_visits(&self) -> (usize, usize);
    fn labels(&self) -> &[usize];
    fn values(&self) -> Vec<f64>;
}

impl ReducedCoordinatePenalty for ClusteredLasso {
    type State = cluster::State;

    fn gram_feature_limit(on_path: bool) -> usize {
        if on_path { 256 } else { 128 }
    }

    fn screening_possible(&self, features: usize) -> bool {
        self.zero_screening_threshold(features) > 0.0
    }
}

impl ReducedCoordinatePenalty for ChainFusedLasso {
    type State = segment::State;
}

impl ReducedCoordinatePenalty for GraphFusedLasso {
    type State = graph::State;
}

impl ReducedCoordinatePenalty for GroupLinf {
    type State = group_linf::State;
}

impl ReducedCoordinatePenalty for HypergraphTotalVariation {
    type State = hypergraph::State;
}

impl ReducedCoordinatePenalty for Slope {
    type State = slope::State;
}

fn compact_succeeded<E>(
    result: Result<(), FitError>,
    iteration: usize,
) -> Result<bool, FitError<E>> {
    match result {
        Ok(()) => Ok(true),
        Err(FitError::NumericalFailure { .. }) => Ok(false),
        Err(error) => Err(FitError::from_component(error, iteration)),
    }
}

/// Curvature policy for [`HybridCoordinateDescent`]'s proximal-gradient transitions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HybridStep {
    /// Validate each transition against the current quadratic model.
    /// Accepted curvatures can only increase within a quadratic solve.
    Backtracking {
        /// Positive curvature seed, or the largest averaged column curvature.
        /// Include the intercept curvature when enabled; use one at zero.
        initial_curvature: Option<f64>,
        /// Maximum number of curvature doublings after the first trial.
        max_backtracks: usize,
    },
    /// Use a computed Frobenius upper bound, including the intercept column.
    /// The bound is conservative and requires no spectral estimate or Gram.
    FixedBound,
}

impl Default for HybridStep {
    fn default() -> Self {
        Self::Backtracking {
            initial_curvature: None,
            max_backtracks: 100,
        }
    }
}

/// Coordinate descent with periodic proximal-gradient steps for clustered
/// lasso, chain and graph fused lasso, hypergraph total variation, and SLOPE
/// with Gaussian or logistic loss.
///
/// Begin with a PG transition on the working set, then alternate five cluster
/// sweeps with one PG transition. PG can split zero and nonzero blocks. CD
/// moves entire exact-equality blocks and merges exact ties. The selected
/// stopping criterion checks the original objective in the full feature space.
/// Chain blocks are contiguous segments, and graph blocks are connected
/// components of equal coefficients. Hypergraph blocks link tied extrema.
/// Zero-weight edges do not join blocks.
/// SLOPE blocks group exact magnitudes while retaining individual signs. Its
/// zero block stays fixed during sweeps and can reactivate through full PG.
/// Binomial problems use IRLS with weighted hybrid inner solves and Armijo
/// backtracking on the original objective. Convergence checks use the accepted
/// logistic iterates. Predictions remain linear predictors.
/// A restricted mapping check requests wider verification when its violation
/// reaches 30% of the last wider check's violation, or the stationarity tolerance
/// if larger. Stalled updates and iteration limits can also request verification.
/// Dynamic Gap Safe zero screening is enabled by default. Restrictions retain
/// the complete original penalty, and certificates always use the original
/// loss. Working sets are independently enabled through [`Self::working_set_policy`].
/// Disable both restrictions for complete matrix sweeps.
///
/// `V` is the backend's native vector, as for [`crate::ProximalGradient`].
/// Dense aggregate storage takes `O(n * K + p + n)` for `K` clusters.
/// Clustered lasso, chain fused lasso, and SLOPE on CSC input use
/// `O(nnz + p + n)` storage per partition, including one row-sized buffer for
/// sparse aggregates. A PG rebuild stages a candidate alongside the committed
/// partition. Gaussian sweeps use a residual offset to update the implicit
/// rows of sparse aggregates together.
///
/// ```
/// # #[cfg(feature = "faer_v0_24")] {
/// use faer::{Col, Mat};
/// use shrinkage::{ClusteredLasso, Gaussian, HybridCoordinateDescent, Problem};
/// let x = Mat::from_fn(4, 2, |i, j| ((i + 2 * j) % 3) as f64);
/// let fit = Problem::new(&x, Gaussian::new(&[1.0, 2.0, 0.0, 3.0]))
///     .with_solver(&HybridCoordinateDescent::<Col<f64>>::new())
///     .fit(&ClusteredLasso::new(0.1, 0.2))?;
/// let predictions = fit.predict(&x)?;
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct HybridCoordinateDescent<V = Vec<f64>> {
    criterion: StoppingCriterion,
    max_iterations: usize,
    max_outer_iterations: usize,
    max_inner_iterations: usize,
    max_outer_backtracks: usize,
    cluster_sweeps: usize,
    check_every: usize,
    screening: bool,
    precompute_gram: Option<bool>,
    working_set_policy: WorkingSetPolicy,
    step: HybridStep,
    vector: PhantomData<V>,
}

impl<V> HybridCoordinateDescent<V> {
    /// Use mapping tolerance `1e-6`, 10,000 iterations, five sweeps per PG,
    /// checks every ten iterations, backtracking, and safe zero screening.
    /// Logistic fits allow 100
    /// outer steps, 1,000 inner iterations per model, and 100 step halvings.
    pub fn new() -> Self {
        Self {
            criterion: StoppingCriterion::proximal_gradient_mapping(1e-6),
            max_iterations: 10_000,
            max_outer_iterations: 100,
            max_inner_iterations: 1_000,
            max_outer_backtracks: 100,
            cluster_sweeps: 5,
            check_every: 10,
            screening: true,
            precompute_gram: None,
            working_set_policy: WorkingSetPolicy::Auto,
            step: HybridStep::default(),
            vector: PhantomData,
        }
    }

    /// Set the absolute infinity-norm full PG mapping tolerance.
    pub fn tolerance(mut self, absolute: f64) -> Self {
        self.criterion = StoppingCriterion::proximal_gradient_mapping(absolute);
        self
    }

    /// Select a full original-loss proximal-gradient mapping or duality gap.
    /// Gaussian gap stopping checks the mapping between certificates and
    /// certifies the gap at the returned coefficients.
    pub fn terminate_on(mut self, criterion: StoppingCriterion) -> Self {
        self.criterion = criterion;
        self
    }

    /// Limit the total number of committed PG transitions and complete sweeps.
    /// Logistic fits share this budget across all quadratic subproblems.
    pub fn max_iterations(mut self, count: usize) -> Self {
        self.max_iterations = count;
        self
    }

    /// Limit accepted logistic IRLS steps (default 100). Gaussian fits ignore it.
    pub fn max_outer_iterations(mut self, count: usize) -> Self {
        self.max_outer_iterations = count;
        self
    }

    /// Limit PG transitions plus sweeps per logistic quadratic model (default
    /// 1,000). Inexact models can still provide accepted descent directions.
    /// Gaussian fits ignore this limit. The total `max_iterations` also applies.
    pub fn max_inner_iterations(mut self, count: usize) -> Self {
        self.max_inner_iterations = count;
        self
    }

    /// Limit logistic step halvings after the full trial (default 100).
    /// This differs from curvature backtracking in [`HybridStep`].
    pub fn max_outer_backtracks(mut self, count: usize) -> Self {
        self.max_outer_backtracks = count;
        self
    }

    /// Set the positive number of complete sweeps between PG transitions.
    pub fn cluster_sweeps(mut self, count: usize) -> Self {
        self.cluster_sweeps = count;
        self
    }

    /// Set the check interval for Gaussian sweeps and weighted inner solves.
    /// With a restricted working set, Gaussian fits use this interval to check
    /// the working-set mapping. Logistic fits check the original-loss mapping
    /// after outer updates.
    pub fn check_every(mut self, count: usize) -> Self {
        self.check_every = count;
        self
    }

    /// Enable dynamic Gap Safe zero screening, enabled by default.
    /// Certificates and stopping checks use the original loss and full design.
    /// Logistic quadratic models retain restrictions certified at outer iterates.
    pub fn screening(mut self, enabled: bool) -> Self {
        self.screening = enabled;
        self
    }

    /// Use a compact Gram factor for tall, dense Gaussian fits.
    ///
    /// By default, clustered lasso attempts Gram updates with at most 128
    /// features for a single fit or 256 features for a regularization path.
    /// These limits apply to the working set when using a restricted factor.
    /// Other penalties attempt Gram updates at any eligible width. Pass `true`
    /// to bypass the feature limits or `false` to use row updates.
    /// The first eligible sweep builds the factor and compact columns. If the
    /// full design is ineligible, the solver can factor the active columns and
    /// reuse the factor while it covers the working set.
    /// Full stopping and screening checks use the original rows. Fits with
    /// sparse input, an unreliable factor, or logistic loss use row updates.
    pub fn precompute_gram(mut self, enabled: bool) -> Self {
        self.precompute_gram = Some(enabled);
        self
    }

    fn gram_limit<P: ReducedCoordinatePenalty>(&self, on_path: bool) -> usize {
        match self.precompute_gram {
            Some(false) => 0,
            Some(true) => usize::MAX,
            None => P::gram_feature_limit(on_path),
        }
    }

    /// Select backtracking or a computed fixed curvature upper bound.
    pub fn step_policy(mut self, step: HybridStep) -> Self {
        self.step = step;
        self
    }

    /// Enable automatic working sets, or disable heuristic restrictions.
    pub fn working_sets(self, enabled: bool) -> Self {
        self.working_set_policy(WorkingSetPolicy::enabled(enabled))
    }

    /// Select the working-set policy. The last working-set setter wins.
    pub fn working_set_policy(mut self, policy: WorkingSetPolicy) -> Self {
        self.working_set_policy = policy;
        self
    }

    fn validate<D: SmoothDatafit + ?Sized, E>(&self, datafit: &D) -> Result<f64, FitError<E>> {
        self.working_set_policy.validate()?;
        if self.max_iterations == 0 || self.cluster_sweeps == 0 || self.check_every == 0 {
            return Err(invalid(
                "hybrid iteration limit, cluster sweeps, and check interval must be positive",
            ));
        }
        if let HybridStep::Backtracking {
            initial_curvature: Some(value),
            ..
        } = self.step
        {
            if !value.is_finite() || value <= 0.0 || !(1.0 / value).is_finite() {
                return Err(invalid(
                    "initial curvature and its reciprocal must be finite and positive",
                ));
            }
        }
        self.criterion
            .proximal_threshold(datafit, "HybridCoordinateDescent")
    }
}

impl<V> Default for HybridCoordinateDescent<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<M, P, V> Solver<Problem<&M, Gaussian<'_>>, P> for HybridCoordinateDescent<V>
where
    M: RawColumns<f64> + ColumnStats<f64> + MatVecInto<V> + MatTransposeVecInto<V> + ?Sized,
    P: ReducedCoordinatePenalty,
    V: ProximalVector,
{
    type Fit = HybridFit;
    type Error = FitError<M::Error>;

    fn solve(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        penalty: &P,
    ) -> Result<HybridFit, Self::Error> {
        solve_observed(problem, penalty, self, None, &mut NoObserver)
    }
}

impl<M, P, V> ObservedSolver<Problem<&M, Gaussian<'_>>, P> for HybridCoordinateDescent<V>
where
    M: RawColumns<f64> + ColumnStats<f64> + MatVecInto<V> + MatTransposeVecInto<V> + ?Sized,
    P: ReducedCoordinatePenalty,
    V: ProximalVector,
{
    fn solve_from_with_observer<O: SolverObserver + ?Sized>(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        penalty: &P,
        initial: Option<crate::InitialPoint<'_>>,
        observer: &mut O,
    ) -> Result<HybridFit, Self::Error> {
        solve_observed(problem, penalty, self, initial, observer)
    }
}

fn solve_observed<M, V, P, T>(
    problem: &Problem<&M, Gaussian<'_>>,
    penalty: &P,
    options: &HybridCoordinateDescent<V>,
    initial: Option<crate::InitialPoint<'_>>,
    observer: &mut T,
) -> Result<HybridFit, FitError<M::Error>>
where
    T: SolverObserver + ?Sized,
    M: RawColumns<f64> + ColumnStats<f64> + MatVecInto<V> + MatTransposeVecInto<V> + ?Sized,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    let threshold = options.validate(problem.datafit())?;
    problem.datafit().validate(problem.design().nrows())?;
    let mut work = Workspace::<P>::new(problem.design().nrows(), problem.design().ncols());
    penalty
        .validate_input(&work.coefficients)
        .map_err(|e| FitError::from_component(e, 0))?;
    let prepared = problem.prepare(problem.datafit().fit_intercept)?;
    let mut design = NativeDesign::<_, V>::new_screenable(prepared);
    if problem.datafit().fit_intercept {
        work.intercept = finite(
            problem
                .datafit()
                .response
                .iter()
                .map(|y| y / design.nrows() as f64)
                .sum(),
            "initializing the hybrid intercept",
            0,
        )?;
    }
    if let Some(initial) = initial {
        initial.apply(
            &mut work.coefficients,
            &mut work.intercept,
            problem.datafit().fit_intercept,
        )?;
    }
    let solution = iterate_observed(
        &mut design,
        *problem.datafit(),
        PathPoint::single(penalty),
        options,
        threshold,
        &mut work,
        observer,
    )?;
    HybridFit::from_solution(solution, design.into_preprocessing())
}

impl<D, P, V> Solver<Problem<Box<dyn RuntimeDesign + '_>, D>, P> for HybridCoordinateDescent<V>
where
    D: SmoothDatafit,
    P: crate::ProximalPenalty,
{
    type Fit = HybridFit;
    type Error = FitError<BackendError>;

    fn solve(
        &self,
        _: &Problem<Box<dyn RuntimeDesign + '_>, D>,
        _: &P,
    ) -> Result<HybridFit, Self::Error> {
        Err(unsupported(
            "HybridCoordinateDescent",
            "erased proximal oracles do not expose cluster or segment columns",
            "use a typed Gaussian or Binomial problem with ClusteredLasso, ChainFusedLasso, GraphFusedLasso, GroupLinf, HypergraphTotalVariation, or Slope, or runtime ProximalGradient",
        ))
    }
}

pub(crate) struct Solution {
    pub proximal: ProximalSolution,
    pub labels: Vec<usize>,
    pub values: Vec<f64>,
    pub pg_steps: usize,
    pub coordinate_sweeps: usize,
    pub diagnostic_checks: usize,
    pub backtracks: usize,
    pub step_policy: HybridStep,
    pub outer_iterations: usize,
    pub outer_backtracks: usize,
    pub working_set: crate::WorkingSetDiagnostics,
}

#[derive(Clone, Copy)]
enum Selection {
    Full,
    Screened,
    Working,
    Strong,
}

struct Workspace<P: ReducedCoordinatePenalty = ClusteredLasso> {
    coefficients: Vec<f64>,
    intercept: f64,
    residual: Vec<f64>,
    derivative: Vec<f64>,
    gradient: Vec<f64>,
    // A full Gaussian gradient, residual, predictor, and loss at this iterate.
    full_intercept_gradient: Option<f64>,
    input: Vec<f64>,
    candidate: Vec<f64>,
    direction: Vec<f64>,
    product: Vec<f64>,
    gram: Option<CompactGaussian>,
    gram_attempted: bool,
    gram_selection: Vec<usize>,
    state: P::State,
    pending: P::State,
    weights: Weights,
    loss: f64,
    reference_curvature: Option<f64>,
    screening: ScreeningWorkspace,
    working: WorkingSet,
    strong: StrongSet,
}

impl<P: ReducedCoordinatePenalty> Workspace<P> {
    fn new(n: usize, p: usize) -> Self {
        Self {
            coefficients: vec![0.0; p],
            intercept: 0.0,
            residual: vec![0.0; n],
            derivative: vec![0.0; n],
            gradient: vec![0.0; p],
            full_intercept_gradient: None,
            input: vec![0.0; p],
            candidate: vec![0.0; p],
            direction: vec![0.0; p],
            product: vec![0.0; n],
            gram: None,
            gram_attempted: false,
            gram_selection: Vec::new(),
            state: P::State::new(n, p),
            pending: P::State::new(n, p),
            weights: Weights::default(),
            loss: 0.0,
            reference_curvature: None,
            screening: ScreeningWorkspace::new(n, p),
            working: WorkingSet::new(p),
            strong: StrongSet::default(),
        }
    }

    fn reset_partitions(&mut self, nrows: usize) {
        let p = self.coefficients.len();
        self.state = P::State::new(nrows, p);
        self.pending = P::State::new(nrows, p);
        self.state.set_screened(&self.working.zeroed);
        self.pending.set_screened(&self.working.zeroed);
    }

    fn can_factor_full(&self, limit: usize) -> bool {
        !self.gram_attempted && (1..=limit).contains(&self.coefficients.len())
    }

    fn can_factor_working(&self, limit: usize) -> bool {
        let active = &self.working.active;
        self.working.initialized
            && active.len() < self.coefficients.len()
            && (1..=limit).contains(&active.len())
            && self.gram_selection != *active
    }

    fn discard_uncovered_factor(&mut self, nrows: usize) {
        if self
            .gram
            .as_ref()
            .is_some_and(|gram| !gram.covers(&self.working.active))
        {
            self.gram = None;
            self.gram_selection.clear();
            self.reset_partitions(nrows);
        }
    }

    fn start_gram_sweeps<M, V>(
        &mut self,
        design: &mut NativeDesign<M, V>,
        datafit: Model<'_>,
        penalty: &P,
        iteration: usize,
        limit: usize,
    ) -> Result<(), FitError<M::Error>>
    where
        M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
        V: ProximalVector,
    {
        let factor = if self.can_factor_full(limit) {
            self.gram_attempted = true;
            CompactGaussian::new(
                design.matrix(),
                None,
                datafit.fits_intercept(),
                design.gram_kernel(),
            )
        } else {
            None
        };
        let factor = factor.or_else(|| {
            if self.can_factor_working(limit) {
                self.gram_selection.clone_from(&self.working.active);
                CompactGaussian::new(
                    design.matrix(),
                    Some(&self.gram_selection),
                    datafit.fits_intercept(),
                    None,
                )
            } else {
                None
            }
        });
        if let Some(mut gram) = factor {
            let intercept_gradient = match self.full_intercept_gradient {
                Some(gradient) => gradient,
                None => self.prepare_selected(design, datafit, iteration, Selection::Full)?,
            };
            if gram
                .reanchor(
                    &self.coefficients,
                    self.intercept,
                    &self.gradient,
                    intercept_gradient,
                )
                .is_some()
            {
                self.reset_partitions(gram.nrows());
                if compact_succeeded(
                    self.state.rebuild(
                        &gram.matrix(),
                        &self.coefficients,
                        gram.residual(),
                        penalty,
                        iteration,
                    ),
                    iteration,
                )? {
                    self.gram = Some(gram);
                    return Ok(());
                }
                self.reset_partitions(design.nrows());
            }
        }
        self.rebuild_current_rows(design, datafit, penalty, iteration)
    }

    fn prepare<'a, O: ProximalDesign>(
        &mut self,
        design: &mut O,
        datafit: impl Into<Model<'a>>,
        iteration: usize,
    ) -> Result<f64, FitError<O::Error>> {
        let datafit = datafit.into();
        if let (Model::Gaussian(_), Some(intercept_gradient)) =
            (datafit, self.full_intercept_gradient.take())
        {
            let zeroed = if self.working.initialized {
                &self.working.zeroed
            } else {
                &self.screening.zeroed
            };
            // Match a selected transpose while consuming the full gradient.
            for (g, &zero) in self.gradient.iter_mut().zip(zeroed) {
                if zero {
                    *g = 0.0;
                }
            }
            return Ok(intercept_gradient);
        }
        self.prepare_selected(design, datafit, iteration, Selection::Working)
    }

    fn prepare_selected<'a, O: ProximalDesign>(
        &mut self,
        design: &mut O,
        datafit: impl Into<Model<'a>>,
        iteration: usize,
        selection: Selection,
    ) -> Result<f64, FitError<O::Error>> {
        let datafit = datafit.into();
        self.full_intercept_gradient = None;
        if !matches!(selection, Selection::Full) {
            let active = match selection {
                Selection::Working if self.working.initialized => &self.working.active,
                Selection::Strong => &self.strong.active,
                _ => &self.screening.active,
            };
            if let Some(gram) = self.gram.as_mut().filter(|gram| gram.covers(active)) {
                if gram.refresh_residual::<true>(&self.coefficients, self.intercept) {
                    let intercept_gradient = gram.gradient(active, &mut self.gradient);
                    if intercept_gradient.is_finite() && self.gradient.iter().all(|g| g.is_finite())
                    {
                        return Ok(intercept_gradient);
                    }
                }
            }
        }
        // The initialized working set contains the support. A narrow set can
        // also save work on the forward product used by a full check.
        let use_working_columns = match selection {
            Selection::Working | Selection::Strong => true,
            Selection::Full => self.working.active.len() < self.coefficients.len() / 4,
            Selection::Screened => false,
        };
        let columns = if self.working.initialized && use_working_columns {
            design.selected_columns()
        } else {
            None
        };
        if let Some(columns) = columns {
            columns.forward_active(&self.coefficients, &self.working.active, &mut self.residual)?;
        } else if matches!(selection, Selection::Full) {
            design.forward(&self.coefficients, &mut self.residual)?;
        } else {
            self.screening
                .forward(design, &self.coefficients, &mut self.residual)?;
        }
        let full_gaussian =
            matches!(selection, Selection::Full) && matches!(datafit, Model::Gaussian(_));
        if full_gaussian {
            for (eta, &prediction) in self.product.iter_mut().zip(&self.residual) {
                *eta = finite(
                    prediction + self.intercept,
                    "refreshing screening predictors",
                    iteration,
                )?;
            }
        }
        self.loss = datafit.refresh(
            &mut self.residual,
            self.intercept,
            &mut self.derivative,
            iteration,
        )?;
        let active = match selection {
            Selection::Working if self.working.initialized => Some(self.working.active.as_slice()),
            Selection::Strong => Some(self.strong.active.as_slice()),
            _ => None,
        };
        if matches!(selection, Selection::Full) {
            design.transpose(&self.derivative, &mut self.gradient)?;
        } else if let Some((columns, active)) =
            active.and_then(|active| design.selected_columns().map(|columns| (columns, active)))
        {
            columns.transpose_active(&self.derivative, active, &mut self.gradient)?;
        } else {
            self.screening
                .transpose(design, &self.derivative, &mut self.gradient)?;
        }
        for &g in &self.gradient {
            finite(g, "computing the full hybrid gradient", iteration)?;
        }
        let intercept_gradient = if datafit.fits_intercept() {
            finite(
                self.derivative.iter().sum(),
                "computing the hybrid intercept gradient",
                iteration,
            )?
        } else {
            0.0
        };
        if full_gaussian {
            self.full_intercept_gradient = Some(intercept_gradient);
            if let Some(gram) = &mut self.gram {
                if let Some(residual) = gram.reanchor(
                    &self.coefficients,
                    self.intercept,
                    &self.gradient,
                    intercept_gradient,
                ) {
                    self.state.reset_residual(residual);
                } else {
                    // Resume with original rows at the next PG transition.
                    self.gram = None;
                    self.reset_partitions(design.nrows());
                }
            }
        }
        Ok(intercept_gradient)
    }

    fn refresh_sweep_residual<O: ProximalDesign>(
        &mut self,
        design: &mut O,
        datafit: Model<'_>,
        candidate_intercept: Option<f64>,
        iteration: usize,
    ) -> Result<(), FitError<O::Error>> {
        let (coefficients, intercept) = match candidate_intercept {
            Some(intercept) => (&self.candidate, intercept),
            None => (&self.coefficients, self.intercept),
        };
        let columns = if self.working.initialized {
            design.selected_columns()
        } else {
            None
        };
        if let Some(columns) = columns {
            columns.forward_active(coefficients, &self.working.active, &mut self.product)?;
        } else {
            self.screening
                .forward(design, coefficients, &mut self.product)?;
        }
        datafit.refresh(
            &mut self.product,
            intercept,
            &mut self.derivative,
            iteration,
        )?;
        Ok(())
    }

    fn rebuild_current_rows<M, V>(
        &mut self,
        design: &mut NativeDesign<M, V>,
        datafit: Model<'_>,
        penalty: &P,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>>
    where
        M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
        V: ProximalVector,
    {
        let residual = if self.full_intercept_gradient.is_some() {
            &self.residual
        } else {
            self.refresh_sweep_residual(design, datafit, None, iteration)?;
            &self.product
        };
        self.state.rebuild(
            design.matrix(),
            &self.coefficients,
            residual,
            penalty,
            iteration,
        )
    }

    fn rebuild_candidate<M, V>(
        &mut self,
        design: &mut NativeDesign<M, V>,
        datafit: Model<'_>,
        penalty: &P,
        intercept: f64,
        iteration: usize,
    ) -> Result<(), FitError<M::Error>>
    where
        M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
        V: ProximalVector,
    {
        let mut rows_ready = false;
        if let Some(gram) = &mut self.gram {
            let stable = gram.refresh_residual::<true>(&self.candidate, intercept);
            if !stable {
                self.refresh_sweep_residual(design, datafit, Some(intercept), iteration)?;
                design.transpose(&self.derivative, &mut self.gradient)?;
                rows_ready = true;
            }
            let gram = self.gram.as_mut().unwrap();
            let projected = stable || {
                let intercept_gradient = if datafit.fits_intercept() {
                    self.derivative.iter().sum()
                } else {
                    0.0
                };
                gram.reanchor(
                    &self.candidate,
                    intercept,
                    &self.gradient,
                    intercept_gradient,
                )
                .is_some()
            };
            if projected
                && compact_succeeded(
                    self.pending.rebuild(
                        &gram.matrix(),
                        &self.candidate,
                        gram.residual(),
                        penalty,
                        iteration,
                    ),
                    iteration,
                )?
            {
                return Ok(());
            }
            self.gram = None;
            self.reset_partitions(design.nrows());
        }
        if !rows_ready {
            self.refresh_sweep_residual(design, datafit, Some(intercept), iteration)?;
        }
        self.pending.rebuild(
            design.matrix(),
            &self.candidate,
            &self.product,
            penalty,
            iteration,
        )
    }

    fn sweep<M, V, T>(
        &mut self,
        design: &mut NativeDesign<M, V>,
        datafit: Model<'_>,
        penalty: &P,
        iteration: usize,
        observer: &mut T,
    ) -> Result<(), FitError<M::Error>>
    where
        M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
        V: ProximalVector,
        T: SolverObserver + ?Sized,
    {
        let fit_intercept = datafit.fits_intercept();
        if let Some(gram) = &self.gram {
            let intercept = self.intercept;
            let result = self
                .state
                .prepare_sweep(&gram.matrix(), &self.coefficients, penalty, iteration)
                .and_then(|()| {
                    self.state.sweep_observed(
                        &mut self.coefficients,
                        &mut self.intercept,
                        fit_intercept,
                        penalty,
                        iteration,
                        observer,
                    )
                });
            if compact_succeeded(result, iteration)? {
                return Ok(());
            }
            // A failed sweep may already have moved some blocks. Retry from
            // the coefficients and intercept before the sweep.
            self.coefficients.copy_from_slice(&self.direction);
            self.intercept = intercept;
            self.gram = None;
            self.reset_partitions(design.nrows());
            self.rebuild_current_rows(design, datafit, penalty, iteration)?;
        }
        self.state
            .prepare_sweep(design.matrix(), &self.coefficients, penalty, iteration)?;
        self.state.sweep_observed(
            &mut self.coefficients,
            &mut self.intercept,
            fit_intercept,
            penalty,
            iteration,
            observer,
        )
    }

    fn trial_selected<E>(
        &mut self,
        penalty: &P,
        curvature: f64,
        intercept_gradient: f64,
        iteration: usize,
        selection: Selection,
        allow_approximate: bool,
    ) -> Result<(f64, bool), FitError<E>> {
        let step = finite(
            1.0 / curvature,
            "computing a hybrid PG step size",
            iteration,
        )?;
        for ((input, &coefficient), &g) in self
            .input
            .iter_mut()
            .zip(&self.coefficients)
            .zip(&self.gradient)
        {
            *input = finite(
                coefficient - step * g,
                "taking a full hybrid gradient step",
                iteration,
            )?;
        }
        let working = matches!(selection, Selection::Working) && self.working.initialized;
        let zeroed = match selection {
            Selection::Working if working => self.working.zeroed.as_slice(),
            Selection::Working | Selection::Screened => self.screening.zeroed.as_slice(),
            Selection::Strong => self.strong.zeroed.as_slice(),
            Selection::Full => &[],
        };
        let approximate = allow_approximate
            && penalty.try_approximate_prox(
                &self.input,
                &self.coefficients,
                zeroed,
                step,
                &mut self.candidate,
            );
        if !approximate {
            let exact = if working || matches!(selection, Selection::Strong) {
                penalty.prox_zeroed(&self.input, zeroed, step, &mut self.candidate)
            } else if matches!(selection, Selection::Screened | Selection::Working) {
                screened_prox(
                    penalty,
                    &self.input,
                    self.screening.zero_mask(),
                    step,
                    &mut self.candidate,
                )
            } else {
                penalty.prox(&self.input, step, &mut self.candidate)
            };
            exact.map_err(|e| FitError::from_component(e, iteration))?;
        }
        let intercept = finite(
            self.intercept - step * intercept_gradient,
            "taking a hybrid intercept step",
            iteration,
        )?;
        Ok((intercept, approximate))
    }

    fn accepts<O: ProximalDesign>(
        &mut self,
        design: &mut O,
        curvature: f64,
        candidate_intercept: f64,
        iteration: usize,
    ) -> Result<bool, FitError<O::Error>> {
        let intercept_delta = finite(
            candidate_intercept - self.intercept,
            "forming a hybrid displacement",
            iteration,
        )?;
        let mut scale = intercept_delta.abs();
        for ((d, &next), &current) in self
            .direction
            .iter_mut()
            .zip(&self.candidate)
            .zip(&self.coefficients)
        {
            *d = finite(next - current, "forming a hybrid displacement", iteration)?;
            scale = scale.max(d.abs());
        }
        if scale == 0.0 {
            return Ok(true);
        }
        let intercept = intercept_delta / scale;
        let mut norm = intercept.abs();
        for d in &mut self.direction {
            *d /= scale;
            norm = norm.hypot(*d);
        }
        let limit = curvature.sqrt() * norm * (1.0 + 64.0 * f64::EPSILON);
        if let Some(accept) = self
            .gram
            .as_mut()
            .and_then(|gram| gram.accepts(&self.direction, intercept, norm, limit))
        {
            return Ok(accept);
        }
        let columns = if self.working.initialized {
            design.selected_columns()
        } else {
            None
        };
        if let Some(columns) = columns {
            columns.forward_active(&self.direction, &self.working.active, &mut self.product)?;
        } else {
            self.screening
                .forward(design, &self.direction, &mut self.product)?;
        }
        let image_norm = self
            .weights
            .image_norm(&self.product, intercept, iteration)?;
        Ok(image_norm <= limit)
    }

    fn diagnostics<'a, O: ProximalDesign>(
        &mut self,
        design: &mut O,
        datafit: impl Into<Model<'a>>,
        penalty: &P,
        curvature: f64,
        iteration: usize,
    ) -> Result<(f64, f64), FitError<O::Error>> {
        let datafit = datafit.into();
        let selection = if matches!(datafit, Model::Gaussian(_)) {
            Selection::Full
        } else {
            Selection::Screened
        };
        self.diagnostics_selected(design, datafit, penalty, curvature, iteration, selection)
    }

    fn diagnostics_selected<'a, O: ProximalDesign>(
        &mut self,
        design: &mut O,
        datafit: Model<'a>,
        penalty: &P,
        curvature: f64,
        iteration: usize,
        selection: Selection,
    ) -> Result<(f64, f64), FitError<O::Error>> {
        let mapping =
            self.mapping_selected(design, datafit, penalty, curvature, iteration, selection)?;
        let objective = finite(
            self.loss
                + penalty
                    .value(&self.coefficients)
                    .map_err(|e| FitError::from_component(e, iteration))?,
            "computing the hybrid objective",
            iteration,
        )?;
        Ok((objective, mapping))
    }

    #[allow(clippy::too_many_arguments)]
    fn mapping_selected<'a, O: ProximalDesign>(
        &mut self,
        design: &mut O,
        datafit: impl Into<Model<'a>>,
        penalty: &P,
        curvature: f64,
        iteration: usize,
        selection: Selection,
    ) -> Result<f64, FitError<O::Error>> {
        let curvature = self.reference_curvature.unwrap_or(curvature);
        let datafit = datafit.into();
        let intercept_gradient = match (selection, datafit, self.full_intercept_gradient) {
            (Selection::Full, Model::Gaussian(_), Some(gradient)) => gradient,
            _ => self.prepare_selected(design, datafit, iteration, selection)?,
        };
        self.trial_selected::<O::Error>(
            penalty,
            curvature,
            intercept_gradient,
            iteration,
            selection,
            false,
        )?;
        let mut mapping = intercept_gradient.abs();
        for (j, (&current, &candidate)) in self.coefficients.iter().zip(&self.candidate).enumerate()
        {
            let score = finite(
                (current - candidate) * curvature,
                "computing the hybrid score",
                iteration,
            )?
            .abs();
            if !matches!(selection, Selection::Working) {
                self.working.scores[j] = score;
            }
            mapping = mapping.max(score);
        }
        if matches!(selection, Selection::Full | Selection::Screened) {
            self.working.diagnostics.full_checks += 1;
        } else {
            self.working.diagnostics.restricted_checks += 1;
        }
        Ok(mapping)
    }

    fn expand_strong_set<'a, O: ProximalDesign>(
        &mut self,
        design: &mut O,
        datafit: impl Into<Model<'a>>,
        penalty: &P,
        curvature: f64,
        tolerance: f64,
        iteration: usize,
    ) -> Result<Option<f64>, FitError<O::Error>> {
        if !self.strong.prepare_check(
            &self.working,
            &self.screening.zeroed,
            self.screening.active.len(),
        ) {
            return Ok(None);
        }
        let mapping = self.mapping_selected(
            design,
            datafit,
            penalty,
            curvature,
            iteration,
            Selection::Strong,
        )?;
        Ok(self
            .working
            .add_violations(&self.strong.active, tolerance)
            .then_some(mapping))
    }
}

fn initial_curvature<M: RawColumns<f64> + lazymatrix::MatrixErrorType, V: ProximalVector, W>(
    design: &NativeDesign<M, V>,
    fit_intercept: bool,
    weights: &Weights,
    options: &HybridCoordinateDescent<W>,
) -> Result<f64, FitError<M::Error>> {
    let mut maximum = if fit_intercept {
        weights.intercept_curvature(design.matrix().nrows())
    } else {
        0.0
    };
    let mut trace = maximum;
    for j in 0..design.matrix().ncols() {
        let q = finite(
            weights.column_curvature(design.matrix().column(j)),
            "computing hybrid column curvatures",
            0,
        )?;
        maximum = maximum.max(q);
        trace = finite(trace + q, "computing a hybrid Frobenius bound", 0)?;
    }
    let value = match options.step {
        HybridStep::FixedBound => {
            // The trace bounds the largest eigenvalue of the augmented
            // averaged Hessian; a rounding guard keeps the computed bound conservative.
            let guard = 1.0
                + 16.0
                    * f64::EPSILON
                    * (design.matrix().nrows() as f64 + design.matrix().ncols() as f64 + 1.0);
            finite(trace * guard, "rounding the hybrid curvature bound", 0)?
        }
        HybridStep::Backtracking {
            initial_curvature, ..
        } => initial_curvature.unwrap_or(maximum),
    };
    Ok(if value == 0.0 { 1.0 } else { value })
}

#[cfg(test)]
fn iterate_quadratic<'a, M, V, W, P>(
    design: &mut NativeDesign<M, V>,
    datafit: Model<'a>,
    penalty: &P,
    options: &HybridCoordinateDescent<W>,
    threshold: f64,
    work: &mut Workspace<P>,
) -> Result<Progress, FitError<M::Error>>
where
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    iterate_quadratic_observed(
        design,
        datafit,
        penalty,
        options,
        QuadraticControl {
            threshold,
            fixed_working_set: false,
            gram_limit: 0,
        },
        work,
        &mut NoObserver,
    )
}

struct QuadraticControl {
    threshold: f64,
    fixed_working_set: bool,
    gram_limit: usize,
}

fn iterate_quadratic_observed<'a, M, V, W, P, T>(
    design: &mut NativeDesign<M, V>,
    datafit: Model<'a>,
    penalty: &P,
    options: &HybridCoordinateDescent<W>,
    control: QuadraticControl,
    work: &mut Workspace<P>,
    observer: &mut T,
) -> Result<Progress, FitError<M::Error>>
where
    T: SolverObserver + ?Sized,
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    let QuadraticControl {
        threshold,
        fixed_working_set,
        gram_limit,
    } = control;
    let stationarity_tolerance = options.criterion.stationarity_tolerance(threshold);
    datafit
        .validate(design.nrows())
        .map_err(|e| FitError::from_component(e, 0))?;
    if fixed_working_set {
        debug_assert!(work.working.initialized);
    } else if work.working.diagnostics.policy == WorkingSetPolicy::Auto {
        work.working
            .begin(options.working_set_policy, false, &work.coefficients);
    } else {
        work.working.begin_model(&work.coefficients);
    }
    work.weights.set(datafit.weights());
    work.state.set_weights(datafit.weights());
    work.pending.set_weights(datafit.weights());
    let curvature = initial_curvature(design, datafit.fits_intercept(), &work.weights, options)?;
    let screening_possible = penalty.screening_possible(design.ncols());
    let gram_limit = gram_limit.min(
        design
            .nrows()
            .saturating_sub(1 + usize::from(datafit.fits_intercept())),
    );
    let mut kernel = QuadraticKernel {
        design,
        datafit,
        penalty,
        options,
        work,
        observer,
        stationarity_tolerance,
        gap_threshold: threshold,
        // Convert the target objective scale to mapping units. The resulting
        // threshold only schedules checks, so it need not bound the gap.
        gap_mapping_trigger: threshold.sqrt() * curvature.sqrt(),
        progress: Progress {
            curvature,
            ..Progress::new()
        },
        since_pg: options.cluster_sweeps,
        fixed_working_set,
        gram_limit,
        screening_possible,
        next_screening: 0,
        screening_interval: options.check_every,
    };
    notify(
        kernel.observer,
        &kernel.work.coefficients,
        kernel.work.intercept,
        0,
        StepKind::Initial,
    );
    let outcome = point::solve(
        &mut kernel,
        Limits {
            iterations: options.max_iterations,
            tolerance: threshold,
            stationarity: stationarity_tolerance,
        },
    )?;
    notify(
        kernel.observer,
        &kernel.work.coefficients,
        kernel.work.intercept,
        outcome.iteration,
        StepKind::Final(outcome.termination),
    );
    Ok(Progress {
        iterations: outcome.iteration,
        objective: outcome.check.diagnostics,
        stopping_value: outcome.check.value,
        termination: outcome.termination,
        ..kernel.progress
    })
}

struct QuadraticKernel<
    's,
    'a,
    M: lazymatrix::MatrixErrorType,
    V,
    W,
    P: ReducedCoordinatePenalty,
    T: ?Sized,
> {
    design: &'s mut NativeDesign<M, V>,
    datafit: Model<'a>,
    penalty: &'s P,
    options: &'s HybridCoordinateDescent<W>,
    work: &'s mut Workspace<P>,
    observer: &'s mut T,
    stationarity_tolerance: f64,
    gap_threshold: f64,
    gap_mapping_trigger: f64,
    progress: Progress,
    since_pg: usize,
    fixed_working_set: bool,
    gram_limit: usize,
    screening_possible: bool,
    next_screening: usize,
    screening_interval: usize,
}

impl<M: lazymatrix::MatrixErrorType, V, W, P: ReducedCoordinatePenalty, T: ?Sized>
    QuadraticKernel<'_, '_, M, V, W, P, T>
{
    fn screening_due(&self, iteration: usize) -> bool {
        self.options.screening && self.screening_possible && iteration >= self.next_screening
    }
}

impl<M, V, W, P, T> Kernel for QuadraticKernel<'_, '_, M, V, W, P, T>
where
    T: SolverObserver + ?Sized,
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    type Error = FitError<M::Error>;
    type Diagnostics = f64;

    const RESTRICTED_PROGRESS_FRACTION: f64 = point::COORDINATE_PROGRESS_FRACTION;

    fn full_check_due(&self, iteration: usize, moved: bool) -> bool {
        if self.fixed_working_set && !moved {
            return true;
        }
        (self.fixed_working_set || self.work.working.active.len() == self.work.coefficients.len())
            && iteration % self.options.check_every == 0
    }

    fn check_full(&mut self, iteration: usize) -> Result<Check<f64>, Self::Error> {
        let had_gram = self.work.gram.is_some();
        let (objective, mapping) = if self.fixed_working_set {
            self.work.diagnostics_selected(
                self.design,
                self.datafit,
                self.penalty,
                self.progress.curvature,
                iteration,
                Selection::Working,
            )?
        } else {
            self.work.diagnostics(
                self.design,
                self.datafit,
                self.penalty,
                self.progress.curvature,
                iteration,
            )?
        };
        if had_gram && self.work.gram.is_none() {
            self.since_pg = self.options.cluster_sweeps;
        }
        let value = match self.datafit {
            Model::Gaussian(original) if self.options.criterion.uses_gap() => {
                let near_target =
                    self.gap_mapping_trigger > 0.0 && mapping <= self.gap_mapping_trigger;
                if iteration == self.options.max_iterations
                    || self.screening_due(iteration)
                    || self.progress.diagnostic_checks % GAP_CHECK_PERIOD == 0
                    || near_target
                {
                    let gap = self
                        .work
                        .screening
                        .certify(
                            self.design,
                            &original,
                            self.penalty,
                            &self.work.coefficients,
                            &self.work.product,
                            objective,
                            iteration,
                            self.options.screening,
                        )?
                        .ok_or_else(|| gap_unavailable("HybridCoordinateDescent"))?;
                    if near_target && gap > self.gap_threshold {
                        self.gap_mapping_trigger = 0.5 * mapping;
                    }
                    gap
                } else {
                    // This check can update the working set, but a finite
                    // certified gap is required to stop or return a fit.
                    f64::INFINITY
                }
            }
            _ => mapping,
        };
        self.progress.diagnostic_checks += 1;
        Ok(Check {
            value,
            stationarity: mapping,
            diagnostics: objective,
        })
    }

    fn update_set(
        &mut self,
        check: &Check<f64>,
        context: CheckContext,
    ) -> Result<bool, Self::Error> {
        if self.fixed_working_set {
            return Ok(false);
        }
        let finished = context.termination.is_some();
        let iteration = context.iteration;
        let check_screening = self.screening_due(iteration) || (self.options.screening && finished);
        let work = &mut *self.work;
        if let Model::Gaussian(original) = self.datafit {
            if check_screening {
                let changed = if self.options.criterion.uses_gap() {
                    !finished
                        && work
                            .screening
                            .screen(self.penalty, &work.coefficients, iteration)?
                } else {
                    work.screening.check(
                        self.design,
                        &original,
                        self.penalty,
                        &work.coefficients,
                        &work.product,
                        check.diagnostics,
                        iteration,
                        !finished,
                    )?
                };
                if changed {
                    self.since_pg = self.options.cluster_sweeps;
                }
                self.next_screening = iteration.saturating_add(self.screening_interval);
                self.screening_interval = self.screening_interval.saturating_mul(2);
            }
        }
        let (changed, seeded) = work.working.select_after_check(
            &work.coefficients,
            &work.screening.zeroed,
            &work.strong,
            context,
            self.stationarity_tolerance,
        );
        work.discard_uncovered_factor(self.design.nrows());
        work.pending.set_screened(&work.working.zeroed);
        if finished {
            // Record the partition at the returned coefficients, including an
            // initially optimal point that did not take any updates.
            if let Some(gram) = &mut work.gram {
                gram.refresh_residual::<false>(&work.coefficients, work.intercept);
                if !compact_succeeded(
                    work.pending.rebuild(
                        &gram.matrix(),
                        &work.coefficients,
                        gram.residual(),
                        self.penalty,
                        iteration,
                    ),
                    iteration,
                )? {
                    work.gram = None;
                    work.reset_partitions(self.design.nrows());
                }
            }
            if work.gram.is_none() {
                work.pending.rebuild(
                    self.design.matrix(),
                    &work.coefficients,
                    &work.residual,
                    self.penalty,
                    iteration,
                )?;
            }
        } else {
            work.state.set_screened(&work.working.zeroed);
            if changed {
                self.since_pg = self.options.cluster_sweeps;
            }
        }
        Ok(!seeded && work.working.diagnostics.policy == WorkingSetPolicy::EverActive)
    }

    fn expand_strong(&mut self, iteration: usize) -> Result<Option<f64>, Self::Error> {
        let mapping = self.work.expand_strong_set(
            self.design,
            self.datafit,
            self.penalty,
            self.progress.curvature,
            self.stationarity_tolerance,
            iteration,
        )?;
        if mapping.is_some() {
            self.work.discard_uncovered_factor(self.design.nrows());
            self.work.state.set_screened(&self.work.working.zeroed);
            self.work.pending.set_screened(&self.work.working.zeroed);
            self.since_pg = self.options.cluster_sweeps;
        }
        Ok(mapping)
    }

    fn check_working(&mut self, iteration: usize, moved: bool) -> Result<Option<f64>, Self::Error> {
        let work = &mut *self.work;
        let due = iteration % self.options.check_every == 0 || !moved;
        if !self.fixed_working_set && work.working.active.len() < work.coefficients.len() && due {
            work.mapping_selected(
                self.design,
                self.datafit,
                self.penalty,
                self.progress.curvature,
                iteration,
                Selection::Working,
            )
            .map(Some)
        } else {
            Ok(None)
        }
    }

    fn advance(&mut self, iteration: usize) -> Result<bool, Self::Error> {
        let design = &mut *self.design;
        let work = &mut *self.work;
        let datafit = self.datafit;
        let penalty = self.penalty;
        let options = self.options;
        let gram_pending = work.gram.is_none()
            && (work.can_factor_full(self.gram_limit) || work.can_factor_working(self.gram_limit));
        let previous_intercept = work.intercept;
        work.direction.copy_from_slice(&work.coefficients);
        let moved_step;
        if self.since_pg == options.cluster_sweeps {
            let intercept_gradient = work.prepare(design, datafit, iteration)?;
            let max_backtracks = match options.step {
                HybridStep::Backtracking { max_backtracks, .. } => max_backtracks,
                HybridStep::FixedBound => 0,
            };
            let mut trial_curvature = self.progress.curvature;
            let mut accepted = None;
            for attempt in 0..=max_backtracks {
                let trial = work.trial_selected::<M::Error>(
                    penalty,
                    trial_curvature,
                    intercept_gradient,
                    iteration,
                    Selection::Working,
                    true,
                );
                match trial {
                    Ok((candidate_intercept, approximate)) => {
                        if matches!(options.step, HybridStep::FixedBound)
                            || work.accepts(
                                design,
                                trial_curvature,
                                candidate_intercept,
                                iteration,
                            )?
                        {
                            accepted = Some((candidate_intercept, approximate));
                            break;
                        }
                    }
                    Err(error) => {
                        if !matches!(error, FitError::NumericalFailure { .. })
                            || attempt == max_backtracks
                        {
                            return Err(error);
                        }
                    }
                }
                if attempt < max_backtracks {
                    trial_curvature = finite(
                        trial_curvature * 2.0,
                        "increasing hybrid PG curvature",
                        iteration,
                    )?;
                    self.progress.backtracks += 1;
                }
            }
            let Some((candidate_intercept, approximate)) = accepted else {
                return Err(FitError::LineSearchFailure {
                    iteration,
                    step: 1.0 / trial_curvature,
                });
            };
            moved_step =
                candidate_intercept != work.intercept || work.candidate != work.coefficients;
            work.working.diagnostics.feature_visits += work.working.active.len();
            // The first sweep can build its partition directly on compact
            // rows. A PG-only fit can defer the partition to final reporting.
            if !gram_pending {
                work.rebuild_candidate(design, datafit, penalty, candidate_intercept, iteration)?;
                std::mem::swap(&mut work.state, &mut work.pending);
            }
            std::mem::swap(&mut work.coefficients, &mut work.candidate);
            work.intercept = candidate_intercept;
            self.progress.curvature = trial_curvature;
            self.progress.pg_steps += 1;
            self.progress.approximate_prox_steps += usize::from(approximate);
            self.since_pg = 0;
            notify(
                self.observer,
                &work.coefficients,
                work.intercept,
                iteration + 1,
                StepKind::ProximalGradient,
            );
        } else {
            if gram_pending {
                work.start_gram_sweeps(design, datafit, penalty, iteration, self.gram_limit)?;
            }
            work.sweep(design, datafit, penalty, iteration, self.observer)?;
            work.full_intercept_gradient = None;
            moved_step =
                previous_intercept != work.intercept || work.direction != work.coefficients;
            let (features, blocks) = work.state.sweep_visits();
            work.working.diagnostics.feature_visits += features;
            work.working.diagnostics.block_visits += blocks;
            self.progress.coordinate_sweeps += 1;
            self.since_pg += 1;
            notify(
                self.observer,
                &work.coefficients,
                work.intercept,
                iteration + 1,
                StepKind::CoordinateSweep,
            );
        }
        work.working.record(&work.coefficients);
        Ok(moved_step)
    }
}

struct Progress {
    iterations: usize,
    objective: f64,
    stopping_value: f64,
    curvature: f64,
    termination: Termination,
    pg_steps: usize,
    approximate_prox_steps: usize,
    coordinate_sweeps: usize,
    diagnostic_checks: usize,
    backtracks: usize,
}

impl Progress {
    fn new() -> Self {
        Self {
            iterations: 0,
            objective: 0.0,
            stopping_value: 0.0,
            curvature: 0.0,
            termination: Termination::IterationLimit,
            pg_steps: 0,
            approximate_prox_steps: 0,
            coordinate_sweeps: 0,
            diagnostic_checks: 0,
            backtracks: 0,
        }
    }

    fn finish<P: ReducedCoordinatePenalty, V>(
        self,
        work: &Workspace<P>,
        options: &HybridCoordinateDescent<V>,
        threshold: f64,
    ) -> Solution {
        Solution {
            proximal: ProximalSolution {
                coefficients: work.coefficients.clone(),
                intercept: work.intercept,
                termination: self.termination,
                iterations: self.iterations,
                approximate_prox_steps: self.approximate_prox_steps,
                objective: self.objective,
                stopping_criterion: options.criterion,
                stopping_value: self.stopping_value,
                stopping_threshold: threshold,
                step: 1.0 / self.curvature,
                certificate: work.screening.certificate_owned(),
                screening: work.screening.diagnostics(),
                working_set: work.working.diagnostics.clone(),
            },
            labels: work.pending.labels().to_vec(),
            values: work.pending.values(),
            pg_steps: self.pg_steps,
            coordinate_sweeps: self.coordinate_sweeps,
            diagnostic_checks: self.diagnostic_checks,
            backtracks: self.backtracks,
            step_policy: options.step,
            outer_iterations: 0,
            outer_backtracks: 0,
            working_set: work.working.diagnostics.clone(),
        }
    }
}

#[cfg(test)]
fn iterate<M, V, W, P>(
    design: &mut NativeDesign<M, V>,
    datafit: Gaussian<'_>,
    penalty: &P,
    options: &HybridCoordinateDescent<W>,
    threshold: f64,
    work: &mut Workspace<P>,
) -> Result<Solution, FitError<M::Error>>
where
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    iterate_observed(
        design,
        datafit,
        PathPoint::single(penalty),
        options,
        threshold,
        work,
        &mut NoObserver,
    )
}

fn iterate_observed<M, V, W, P, T>(
    design: &mut NativeDesign<M, V>,
    datafit: Gaussian<'_>,
    path_point: PathPoint<'_, P>,
    options: &HybridCoordinateDescent<W>,
    threshold: f64,
    work: &mut Workspace<P>,
    observer: &mut T,
) -> Result<Solution, FitError<M::Error>>
where
    T: SolverObserver + ?Sized,
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    let penalty = path_point.penalty;
    if !path_point.on_path {
        work.full_intercept_gradient = None;
    }
    work.working.begin(
        options.working_set_policy,
        path_point.on_path,
        &work.coefficients,
    );
    work.screening.reset();
    work.state.set_screened(&work.screening.zeroed);
    work.pending.set_screened(&work.screening.zeroed);
    work.strong
        .begin(&path_point, work.working.diagnostics.policy, &work.gradient);
    let progress = iterate_quadratic_observed(
        design,
        datafit.into(),
        penalty,
        options,
        QuadraticControl {
            threshold,
            fixed_working_set: false,
            gram_limit: options.gram_limit::<P>(path_point.on_path),
        },
        work,
        observer,
    )?;
    Ok(progress.finish(work, options, threshold))
}
