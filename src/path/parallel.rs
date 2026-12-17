use std::collections::VecDeque;
use std::ops::Range;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use lazymatrix::{ColumnStats, RawColumns};
use rayon::ScopeFifo;

use super::coordinate::{null_gradient, validate_explicit, validate_penalties};
use super::{PathPoint, PathProgress};
use crate::error::invalid;
use crate::problem::Prepared;
use crate::solver::coordinate::{
    Solution, WarmStart, Workspace, solve_anchor, solve_with_workspace,
};
use crate::solver::gram::GramKernel;
use crate::{
    CoordinateDescent, FitError, Gaussian, L1, LassoFit, PathFit, PathOptions, PathPenalty,
    PathSolver, PenalizedProblem, PenaltyMaximum, Problem, RegularizationPathSolver, Solver,
    StoppingCriterion, Termination,
};

/// Coarse anchors for Gaussian lasso paths on the active Rayon pool.
///
/// Refiners fit intervals to the solver's requested tolerance. An idle refiner
/// can take the latter half of an unfinished interval. Use
/// `rayon::ThreadPool::install` to set the worker budget.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct ParallelPathOptions {
    anchor_stride: usize,
    coarse_tolerance: f64,
}

impl ParallelPathOptions {
    /// Use anchors eight points apart with a coarse tolerance of `1e-2`.
    pub fn new() -> Self {
        Self {
            anchor_stride: 8,
            coarse_tolerance: 1e-2,
        }
    }

    /// Set the positive number of points between consecutive anchors.
    pub fn anchor_stride(mut self, stride: usize) -> Self {
        self.anchor_stride = stride;
        self
    }

    /// Set the positive, finite minimum relative gap tolerance or absolute KKT
    /// tolerance for anchor fits. Refiners use the solver's own criterion.
    pub fn coarse_tolerance(mut self, tolerance: f64) -> Self {
        self.coarse_tolerance = tolerance;
        self
    }

    pub(crate) fn validate<E>(&self) -> Result<(), FitError<E>> {
        if self.anchor_stride == 0 {
            return Err(invalid("anchor_stride must be strictly positive"));
        }
        if !self.coarse_tolerance.is_finite() || self.coarse_tolerance <= 0.0 {
            return Err(invalid(
                "coarse_tolerance must be finite and strictly positive",
            ));
        }
        Ok(())
    }

    fn anchor_solver(&self, solver: CoordinateDescent, penalty: L1) -> CoordinateDescent {
        let criterion = match solver.criterion(penalty) {
            StoppingCriterion::DualityGap { absolute, relative } => StoppingCriterion::DualityGap {
                absolute,
                relative: relative.max(self.coarse_tolerance),
            },
            StoppingCriterion::KktViolation { absolute } => {
                StoppingCriterion::kkt_violation(absolute.max(self.coarse_tolerance))
            }
            StoppingCriterion::ProximalGradientMapping { .. } => {
                unreachable!("validated criterion")
            }
        };
        solver.terminate_on(criterion)
    }
}

impl Default for ParallelPathOptions {
    fn default() -> Self {
        Self::new()
    }
}

/// Gaussian lasso coordinate descent with parallel path scheduling.
#[derive(Clone, Copy, Debug)]
pub struct ParallelCoordinateDescent<'a> {
    solver: &'a CoordinateDescent,
    options: &'a ParallelPathOptions,
}

impl CoordinateDescent {
    /// Use the active Rayon pool when fitting a Gaussian lasso path.
    pub fn parallel_paths<'a>(
        &'a self,
        options: &'a ParallelPathOptions,
    ) -> ParallelCoordinateDescent<'a> {
        ParallelCoordinateDescent {
            solver: self,
            options,
        }
    }
}

impl<M> Solver<Problem<&M, Gaussian<'_>>, L1> for ParallelCoordinateDescent<'_>
where
    M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
{
    type Fit = LassoFit;
    type Error = FitError<M::Error>;

    fn solve(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        penalty: &L1,
    ) -> Result<Self::Fit, Self::Error> {
        self.solver.solve(problem, penalty)
    }
}

impl<M> PathSolver<Problem<&M, Gaussian<'_>>, L1> for ParallelCoordinateDescent<'_>
where
    M: RawColumns<f64> + ColumnStats<f64> + Sync + ?Sized,
{
    type Fit = LassoFit;
    type Error = FitError<M::Error>;

    fn solve_path(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        penalties: Vec<L1>,
    ) -> Result<PathFit<LassoFit, L1>, Self::Error> {
        let spare = SpareWorkers::new(rayon::current_num_threads() - 1);
        problem.fit_intervals(self.solver, penalties, self.options, &spare)
    }
}

impl<M, P> RegularizationPathSolver<Problem<&M, Gaussian<'_>>, P> for ParallelCoordinateDescent<'_>
where
    M: RawColumns<f64> + ColumnStats<f64> + Sync + ?Sized,
    P: PathPenalty<AtStrength = L1>,
{
    type Fit = LassoFit;
    type Penalty = L1;
    type Error = FitError<M::Error>;

    fn maximum_penalty(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        template: &P,
    ) -> Result<PenaltyMaximum, Self::Error> {
        self.solver.maximum_penalty(problem, template)
    }

    fn solve_regularization_path(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        template: &P,
        options: &PathOptions,
    ) -> Result<PathFit<LassoFit, L1>, Self::Error> {
        let spare = SpareWorkers::new(rayon::current_num_threads() - 1);
        problem.fit_regularization_intervals(self.solver, template, options, self.options, &spare)
    }
}

impl<M, P> PenalizedProblem<&M, Gaussian<'_>, P>
where
    M: RawColumns<f64> + ColumnStats<f64> + Sync + ?Sized,
{
    /// Fit explicit lasso strengths in caller order with the interval pool.
    ///
    /// Available with the `parallel` Cargo feature. Short paths and single-worker
    /// pools use serial fitting. Finite iteration-limit fits remain in the path.
    ///
    /// # Errors
    /// Returns invalid options, input failures, or numerical errors without a partial path.
    pub fn fit_path_parallel_with(
        &self,
        solver: &CoordinateDescent,
        penalties: Vec<L1>,
        parallel: &ParallelPathOptions,
    ) -> Result<PathFit<LassoFit, L1>, FitError<M::Error>> {
        self.fit_path_with(&solver.parallel_paths(parallel), penalties)
    }
}

impl<M> Problem<&M, Gaussian<'_>>
where
    M: RawColumns<f64> + ColumnStats<f64> + Sync + ?Sized,
{
    pub(crate) fn fit_intervals(
        &self,
        solver: &CoordinateDescent,
        penalties: Vec<L1>,
        parallel: &ParallelPathOptions,
        spare: &SpareWorkers,
    ) -> Result<PathFit<LassoFit, L1>, FitError<M::Error>> {
        parallel.validate()?;
        if penalties.len() < 2 || spare.capacity == 0 {
            return solver.solve_path(self, penalties);
        }
        validate_explicit(solver, self, &penalties)?;
        let prepared = self.prepare(self.datafit().fits_intercept())?;
        let pool = IntervalPool::new(
            &prepared,
            *self.datafit(),
            &penalties,
            *solver,
            *parallel,
            spare,
            None,
        )?;
        let (solutions, _) = pool.run().map_err(path_error)?;
        let preprocessing = prepared.into_preprocessing();
        let fits = solutions
            .into_iter()
            .map(|solution| LassoFit::from_solution(solution, preprocessing.clone()))
            .collect::<Result<_, _>>()?;
        Ok(PathFit::explicit(fits, penalties))
    }
}

impl<M> PenalizedProblem<&M, Gaussian<'_>, L1>
where
    M: RawColumns<f64> + ColumnStats<f64> + Sync + ?Sized,
{
    /// Generate and fit a Gaussian lasso path with the interval pool.
    ///
    /// Available with the `parallel` Cargo feature. Early stopping follows
    /// `options` in strength order, including when later fits finish first.
    ///
    /// # Errors
    /// Returns invalid options, input failures, or numerical errors without a partial path.
    pub fn fit_regularization_path_parallel_with(
        &self,
        solver: &CoordinateDescent,
        options: &PathOptions,
        parallel: &ParallelPathOptions,
    ) -> Result<PathFit<LassoFit, L1>, FitError<M::Error>> {
        self.fit_regularization_path_with(&solver.parallel_paths(parallel), options)
    }
}

impl<M> Problem<&M, Gaussian<'_>>
where
    M: RawColumns<f64> + ColumnStats<f64> + Sync + ?Sized,
{
    pub(crate) fn fit_regularization_intervals<P: PathPenalty<AtStrength = L1>>(
        &self,
        solver: &CoordinateDescent,
        template: &P,
        options: &PathOptions,
        parallel: &ParallelPathOptions,
        spare: &SpareWorkers,
    ) -> Result<PathFit<LassoFit, L1>, FitError<M::Error>> {
        parallel.validate()?;
        if options.nlambda < 2 || spare.capacity == 0 {
            return solver.solve_regularization_path(self, template, options);
        }
        options.validate()?;
        solver.validate(solver.criterion(L1::new(1.0)))?;
        let datafit = *self.datafit();
        datafit.validate(self.design().nrows())?;
        let prepared = self.prepare(datafit.fits_intercept())?;
        let gradient = null_gradient(&prepared.matrix, datafit)?;
        let mut sequence = options
            .sequence(
                template,
                &gradient,
                prepared.matrix.nrows(),
                prepared.matrix.ncols(),
            )
            .map_err(|error| FitError::from_component(error, 0))?;
        validate_penalties(solver, &sequence.penalties)?;
        let null = super::null_deviance(self.datafit(), prepared.matrix.nrows())?;
        let progress = PathProgress::new(options, null, sequence.penalties.len())?;
        let pool = IntervalPool::new(
            &prepared,
            datafit,
            &sequence.penalties,
            *solver,
            *parallel,
            spare,
            Some(progress),
        )?;
        let (solutions, progress) = pool.run().map_err(path_error)?;
        sequence.finish(progress.expect("automatic path progress"));
        let preprocessing = prepared.into_preprocessing();
        let fits = solutions
            .into_iter()
            .map(|solution| LassoFit::from_solution(solution, preprocessing.clone()))
            .collect::<Result<_, _>>()?;
        Ok(PathFit::automatic(fits, sequence))
    }
}

fn path_error<E>(error: FitError) -> FitError<E> {
    let iteration = match error {
        FitError::NumericalFailure { iteration, .. } => iteration,
        _ => 0,
    };
    FitError::from_component(error, iteration)
}

/// Permits for extra refiners across paths on the same Rayon pool. Each path
/// can always make progress with its own primary worker.
pub(crate) struct SpareWorkers {
    capacity: usize,
    available: AtomicUsize,
    remaining_folds: AtomicUsize,
}

impl SpareWorkers {
    pub(crate) fn new(count: usize) -> Self {
        Self {
            capacity: count,
            available: AtomicUsize::new(count),
            remaining_folds: AtomicUsize::new(0),
        }
    }

    pub(crate) fn for_folds(folds: usize) -> Self {
        let workers = rayon::current_num_threads();
        Self {
            capacity: workers.saturating_sub(1),
            available: AtomicUsize::new(workers.saturating_sub(folds)),
            remaining_folds: AtomicUsize::new(folds),
        }
    }

    pub(crate) fn fold_finished(&self) {
        // A queued fold takes the worker before any interval refiners do.
        if self.remaining_folds.fetch_sub(1, Relaxed) <= self.capacity + 1 {
            self.available.fetch_add(1, Relaxed);
        }
    }

    fn acquire(&self) -> Option<Permit<'_>> {
        let mut available = self.available.load(Relaxed);
        while let Some(remaining) = available.checked_sub(1) {
            match self
                .available
                .compare_exchange_weak(available, remaining, Relaxed, Relaxed)
            {
                Ok(_) => return Some(Permit(self)),
                Err(current) => available = current,
            }
        }
        None
    }
}

struct Permit<'a>(&'a SpareWorkers);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        self.0.available.fetch_add(1, Relaxed);
    }
}

enum Refiner<'a> {
    Primary,
    Spare { _permit: Permit<'a> },
}

struct Interval {
    indices: Range<usize>,
    seed: WarmStart,
    previous: Option<L1>,
}

fn midpoint(remaining: &Range<usize>) -> Option<usize> {
    (remaining.len() >= 2).then(|| remaining.start + remaining.len().div_ceil(2))
}

struct Producer {
    work: Workspace,
    next: usize,
    previous: Option<L1>,
}

type FittedPoint = Result<(Solution, Option<f64>), FitError>;

struct Schedule {
    ready: VecDeque<Interval>,
    reusable: Vec<Workspace>,
    producer: Option<Producer>,
    primary_busy: bool,
    completed: Vec<Option<FittedPoint>>,
    prefix: Vec<Solution>,
    cutoff: usize,
    progress: Option<PathProgress>,
    error: Option<FitError>,
}

impl Schedule {
    fn publish(&mut self, index: usize, point: FittedPoint) {
        if index >= self.cutoff {
            return;
        }
        if point.is_err() {
            self.cutoff = index + 1;
        }
        debug_assert!(index >= self.prefix.len() && self.completed[index].is_none());
        self.completed[index] = Some(point);
        while self.prefix.len() < self.cutoff {
            let Some(point) = self.completed[self.prefix.len()].take() else {
                break;
            };
            let point = point.and_then(|(solution, deviance)| {
                let stop = match &mut self.progress {
                    Some(progress) => progress.record(deviance, solution.termination)?,
                    None => false,
                };
                Ok((solution, stop))
            });
            match point {
                Ok((solution, stop)) => {
                    self.prefix.push(solution);
                    if stop {
                        self.cutoff = self.prefix.len();
                    }
                }
                Err(error) => {
                    self.error = Some(error);
                    self.cutoff = self.prefix.len();
                }
            }
        }
        // Jobs already running check the cutoff before their next point.
        if self.cutoff < self.completed.len() {
            self.ready.retain(|job| job.indices.start < self.cutoff);
        }
    }
}

struct IntervalPool<'a, M> {
    prepared: &'a Prepared<M>,
    gram_kernel: Option<GramKernel<M>>,
    datafit: Gaussian<'a>,
    penalties: &'a [L1],
    solver: CoordinateDescent,
    parallel: ParallelPathOptions,
    spare: &'a SpareWorkers,
    template: Workspace,
    schedule: Mutex<Schedule>,
}

impl<'a, M: RawColumns<f64> + Sync> IntervalPool<'a, M> {
    fn new(
        prepared: &'a Prepared<M>,
        datafit: Gaussian<'a>,
        penalties: &'a [L1],
        solver: CoordinateDescent,
        parallel: ParallelPathOptions,
        spare: &'a SpareWorkers,
        progress: Option<PathProgress>,
    ) -> Result<Self, crate::error::NumericalFailure> {
        let solver = solver.for_path(
            prepared.matrix.nrows(),
            prepared.matrix.ncols(),
            penalties.len(),
        );
        let template = Workspace::new(&prepared.matrix, datafit, &solver)?;
        let count = penalties.len();
        let schedule = Schedule {
            ready: VecDeque::new(),
            reusable: Vec::new(),
            producer: Some(Producer {
                work: template.fork(),
                next: 0,
                previous: None,
            }),
            primary_busy: false,
            completed: (0..count).map(|_| None).collect(),
            prefix: Vec::with_capacity(count),
            cutoff: count,
            progress,
            error: None,
        };
        Ok(Self {
            prepared,
            // Interval workers can wait on the shared Gram cache. Its builder
            // must finish without waiting for work from the same Rayon pool.
            gram_kernel: prepared.gram_kernel.map(GramKernel::serial),
            datafit,
            penalties,
            solver,
            parallel,
            spare,
            template,
            schedule: Mutex::new(schedule),
        })
    }

    fn run(self) -> Result<(Vec<Solution>, Option<PathProgress>), FitError> {
        rayon::scope_fifo(|scope| {
            self.dispatch(scope, &mut self.schedule.lock().unwrap());
        });
        let schedule = self.schedule.into_inner().unwrap();
        if let Some(error) = schedule.error {
            return Err(error);
        }
        assert_eq!(
            schedule.prefix.len(),
            schedule.cutoff,
            "incomplete interval path"
        );
        Ok((schedule.prefix, schedule.progress))
    }

    fn anchor_ready(&self, schedule: &Schedule) -> bool {
        // Bound both queued anchors and speculative fits ahead of the checked prefix.
        let window = self
            .parallel
            .anchor_stride
            .saturating_mul(self.spare.capacity + 1);
        schedule.producer.as_ref().is_some_and(|producer| {
            producer.next < schedule.cutoff
                && producer.next < schedule.prefix.len().saturating_add(window)
        })
    }

    fn reserve_refiner(&self, schedule: &mut Schedule) -> Option<Refiner<'a>> {
        // The primary can refine when there is no eligible anchor to produce.
        if !schedule.primary_busy && !self.anchor_ready(schedule) {
            schedule.primary_busy = true;
            return Some(Refiner::Primary);
        }
        self.spare
            .acquire()
            .map(|permit| Refiner::Spare { _permit: permit })
    }

    fn dispatch<'scope>(&'scope self, scope: &ScopeFifo<'scope>, schedule: &mut Schedule) {
        if !schedule.primary_busy && self.anchor_ready(schedule) {
            let producer = schedule.producer.take().expect("ready producer");
            schedule.primary_busy = true;
            scope.spawn_fifo(move |scope| self.produce(scope, producer));
        }
        while !schedule.ready.is_empty() {
            let Some(refiner) = self.reserve_refiner(schedule) else {
                break;
            };
            let job = schedule.ready.pop_front().expect("ready interval");
            self.spawn_refiner(scope, schedule, refiner, job);
        }
    }

    fn produce<'scope>(&'scope self, scope: &ScopeFifo<'scope>, mut producer: Producer) {
        let start = producer.next;
        let last = self.penalties.len() - 1;
        let end = if start == last {
            self.penalties.len()
        } else {
            start.saturating_add(self.parallel.anchor_stride).min(last)
        };
        let penalty = &self.penalties[start];
        let solver = self.parallel.anchor_solver(self.solver, *penalty);
        let point = PathPoint {
            penalty,
            previous: producer.previous.as_ref(),
            on_path: true,
        };
        producer.previous = match solve_anchor(
            &self.prepared.matrix,
            self.gram_kernel,
            self.datafit,
            point,
            &solver,
            &mut producer.work,
        ) {
            Ok(termination) => (termination == Termination::Converged).then_some(*penalty),
            Err(_) => {
                producer.work.reset_to_null(&self.template);
                None
            }
        };
        let job = Interval {
            indices: start..end,
            seed: producer.work.seed(),
            previous: None,
        };
        producer.next = end;
        let mut schedule = self.schedule.lock().unwrap();
        if start < schedule.cutoff {
            schedule.ready.push_back(job);
        }
        schedule.producer = (end < schedule.cutoff).then_some(producer);
        schedule.primary_busy = false;
        self.dispatch(scope, &mut schedule);
    }

    fn spawn_refiner<'scope>(
        &'scope self,
        scope: &ScopeFifo<'scope>,
        schedule: &mut Schedule,
        refiner: Refiner<'a>,
        job: Interval,
    ) {
        let work = schedule.reusable.pop();
        scope.spawn_fifo(move |scope| self.refine(scope, refiner, job, work));
    }

    fn refine<'scope>(
        &'scope self,
        scope: &ScopeFifo<'scope>,
        refiner: Refiner<'a>,
        job: Interval,
        work: Option<Workspace>,
    ) {
        let mut work = work.unwrap_or_else(|| self.template.fork());
        work.install(&job.seed);
        drop(job.seed);
        let mut remaining = job.indices;
        let mut previous = job.previous;
        let mut schedule = self.schedule.lock().unwrap();
        let track_deviance = schedule.progress.is_some();
        while let Some(index) = remaining.next() {
            if index >= schedule.cutoff {
                break;
            }
            drop(schedule);
            let penalty = &self.penalties[index];
            let point = PathPoint {
                penalty,
                previous: previous.as_ref(),
                on_path: true,
            };
            let result = solve_with_workspace(
                &self.prepared.matrix,
                self.gram_kernel,
                self.datafit,
                point,
                &self.solver,
                &mut work,
            )
            .and_then(|solution| {
                let deviance = track_deviance.then(|| work.deviance()).transpose()?;
                Ok((solution, deviance))
            });
            previous = result.as_ref().ok().and_then(|(solution, _)| {
                (solution.termination == Termination::Converged).then_some(*penalty)
            });
            schedule = self.schedule.lock().unwrap();
            schedule.publish(index, result.map_err(FitError::from));
            self.dispatch(scope, &mut schedule);
            remaining.end = remaining.end.min(schedule.cutoff);
            if schedule.ready.is_empty() {
                if let Some(cut) = midpoint(&remaining) {
                    if let Some(child) = self.reserve_refiner(&mut schedule) {
                        let indices = cut..remaining.end;
                        remaining.end = cut;
                        let reusable = schedule.reusable.pop();
                        drop(schedule);
                        let job = Interval {
                            indices,
                            seed: work.seed(),
                            previous,
                        };
                        scope.spawn_fifo(move |scope| self.refine(scope, child, job, reusable));
                        schedule = self.schedule.lock().unwrap();
                    }
                }
            }
        }
        schedule.reusable.push(work);
        if matches!(refiner, Refiner::Primary) {
            schedule.primary_busy = false;
        }
        drop(refiner);
        self.dispatch(scope, &mut schedule);
    }
}

#[cfg(test)]
mod tests {
    use super::{SpareWorkers, midpoint};

    #[test]
    fn midpoint_handoff_partitions_the_unsolved_suffix() {
        assert_eq!(midpoint(&(4..4)), None);
        assert_eq!(midpoint(&(4..5)), None);
        for (remaining, cut) in [(4..10, 7), (4..11, 8), (9..11, 10)] {
            assert_eq!(midpoint(&remaining), Some(cut));
            let original: Vec<_> = (0..remaining.start).chain(remaining.clone()).collect();
            let after_split: Vec<_> = (0..cut).chain(cut..remaining.end).collect();
            assert_eq!(original, after_split);
        }
    }

    #[test]
    fn early_stopping_discards_a_later_failure() {
        use super::{PathProgress, Schedule, Solution};
        use crate::{PathOptions, StoppingCriterion, Termination, error::invalid};

        let options = PathOptions::new()
            .min_points(2)
            .deviance_ratio_tolerance(0.5);
        let mut schedule = Schedule {
            ready: Default::default(),
            reusable: Vec::new(),
            producer: None,
            primary_busy: false,
            completed: (0..5).map(|_| None).collect(),
            prefix: Vec::new(),
            cutoff: 5,
            progress: Some(
                PathProgress::new::<std::convert::Infallible>(&options, Some(1.0), 5).unwrap(),
            ),
            error: None,
        };
        let fit = |deviance| {
            Ok((
                Solution {
                    coefficients: Vec::new(),
                    intercept: 0.0,
                    termination: Termination::Converged,
                    iterations: 0,
                    objective: 0.0,
                    kkt_violation: 0.0,
                    dual_certificate: Vec::new(),
                    dual_objective: 0.0,
                    duality_gap: 0.0,
                    reference_loss: 0.5,
                    stopping_criterion: StoppingCriterion::duality_gap(1e-6),
                    stopping_value: 0.0,
                    stopping_threshold: 5e-7,
                    working_set: Default::default(),
                },
                Some(deviance),
            ))
        };
        schedule.publish(3, Err(invalid("later fit failed")));
        schedule.publish(1, fit(0.25));
        assert!(schedule.prefix.is_empty());
        assert_eq!(schedule.cutoff, 4);
        schedule.publish(0, fit(1.0));
        assert_eq!(schedule.prefix.len(), 2);
        assert_eq!(schedule.cutoff, 2);
        assert!(schedule.error.is_none());
    }

    #[test]
    fn fold_reservations_release_spare_permits() {
        for (workers, folds, spare) in [(2, 3, 0), (3, 3, 0), (5, 3, 2)] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap()
                .install(|| {
                    let budget = SpareWorkers::for_folds(folds);
                    let permits: Vec<_> = (0..spare).map(|_| budget.acquire().unwrap()).collect();
                    assert!(budget.acquire().is_none());
                    drop(permits);
                    for remaining in (1..folds).rev() {
                        budget.fold_finished();
                        let permits: Vec<_> = (0..workers.saturating_sub(remaining))
                            .map(|_| budget.acquire().unwrap())
                            .collect();
                        assert!(budget.acquire().is_none());
                        drop(permits);
                    }
                });
        }
    }
}
