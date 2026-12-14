//! Logistic globalization around reusable weighted hybrid subproblems.

use super::*;
use crate::{Binomial, Datafit, DiagonalHessianDatafit, DifferentiableDatafit};

impl<M, V, P> Solver<Problem<&M, Binomial<'_>, P>> for HybridCoordinateDescent<V>
where
    M: RawColumns<f64> + ColumnStats<f64> + MatVecInto<V> + MatTransposeVecInto<V> + ?Sized,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    type Fit = HybridFit;
    type Error = FitError<M::Error>;

    fn solve(&self, problem: &Problem<&M, Binomial<'_>, P>) -> Result<HybridFit, Self::Error> {
        let threshold = self.validate(problem.datafit())?;
        if self.max_outer_iterations == 0 || self.max_inner_iterations == 0 {
            return Err(invalid(
                "logistic outer and inner iteration limits must be positive",
            ));
        }
        let n = problem.design().nrows();
        let p = problem.design().ncols();
        let datafit = *problem.datafit();
        if n == 0 || datafit.n_obs() != n {
            return Err(invalid(
                "datafit observation count must match nonempty training rows",
            ));
        }
        let mut inner = Workspace::<P>::new(n, p);
        datafit
            .value(&inner.residual)
            .map_err(|e| FitError::from_component(e, 0))?;
        problem
            .penalty()
            .validate_input(&inner.coefficients)
            .map_err(|e| FitError::from_component(e, 0))?;
        let prepared = problem.prepare(datafit.fits_intercept())?;
        let mut design = NativeDesign::<_, V>::new_screenable(prepared);
        let solution = iterate(
            &mut design,
            datafit,
            problem.penalty(),
            self,
            threshold,
            &mut inner,
        )?;
        HybridFit::from_solution(solution, design.into_preprocessing())
    }
}

impl<M, V, P> ObservedSolver<Problem<&M, Binomial<'_>, P>> for HybridCoordinateDescent<V>
where
    M: RawColumns<f64> + ColumnStats<f64> + MatVecInto<V> + MatTransposeVecInto<V> + ?Sized,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    fn solve_from_with_observer<O: SolverObserver + ?Sized>(
        &self,
        problem: &Problem<&M, Binomial<'_>, P>,
        initial: Option<crate::InitialPoint<'_>>,
        observer: &mut O,
    ) -> Result<HybridFit, Self::Error> {
        let threshold = self.validate(problem.datafit())?;
        if self.max_outer_iterations == 0 || self.max_inner_iterations == 0 {
            return Err(invalid(
                "logistic outer and inner iteration limits must be positive",
            ));
        }
        let n = problem.design().nrows();
        let p = problem.design().ncols();
        let datafit = *problem.datafit();
        if n == 0 || datafit.n_obs() != n {
            return Err(invalid(
                "datafit observation count must match nonempty training rows",
            ));
        }
        let mut inner = Workspace::<P>::new(n, p);
        datafit
            .value(&inner.residual)
            .map_err(|e| FitError::from_component(e, 0))?;
        problem
            .penalty()
            .validate_input(&inner.coefficients)
            .map_err(|e| FitError::from_component(e, 0))?;
        let prepared = problem.prepare(datafit.fits_intercept())?;
        let mut design = NativeDesign::<_, V>::new_screenable(prepared);
        if let Some(initial) = initial {
            initial.apply(
                &mut inner.coefficients,
                &mut inner.intercept,
                datafit.fits_intercept(),
            )?;
        }
        let solution = iterate_observed(
            &mut design,
            datafit,
            problem.penalty(),
            self,
            threshold,
            &mut inner,
            observer,
        )?;
        HybridFit::from_solution(solution, design.into_preprocessing())
    }
}

pub(super) struct Outer {
    coefficients: Vec<f64>,
    intercept: f64,
    pub(super) eta: Vec<f64>,
    derivative: Vec<f64>,
    weights: Vec<f64>,
    direction_eta: Vec<f64>,
    trial_eta: Vec<f64>,
    trial: Vec<f64>,
}

impl Outer {
    pub(super) fn new(n: usize, p: usize) -> Self {
        Self {
            coefficients: vec![0.0; p],
            intercept: 0.0,
            eta: vec![0.0; n],
            derivative: vec![0.0; n],
            weights: vec![0.0; n],
            direction_eta: vec![0.0; n],
            trial_eta: vec![0.0; n],
            trial: vec![0.0; p],
        }
    }
}

fn iterate<M, V, W, P>(
    design: &mut NativeDesign<M, V>,
    datafit: Binomial<'_>,
    penalty: &P,
    options: &HybridCoordinateDescent<W>,
    threshold: f64,
    inner: &mut Workspace<P>,
) -> Result<Solution, FitError<M::Error>>
where
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    iterate_observed(
        design,
        datafit,
        penalty,
        options,
        threshold,
        inner,
        &mut NoObserver,
    )
}

fn iterate_observed<M, V, W, P, T>(
    design: &mut NativeDesign<M, V>,
    datafit: Binomial<'_>,
    penalty: &P,
    options: &HybridCoordinateDescent<W>,
    threshold: f64,
    inner: &mut Workspace<P>,
    observer: &mut T,
) -> Result<Solution, FitError<M::Error>>
where
    T: SolverObserver + ?Sized,
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    let mut outer = Outer::new(design.nrows(), design.ncols());
    iterate_with_workspace_observed(
        design,
        datafit,
        PathPoint::single(penalty),
        options,
        threshold,
        (inner, &mut outer),
        observer,
    )
}

pub(super) fn iterate_with_workspace_observed<M, V, W, P, T>(
    design: &mut NativeDesign<M, V>,
    datafit: Binomial<'_>,
    path_point: PathPoint<'_, P>,
    options: &HybridCoordinateDescent<W>,
    threshold: f64,
    work: (&mut Workspace<P>, &mut Outer),
    observer: &mut T,
) -> Result<Solution, FitError<M::Error>>
where
    T: SolverObserver + ?Sized,
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    let (inner, outer) = work;
    let penalty = path_point.penalty;
    let stationarity_tolerance = options.criterion.stationarity_tolerance(threshold);
    inner.working.begin(
        options.working_set_policy,
        path_point.on_path,
        &inner.coefficients,
    );
    inner.screening.reset();
    inner.state.set_screened(&inner.screening.zeroed);
    inner.pending.set_screened(&inner.screening.zeroed);
    outer.coefficients.copy_from_slice(&inner.coefficients);
    outer.intercept = inner.intercept;
    let mut inner_options =
        HybridCoordinateDescent::<()>::new().step_policy(HybridStep::FixedBound);
    let curvature = finite(
        0.25 * initial_curvature(
            design,
            datafit.fits_intercept(),
            &Weights::default(),
            &inner_options,
        )?,
        "bounding logistic curvature",
        0,
    )?;
    finite(1.0 / curvature, "computing the logistic diagnostic step", 0)?;
    inner.reference_curvature = Some(curvature);
    inner_options.cluster_sweeps = options.cluster_sweeps;
    inner_options.check_every = options.check_every;
    inner_options.step = options.step;
    inner_options.screening = false;
    inner_options.working_set_policy = options.working_set_policy.resolve(path_point.on_path);
    inner.strong.begin(
        &path_point,
        inner.working.diagnostics.policy,
        &inner.gradient,
    );
    notify(
        observer,
        &outer.coefficients,
        outer.intercept,
        0,
        StepKind::Initial,
    );
    let mut kernel = LogisticKernel {
        design,
        datafit,
        penalty,
        options,
        inner_options,
        stationarity_tolerance,
        inner,
        outer,
        observer,
        total: Progress {
            curvature,
            ..Progress::new()
        },
        outer_steps: 0,
        outer_backtracks: 0,
        current: None,
        mapping: 0.0,
        next_screening: 0,
        screening_interval: 1,
    };
    let outcome = point::solve(
        &mut kernel,
        Limits {
            iterations: options.max_outer_iterations,
            tolerance: threshold,
            stationarity: stationarity_tolerance,
        },
    )?;
    let total = Progress {
        objective: outcome.check.diagnostics,
        stopping_value: outcome.check.value,
        termination: outcome.termination,
        ..kernel.total
    };
    let mut solution = total.finish(kernel.inner, options, threshold);
    solution.outer_iterations = kernel.outer_steps;
    solution.outer_backtracks = kernel.outer_backtracks;
    notify(
        kernel.observer,
        &kernel.outer.coefficients,
        kernel.outer.intercept,
        solution.proximal.iterations,
        StepKind::Final(solution.proximal.termination),
    );
    Ok(solution)
}

struct LogisticKernel<'s, 'a, M, V, W, P: ReducedCoordinatePenalty, T: ?Sized> {
    design: &'s mut NativeDesign<M, V>,
    datafit: Binomial<'a>,
    penalty: &'s P,
    options: &'s HybridCoordinateDescent<W>,
    inner_options: HybridCoordinateDescent<()>,
    stationarity_tolerance: f64,
    inner: &'s mut Workspace<P>,
    outer: &'s mut Outer,
    observer: &'s mut T,
    total: Progress,
    outer_steps: usize,
    outer_backtracks: usize,
    current: Option<(f64, f64, f64)>,
    mapping: f64,
    next_screening: usize,
    screening_interval: usize,
}

impl<M, V, W, P, T> LogisticKernel<'_, '_, M, V, W, P, T>
where
    T: SolverObserver + ?Sized,
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    fn prepare(&mut self, iteration: usize) -> Result<(f64, f64, f64), FitError<M::Error>> {
        if let Some(current) = self.current {
            return Ok(current);
        }
        let inner = &mut *self.inner;
        let outer = &mut *self.outer;
        inner.coefficients.copy_from_slice(&outer.coefficients);
        inner.intercept = outer.intercept;
        if inner.working.initialized && inner.working.active.len() < inner.coefficients.len() {
            if let Some(columns) = self.design.selected_columns() {
                columns.forward_active(
                    &outer.coefficients,
                    &inner.working.active,
                    &mut outer.eta,
                )?;
            } else {
                inner
                    .screening
                    .forward(self.design, &outer.coefficients, &mut outer.eta)?;
            }
        } else {
            inner
                .screening
                .forward(self.design, &outer.coefficients, &mut outer.eta)?;
        }
        for eta in &mut outer.eta {
            *eta = finite(
                *eta + outer.intercept,
                "refreshing logistic predictors",
                iteration,
            )?;
        }
        let regularization = self
            .penalty
            .value(&outer.coefficients)
            .map_err(|e| FitError::from_component(e, iteration))?;
        let objective = finite(
            self.datafit
                .value(&outer.eta)
                .map_err(|e| FitError::from_component(e, iteration))?
                + regularization,
            "computing the logistic hybrid objective",
            iteration,
        )?;
        self.datafit
            .gradient(&outer.eta, &mut outer.derivative)
            .map_err(|e| FitError::from_component(e, iteration))?;
        let intercept_gradient = if self.datafit.fits_intercept() {
            finite(
                outer.derivative.iter().sum(),
                "computing the logistic intercept gradient",
                iteration,
            )?
        } else {
            0.0
        };
        let current = (objective, regularization, intercept_gradient);
        self.current = Some(current);
        Ok(current)
    }

    fn check(
        &mut self,
        selection: Selection,
        iteration: usize,
    ) -> Result<Check<f64>, FitError<M::Error>> {
        let (objective, _, intercept_gradient) = self.prepare(iteration)?;
        let inner = &mut *self.inner;
        let outer = &mut *self.outer;
        let active = match selection {
            Selection::Working => Some(&inner.working.active),
            Selection::Strong => Some(&inner.strong.active),
            Selection::Full | Selection::Screened => None,
        };
        if let Some((columns, active)) =
            active.and_then(|active| self.design.selected_columns().map(|c| (c, active)))
        {
            columns.transpose_active(&outer.derivative, active, &mut inner.gradient)?;
        } else {
            self.design
                .transpose(&outer.derivative, &mut inner.gradient)?;
        }
        inner.trial_selected::<M::Error>(
            self.penalty,
            self.total.curvature,
            intercept_gradient,
            iteration,
            selection,
            false,
        )?;
        let mut mapping = intercept_gradient.abs();
        for (j, (&b, &z)) in outer.coefficients.iter().zip(&inner.candidate).enumerate() {
            let score = finite(
                (b - z) * self.total.curvature,
                "checking original-loss logistic stationarity",
                iteration,
            )?
            .abs();
            if !matches!(selection, Selection::Working) {
                inner.working.scores[j] = score;
            }
            mapping = mapping.max(score);
        }
        if matches!(selection, Selection::Full) {
            inner.working.diagnostics.full_checks += 1;
        } else {
            inner.working.diagnostics.restricted_checks += 1;
        }
        self.mapping = mapping;
        Ok(Check {
            value: mapping,
            stationarity: mapping,
            diagnostics: objective,
        })
    }
}

impl<M, V, W, P, T> Kernel for LogisticKernel<'_, '_, M, V, W, P, T>
where
    T: SolverObserver + ?Sized,
    M: RawColumns<f64> + MatVecInto<V> + MatTransposeVecInto<V>,
    V: ProximalVector,
    P: ReducedCoordinatePenalty,
{
    type Error = FitError<M::Error>;
    type Diagnostics = f64;

    fn full_check_due(&self, iteration: usize, _moved: bool) -> bool {
        self.inner.working.active.len() == self.inner.coefficients.len()
            || (self.options.criterion.uses_gap() && iteration % self.options.check_every == 0)
    }

    fn budget_exhausted(&self) -> bool {
        self.total.iterations == self.options.max_iterations
    }

    fn check_full(&mut self, iteration: usize) -> Result<Check<f64>, Self::Error> {
        let mut check = self.check(Selection::Full, iteration)?;
        if self.options.criterion.uses_gap() {
            check.value = self
                .inner
                .screening
                .certify(
                    self.design,
                    &self.datafit,
                    self.penalty,
                    &self.outer.coefficients,
                    &self.outer.eta,
                    check.diagnostics,
                    iteration,
                    self.options.screening,
                )?
                .ok_or_else(|| gap_unavailable("HybridCoordinateDescent"))?;
        }
        Ok(check)
    }

    fn update_set(
        &mut self,
        check: &Check<f64>,
        context: CheckContext,
    ) -> Result<bool, Self::Error> {
        let finished = context.termination.is_some();
        let iteration = context.iteration;
        let inner = &mut *self.inner;
        if self.options.screening && (finished || iteration >= self.next_screening) {
            if self.options.criterion.uses_gap() {
                if !finished {
                    inner
                        .screening
                        .screen(self.penalty, &self.outer.coefficients, iteration)?;
                }
            } else {
                inner.screening.check(
                    self.design,
                    &self.datafit,
                    self.penalty,
                    &self.outer.coefficients,
                    &self.outer.eta,
                    check.diagnostics,
                    iteration,
                    !finished,
                )?;
            }
            self.next_screening = iteration.saturating_add(self.screening_interval);
            self.screening_interval = self.screening_interval.saturating_mul(2);
        }
        inner.working.select_after_check(
            &inner.coefficients,
            &inner.screening.zeroed,
            &inner.strong,
            CheckContext {
                expand: context.iteration > 0,
                ..context
            },
            self.stationarity_tolerance,
        );
        inner.pending.set_screened(&inner.working.zeroed);
        if finished {
            let n = self.design.nrows() as f64;
            for (r, &g) in inner.residual.iter_mut().zip(&self.outer.derivative) {
                *r = -n * g;
            }
            inner.pending.rebuild(
                self.design.matrix(),
                &inner.coefficients,
                &inner.residual,
                self.penalty,
                self.total.iterations,
            )?;
        } else {
            inner.state.set_screened(&inner.working.zeroed);
        }
        Ok(false)
    }

    fn check_working(
        &mut self,
        iteration: usize,
        _moved: bool,
    ) -> Result<Option<f64>, Self::Error> {
        if self.inner.working.active.len() == self.inner.coefficients.len() {
            return Ok(None);
        }
        self.check(Selection::Working, iteration)
            .map(|check| Some(check.value))
    }

    fn expand_strong(&mut self, iteration: usize) -> Result<Option<f64>, Self::Error> {
        if !self.inner.strong.prepare_check(
            &self.inner.working,
            &self.inner.screening.zeroed,
            self.inner.screening.active.len(),
        ) {
            return Ok(None);
        }
        let check = self.check(Selection::Strong, iteration)?;
        let inner = &mut *self.inner;
        if inner
            .working
            .add_violations(&inner.strong.active, self.stationarity_tolerance)
        {
            inner.state.set_screened(&inner.working.zeroed);
            inner.pending.set_screened(&inner.working.zeroed);
            Ok(Some(check.value))
        } else {
            Ok(None)
        }
    }

    fn advance(&mut self, outer_iterations: usize) -> Result<bool, Self::Error> {
        let (objective, regularization, _) = self.prepare(outer_iterations)?;
        let design = &mut *self.design;
        let datafit = self.datafit;
        let penalty = self.penalty;
        let options = self.options;
        let outer = &mut *self.outer;
        let inner = &mut *self.inner;
        let inner_options = &mut self.inner_options;
        let total = &mut self.total;
        let observer = &mut *self.observer;
        let n = design.nrows();
        datafit
            .hessian_diagonal(&outer.eta, &mut outer.weights)
            .map_err(|e| FitError::from_component(e, outer_iterations))?;
        // Scaled weights preserve the existing averaged Gaussian kernels. Only
        // the surrogate is floored; diagnostics always use the original loss.
        for weight in &mut outer.weights {
            *weight = (*weight * n as f64).max(1e-12);
        }
        let model = Model::Newton {
            anchor: &outer.eta,
            gradient: &outer.derivative,
            weights: &outer.weights,
            fit_intercept: datafit.fits_intercept(),
        };
        inner_options.max_iterations = options
            .max_inner_iterations
            .min(options.max_iterations - total.iterations);
        let report = iterate_quadratic_observed(
            design,
            model,
            penalty,
            inner_options,
            QuadraticControl {
                threshold: 0.1 * self.mapping.max(self.stationarity_tolerance),
                fixed_working_set: true,
            },
            inner,
            &mut InnerObserver {
                observer,
                outer_iteration: outer_iterations + 1,
            },
        )?;
        total.iterations += report.iterations;
        total.pg_steps += report.pg_steps;
        total.approximate_prox_steps += report.approximate_prox_steps;
        total.coordinate_sweeps += report.coordinate_sweeps;
        total.diagnostic_checks += report.diagnostic_checks;
        total.backtracks += report.backtracks;
        let intercept_delta = finite(
            inner.intercept - outer.intercept,
            "forming an IRLS intercept direction",
            outer_iterations,
        )?;
        for ((d, &next), &base) in inner
            .direction
            .iter_mut()
            .zip(&inner.coefficients)
            .zip(&outer.coefficients)
        {
            *d = finite(
                next - base,
                "forming a hybrid IRLS direction",
                outer_iterations,
            )?;
        }
        if intercept_delta == 0.0 && inner.direction.iter().all(|&d| d == 0.0) {
            if options.criterion.uses_gap() || inner.working.active.len() < inner.coefficients.len()
            {
                return Ok(false);
            }
            return Err(FitError::LineSearchFailure {
                iteration: outer_iterations,
                step: 0.0,
            });
        }
        inner
            .screening
            .forward(design, &inner.direction, &mut outer.direction_eta)?;
        let (mut linear, mut quadratic) = (0.0, 0.0);
        for ((d, &g), &w) in outer
            .direction_eta
            .iter_mut()
            .zip(&outer.derivative)
            .zip(&outer.weights)
        {
            *d = finite(
                *d + intercept_delta,
                "forming an IRLS predictor direction",
                outer_iterations,
            )?;
            linear += g * *d;
            quadratic += (w * *d) * (*d / n as f64);
        }
        let quadratic = finite(
            quadratic,
            "computing IRLS directional curvature",
            outer_iterations,
        )?;
        let next_penalty = penalty
            .value(&inner.coefficients)
            .map_err(|e| FitError::from_component(e, outer_iterations))?;
        let change = finite(
            linear + 0.5 * quadratic + (next_penalty - regularization),
            "checking quadratic descent",
            outer_iterations,
        )?;
        let slack = 64.0
            * f64::EPSILON
            * (linear.abs() + quadratic + next_penalty.abs() + regularization.abs());
        if change > slack {
            return Err(FitError::LineSearchFailure {
                iteration: outer_iterations,
                step: 0.0,
            });
        }
        // Model descent bounds the composite slope by -d'Hd/2 without
        // subtracting nearly equal penalty values during globalization.
        let slope = -0.5 * quadratic;
        let mut step = 1.0;
        let mut accepted = false;
        for backtrack in 0..=options.max_outer_backtracks {
            for ((trial, &base), &d) in outer
                .trial
                .iter_mut()
                .zip(&outer.coefficients)
                .zip(&inner.direction)
            {
                *trial = base + step * d;
            }
            for ((trial, &base), &d) in outer
                .trial_eta
                .iter_mut()
                .zip(&outer.eta)
                .zip(&outer.direction_eta)
            {
                *trial = base + step * d;
            }
            let intercept = outer.intercept + step * intercept_delta;
            if intercept.is_finite()
                && outer
                    .trial
                    .iter()
                    .chain(&outer.trial_eta)
                    .all(|v| v.is_finite())
            {
                let trial_objective = (|| {
                    let loss = datafit
                        .value(&outer.trial_eta)
                        .map_err(|e| FitError::from_component(e, outer_iterations))?;
                    let value = penalty
                        .value(&outer.trial)
                        .map_err(|e| FitError::from_component(e, outer_iterations))?;
                    Ok::<_, FitError<M::Error>>(finite(
                        loss + value,
                        "computing a logistic trial objective",
                        outer_iterations,
                    )?)
                })();
                match trial_objective {
                    Ok(value) => {
                        let slack = 16.0 * f64::EPSILON * objective.abs().max(value.abs());
                        if value <= objective + 1e-4 * step * slope + slack {
                            outer.coefficients.copy_from_slice(&outer.trial);
                            outer.intercept = intercept;
                            accepted = true;
                            break;
                        }
                    }
                    Err(FitError::NumericalFailure { .. }) => {}
                    Err(error) => return Err(error),
                }
            }
            if backtrack < options.max_outer_backtracks {
                step *= 0.5;
                self.outer_backtracks += 1;
            }
        }
        if !accepted {
            return Err(FitError::LineSearchFailure {
                iteration: outer_iterations,
                step,
            });
        }
        self.outer_steps += 1;
        self.current = None;
        inner.working.record(&outer.coefficients);
        notify(
            observer,
            &outer.coefficients,
            outer.intercept,
            total.iterations,
            StepKind::Irls,
        );
        Ok(true)
    }
}
