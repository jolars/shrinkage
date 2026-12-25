use super::column_products::column_dots;
use super::gram::GramKernel;
use super::observer::{NoObserver, notify};
use super::point::{self, Check, CheckContext, Kernel, Limits};
use super::strong::StrongSet;
use super::working_set::Workspace as WorkingSet;
use super::{SolverObserver, StepKind};
use gram::{Gram, PendingGram};
use lazymatrix::{LazyColumn, LazyMatrix, RawColumn, RawColumns};

use super::{CoordinateDescent, StoppingCriterion};
use crate::error::{NumericalFailure, finite};
use crate::{Gaussian, L1, Termination, WorkingSetPolicy};
use crate::{path::PathPoint, screening::gap_safe_radius};

mod design;
use design::Design;
#[cfg(feature = "experimental-block-reader")]
pub(crate) use design::{FileColumns, PairScan};
mod gram;
#[cfg(test)]
mod tests;

const CHECK_INTERVAL: usize = 10;
const GRAM_CHECK_INTERVAL: usize = 5;

#[cfg(feature = "parallel")]
type ColumnSummaries = std::sync::Arc<[ColumnSummary]>;
#[cfg(not(feature = "parallel"))]
type ColumnSummaries = Vec<ColumnSummary>;

struct ColumnSummary {
    raw_sum: f64,
    sum: f64,
    norm_squared: f64,
}

impl ColumnSummary {
    fn new<C: RawColumn<f64>>(column: &LazyColumn<C, f64>) -> Result<Self, NumericalFailure> {
        let raw_sum = finite(column.raw().raw_sum(), "summing a column", 0)?;
        let sum = if column.center() == 0.0 && column.scale() == 1.0 {
            raw_sum
        } else {
            finite(column.sum(), "summing a normalized column", 0)?
        };
        Ok(Self {
            raw_sum,
            sum,
            norm_squared: finite(column.norm_squared(), "computing a column norm", 0)?,
        })
    }
}

// Centering changes every logical row. Keeping that common change separate
// makes sparse coordinate updates touch only the stored entries.
struct Residual {
    base: Vec<f64>,
    base_sum: f64,
    offset: f64,
}

impl Residual {
    fn new(y: &[f64], intercept: f64) -> Result<Self, NumericalFailure> {
        let mut residual = Self {
            base: vec![0.0; y.len()],
            base_sum: 0.0,
            offset: 0.0,
        };
        residual.reset(y, intercept, 0)?;
        Ok(residual)
    }

    fn reset(
        &mut self,
        y: &[f64],
        intercept: f64,
        iteration: usize,
    ) -> Result<(), NumericalFailure> {
        for (value, &target) in self.base.iter_mut().zip(y) {
            *value = finite(target - intercept, "initializing residuals", iteration)?;
        }
        self.offset = 0.0;
        self.base_sum = finite(self.base.iter().sum(), "summing residuals", iteration)?;
        Ok(())
    }

    fn dot<C: RawColumn<f64>>(
        &self,
        column: &LazyColumn<C, f64>,
        summary: &ColumnSummary,
        iteration: usize,
    ) -> Result<f64, NumericalFailure> {
        let dot = column.dot_with_sum(&self.base, self.base_sum);
        self.add_offset(dot, summary, iteration)
    }

    fn add_offset(
        &self,
        dot: f64,
        summary: &ColumnSummary,
        iteration: usize,
    ) -> Result<f64, NumericalFailure> {
        finite(
            dot + self.offset * summary.sum,
            "computing a residual correlation",
            iteration,
        )
    }

    fn subtract_column<C: RawColumn<f64>>(
        &mut self,
        column: &LazyColumn<C, f64>,
        summary: &ColumnSummary,
        delta: f64,
        iteration: usize,
    ) -> Result<(), NumericalFailure> {
        let multiplier = finite(
            delta / column.scale(),
            "scaling a coefficient update",
            iteration,
        )?;
        let valid = if column.raw().dense_values().is_some() {
            column
                .raw()
                .affine_add_to_checked(-multiplier, 0.0, &mut self.base)
        } else {
            let mut valid = true;
            column.raw().for_each_stored(|i, value| {
                self.base[i] -= multiplier * value;
                valid &= self.base[i].is_finite();
            });
            valid
        };
        if !valid {
            return Err(NumericalFailure {
                operation: "updating residuals",
                iteration,
            });
        }
        self.base_sum = finite(
            self.base_sum - multiplier * summary.raw_sum,
            "updating the residual sum",
            iteration,
        )?;
        self.offset = finite(
            self.offset + multiplier * column.center(),
            "updating the residual offset",
            iteration,
        )?;
        Ok(())
    }

    fn mean(&self, iteration: usize) -> Result<f64, NumericalFailure> {
        finite(
            self.base_sum / self.base.len() as f64 + self.offset,
            "computing the residual mean",
            iteration,
        )
    }

    fn refresh<M: Design>(
        &mut self,
        matrix: &M,
        y: &[f64],
        coefficients: &[f64],
        intercept: f64,
        (summaries, cache): (&[ColumnSummary], &mut design::ColumnCache),
        iteration: usize,
    ) -> Result<(), M::Error> {
        self.reset(y, intercept, iteration)?;
        for (j, &coefficient) in coefficients.iter().enumerate() {
            if coefficient != 0.0 {
                self.subtract_column(
                    &matrix.load(j, &[], cache)?,
                    &summaries[j],
                    coefficient,
                    iteration,
                )?;
            }
        }
        // Recompute from the entries rather than carrying the update history
        // into the next convergence check.
        self.base_sum = finite(
            self.base.iter().sum(),
            "refreshing the residual sum",
            iteration,
        )?;
        Ok(())
    }

    fn loss(&self, iteration: usize) -> Result<f64, NumericalFailure> {
        Gaussian::residual_loss(
            self.base.iter().map(|base| base + self.offset),
            self.base.len(),
            iteration,
        )
    }
}

pub(crate) struct Solution {
    pub coefficients: Vec<f64>,
    pub intercept: f64,
    pub termination: Termination,
    pub iterations: usize,
    pub objective: f64,
    pub kkt_violation: f64,
    pub dual_certificate: Vec<f64>,
    pub dual_objective: f64,
    pub duality_gap: f64,
    pub reference_loss: f64,
    pub stopping_criterion: StoppingCriterion,
    pub stopping_value: f64,
    pub stopping_threshold: f64,
    pub working_set: crate::WorkingSetDiagnostics,
}

struct Diagnostics {
    dual_scale: f64,
    objective: f64,
    residual_loss: f64,
    kkt_violation: f64,
    dual_objective: f64,
    duality_gap: f64,
}

fn diagnostics<M: Design>(
    matrix: Option<(&M, &design::ColumnCache)>,
    y: &[f64],
    parameters: (&[f64], f64, &mut Vec<f64>, &mut Vec<f64>, &mut Vec<f64>),
    residual: &Residual,
    summaries: &[ColumnSummary],
    components: (Gaussian<'_>, L1),
    iteration: usize,
) -> Result<Diagnostics, M::Error> {
    let (datafit, penalty) = components;
    let (coefficients, intercept, dual_certificate, correlations, primal_correlations) = parameters;
    let penalty_value = finite(
        penalty.value_unchecked(coefficients),
        "computing the penalty",
        iteration,
    )?;
    let residual_loss = residual.loss(iteration)?;
    let objective = finite(
        residual_loss + penalty_value,
        "computing the objective",
        iteration,
    )?;

    // The residual divided by n is the unconstrained dual candidate. Center
    // it when the intercept is free, then shrink it toward zero to satisfy
    // every normalized-column constraint without changing its direction.
    let n = y.len() as f64;
    let mean = if datafit.fit_intercept {
        residual.mean(iteration)?
    } else {
        0.0
    };
    let mut reuse_correlations = !datafit.fit_intercept;
    for (&base, dual) in residual.base.iter().zip(dual_certificate.iter_mut()) {
        let value = base + residual.offset - mean;
        *dual = finite(value / n, "constructing a dual certificate", iteration)?;
        // Subnormal division can discard residual information needed by KKT checks.
        reuse_correlations &= value == 0.0 || dual.is_normal();
    }
    if datafit.fit_intercept {
        let last = dual_certificate.len() - 1;
        let prefix_sum: f64 = dual_certificate[..last].iter().sum();
        dual_certificate[last] = finite(-prefix_sum, "centering a dual certificate", iteration)?;
    }
    if let Some((matrix, cache)) = matrix {
        let dual_sum = finite(
            dual_certificate.iter().sum(),
            "summing a dual certificate",
            iteration,
        )?;
        if reuse_correlations {
            // With a fixed intercept the candidate is r / n.
            matrix.dots(dual_certificate, dual_sum, correlations)?;
            primal_correlations.copy_from_slice(correlations);
        } else {
            matrix.paired_dots(
                cache,
                [
                    (&residual.base, residual.base_sum),
                    (dual_certificate, dual_sum),
                ],
                [primal_correlations, correlations],
            )?;
            for (dot, summary) in primal_correlations.iter_mut().zip(summaries) {
                *dot = residual.add_offset(*dot, summary, iteration)? / n;
            }
        }
    }

    // The warm start has the same residual and unscaled correlations, but
    // stationarity, dual feasibility and screening depend on the new lambda.
    let mut kkt_violation = mean.abs();
    let mut max_correlation: f64 = 0.0;
    for (j, &correlation) in correlations.iter().enumerate() {
        finite(correlation, "checking dual feasibility", iteration)?;
        max_correlation = max_correlation.max(correlation.abs());
        kkt_violation = kkt_violation.max(finite(
            coordinate_violation(coefficients[j], primal_correlations[j], penalty.lambda),
            "checking coordinate optimality",
            iteration,
        )?);
    }
    let factor = if max_correlation > 0.0 {
        (penalty.lambda / max_correlation).min(1.0) * (1.0 - 16.0 * f64::EPSILON)
    } else {
        1.0
    };
    for value in dual_certificate.iter_mut() {
        *value = finite(*value * factor, "scaling a dual certificate", iteration)?;
    }
    let inner_product = finite(
        y.iter()
            .zip(dual_certificate.iter())
            .map(|(&target, &dual)| target * dual)
            .sum(),
        "computing the dual objective",
        iteration,
    )?;
    let squared_norm = finite(
        dual_certificate.iter().map(|value| value * value).sum(),
        "computing the dual norm",
        iteration,
    )?;
    let dual_objective = finite(
        inner_product - 0.5 * n * squared_norm,
        "computing the dual objective",
        iteration,
    )?;
    // Fenchel's identity avoids subtracting nearly equal objectives. The norm
    // and coordinatewise terms are nonnegative for an exactly feasible vector.
    let mut duality_gap = 0.0;
    for (&base, &dual) in residual.base.iter().zip(dual_certificate.iter()) {
        let difference = finite(
            base + residual.offset - n * dual,
            "computing the duality gap",
            iteration,
        )?;
        duality_gap += 0.5 * (difference / n.sqrt()).powi(2);
    }
    for (&coefficient, &correlation) in coefficients.iter().zip(correlations.iter()) {
        let slack = penalty.lambda * coefficient.abs() - coefficient * factor * correlation;
        duality_gap += slack.max(0.0);
    }
    if datafit.fit_intercept {
        let scaled_sum: f64 = dual_certificate.iter().sum();
        duality_gap -= intercept * scaled_sum;
    }
    duality_gap = finite(duality_gap.max(0.0), "computing the duality gap", iteration)?;
    Ok(Diagnostics {
        dual_scale: factor,
        objective,
        residual_loss,
        kkt_violation,
        dual_objective,
        duality_gap,
    })
}

fn stopping_value(diagnostics: &Diagnostics, criterion: StoppingCriterion) -> f64 {
    match criterion {
        StoppingCriterion::DualityGap { .. } => diagnostics.duality_gap,
        StoppingCriterion::KktViolation { .. } => diagnostics.kkt_violation,
        StoppingCriterion::ProximalGradientMapping { .. } => {
            unreachable!("criterion was validated before iteration")
        }
    }
}

fn coordinate_violation(coefficient: f64, correlation: f64, lambda: f64) -> f64 {
    if coefficient == 0.0 {
        (correlation.abs() - lambda).max(0.0)
    } else {
        (correlation - lambda * coefficient.signum()).abs()
    }
}

#[cfg(feature = "parallel")]
pub(crate) struct WarmStart {
    coefficients: Vec<f64>,
    intercept: f64,
    correlations: Vec<f64>,
}

pub(crate) struct Workspace {
    summaries: ColumnSummaries,
    cache: design::ColumnCache,
    coefficients: Vec<f64>,
    intercept: f64,
    residual: Residual,
    gram: Option<Gram>,
    pending_gram: Option<PendingGram>,
    last_check: usize,
    reference_loss: f64,
    dual_certificate: Vec<f64>,
    dual_correlations: Vec<f64>,
    correlations: Vec<f64>,
    working: WorkingSet,
    strong: StrongSet,
    screened: Vec<bool>,
}

impl Workspace {
    pub(crate) fn for_path<M: RawColumns<f64>>(
        prepared: &crate::problem::Prepared<M>,
        datafit: Gaussian<'_>,
        options: &CoordinateDescent,
        penalties: &[L1],
    ) -> Result<Self, NumericalFailure> {
        let matrix = &prepared.matrix;
        let mut work = Self::new(matrix, datafit, options, penalties.len())?;
        if let Some(pending) = &mut work.pending_gram {
            if !datafit.fit_intercept
                && matrix.normalization().centers().is_none()
                && prepared.gram_kernel.is_some()
                && GramKernel::<M>::eligible(matrix.nrows(), matrix.ncols())
            {
                let checks = penalties
                    .iter()
                    .filter(|&&penalty| {
                        penalty.lambda > 0.0 && options.criterion(penalty).uses_gap()
                    })
                    .count();
                pending.account_for_gap_checks(matrix.ncols(), checks);
            }
        }
        Ok(work)
    }

    pub(crate) fn deviance(&self) -> Result<f64, NumericalFailure> {
        finite(
            2.0 * self.residual.loss(0)?,
            "computing Gaussian path deviance",
            0,
        )
    }

    pub(crate) fn new<M: Design>(
        matrix: &M,
        datafit: Gaussian<'_>,
        options: &CoordinateDescent,
        points: usize,
    ) -> Result<Self, M::Error> {
        let n = matrix.nrows() as f64;
        let columns = matrix.ncols();
        let pending_gram = match options.precompute_gram {
            Some(true) => Some(PendingGram::new(0)),
            Some(false) => None,
            None => PendingGram::automatic(matrix.nrows(), columns, points),
        };
        let intercept = if datafit.fit_intercept {
            finite(
                datafit.response.iter().map(|value| value / n).sum(),
                "computing the response mean",
                0,
            )?
        } else {
            0.0
        };
        let residual = Residual::new(datafit.response, intercept)?;
        let reference_loss = residual.loss(0)?;
        #[cfg(not(feature = "experimental-block-reader"))]
        let mut cache = design::ColumnCache::default();
        #[cfg(feature = "experimental-block-reader")]
        let mut cache =
            design::ColumnCache::new(options.buffered_cache_bytes, matrix.nrows(), columns);
        let mut summaries = Vec::with_capacity(columns);
        for j in 0..columns {
            summaries.push(ColumnSummary::new(&matrix.load(j, &[], &mut cache)?)?);
        }
        Ok(Self {
            #[cfg(feature = "parallel")]
            summaries: summaries.into(),
            #[cfg(not(feature = "parallel"))]
            summaries,
            coefficients: vec![0.0; columns],
            intercept,
            residual,
            gram: None,
            pending_gram,
            cache,
            last_check: 0,
            reference_loss,
            dual_certificate: vec![0.0; matrix.nrows()],
            dual_correlations: vec![0.0; columns],
            correlations: vec![0.0; columns],
            working: WorkingSet::new(columns),
            strong: StrongSet::default(),
            screened: vec![false; columns],
        })
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn fork(&self) -> Self {
        let p = self.coefficients.len();
        let n = self.residual.base.len();
        Self {
            summaries: self.summaries.clone(),
            cache: design::ColumnCache::default(),
            coefficients: vec![0.0; p],
            intercept: self.intercept,
            // The point driver rebuilds the residual before its first update.
            residual: Residual {
                base: vec![0.0; n],
                base_sum: 0.0,
                offset: 0.0,
            },
            gram: self.gram.as_ref().map(Gram::fork),
            pending_gram: self.pending_gram.clone(),
            last_check: 0,
            reference_loss: self.reference_loss,
            dual_certificate: vec![0.0; n],
            dual_correlations: vec![0.0; p],
            correlations: vec![0.0; p],
            working: WorkingSet::new(p),
            strong: StrongSet::default(),
            screened: vec![false; p],
        }
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn seed(&self) -> WarmStart {
        WarmStart {
            coefficients: self.coefficients.clone(),
            intercept: self.intercept,
            correlations: self.correlations.clone(),
        }
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn install(&mut self, seed: &WarmStart) {
        self.coefficients.copy_from_slice(&seed.coefficients);
        self.intercept = seed.intercept;
        self.correlations.copy_from_slice(&seed.correlations);
        if let Some(gram) = &mut self.gram {
            gram.discard_anchor();
        }
        self.working.reset_history();
    }

    #[cfg(feature = "parallel")]
    pub(crate) fn reset_to_null(&mut self, template: &Self) {
        self.coefficients.fill(0.0);
        self.intercept = template.intercept;
        self.correlations.fill(0.0);
        if let Some(gram) = &mut self.gram {
            gram.discard_anchor();
        }
        self.working.reset_history();
    }

    fn screen(&mut self, penalty: L1, options: &CoordinateDescent, check: &Diagnostics) -> usize {
        // The dual objective is n-strongly concave in the unscaled certificate.
        // Inflate the gap and the strict screening bound to retain borderline
        // columns under floating-point rounding.
        let radius = (options.screening && penalty.lambda > 0.0).then(|| {
            let guard = 64.0
                * f64::EPSILON
                * (check.objective.abs() + check.dual_objective.abs() + self.reference_loss);
            gap_safe_radius(check.duality_gap + guard, self.residual.base.len() as f64)
        });
        let mut eligible = self.coefficients.len();
        for j in 0..self.coefficients.len() {
            let coefficient = self.coefficients[j];
            let correlation = self.correlations[j];
            // Retain a coordinate if the full KKT check detects a violation.
            let zero = coefficient == 0.0
                && correlation.abs() <= penalty.lambda
                && radius.is_some_and(|radius| {
                    let bound = (self.dual_correlations[j] * check.dual_scale).abs()
                        + self.summaries[j].norm_squared.sqrt() * radius;
                    let slack = 64.0 * f64::EPSILON * (bound.abs() + penalty.lambda);
                    penalty.certifies_zero(bound, slack)
                });
            self.screened[j] = zero;
            eligible -= usize::from(zero);
            self.working.scores[j] = coordinate_violation(coefficient, correlation, penalty.lambda);
        }
        eligible
    }
    fn diagnose<M: Design>(
        &mut self,
        matrix: Option<&M>,
        datafit: Gaussian<'_>,
        penalty: L1,
        iteration: usize,
        gap_tolerance: Option<f64>,
    ) -> Result<Diagnostics, M::Error> {
        self.working.diagnostics.full_checks += 1;
        self.last_check = iteration;
        if let Some(matrix) = matrix {
            self.residual.refresh(
                matrix,
                datafit.response,
                &self.coefficients,
                self.intercept,
                (&self.summaries, &mut self.cache),
                iteration,
            )?;

            // A free intercept requires centering the actual dual vector.
            // Lazy centering can also amplify cancellation in the raw columns.
            if !datafit.fit_intercept && !matrix.centered() {
                if let Some(check) = gap_tolerance
                    .and_then(|tolerance| self.gram_diagnostics(penalty, tolerance, iteration))
                {
                    return Ok(check);
                }
            }
        }
        let check = diagnostics(
            matrix.map(|m| (m, &self.cache)),
            datafit.response,
            (
                &self.coefficients,
                self.intercept,
                &mut self.dual_certificate,
                &mut self.dual_correlations,
                &mut self.correlations,
            ),
            &self.residual,
            &self.summaries,
            (datafit, penalty),
            iteration,
        )?;
        self.refresh_gram(datafit.fit_intercept, check.residual_loss, iteration)?;
        Ok(check)
    }

    fn gram_diagnostics(
        &mut self,
        penalty: L1,
        tolerance: f64,
        iteration: usize,
    ) -> Option<Diagnostics> {
        let gram = self.gram.as_mut()?;
        let rows = self.residual.base.len();
        let check = gram.certificate(
            &self.coefficients,
            penalty.lambda,
            self.reference_loss,
            rows,
            tolerance,
            iteration,
        )?;
        // The public fit owns theta, even on a cached path. The refreshed
        // residual also supplies deviance for automatic paths.
        let factor = check.dual_scale / rows as f64;
        for (dual, &r) in self.dual_certificate.iter_mut().zip(&self.residual.base) {
            *dual = factor * r;
        }
        self.correlations.copy_from_slice(&gram.correlations);
        self.dual_correlations.copy_from_slice(&gram.correlations);
        Some(check)
    }

    fn refresh_gram(
        &mut self,
        fit_intercept: bool,
        loss: f64,
        iteration: usize,
    ) -> Result<(), NumericalFailure> {
        if let Some(gram) = &mut self.gram {
            // Restart the incremental correlations from the refreshed residual.
            let mean = fit_intercept
                .then(|| self.residual.mean(iteration))
                .transpose()?;
            gram.reanchor(
                &self.coefficients,
                self.intercept,
                &self.correlations,
                mean,
                loss,
                iteration,
            );
        }
        Ok(())
    }

    fn working_correlation<M: Design>(
        &mut self,
        matrix: &M,
        j: usize,
        n: f64,
        iteration: usize,
    ) -> Result<f64, M::Error> {
        if let Some(gram) = &self.gram {
            Ok(finite(
                gram.correlations[j],
                "checking a cached residual correlation",
                iteration,
            )?)
        } else {
            Ok(self.residual.dot(
                &matrix.load(j, &[], &mut self.cache)?,
                &self.summaries[j],
                iteration,
            )? / n)
        }
    }
}

pub(crate) fn solve<M: RawColumns<f64>>(
    matrix: &LazyMatrix<M>,
    gram_kernel: Option<GramKernel<M>>,
    datafit: Gaussian<'_>,
    penalty: L1,
    options: &CoordinateDescent,
) -> Result<Solution, NumericalFailure> {
    solve_observed(
        matrix,
        gram_kernel,
        datafit,
        penalty,
        options,
        None,
        &mut NoObserver,
    )
}

pub(crate) fn solve_observed<M: RawColumns<f64>, T: SolverObserver + ?Sized>(
    matrix: &LazyMatrix<M>,
    gram_kernel: Option<GramKernel<M>>,
    datafit: Gaussian<'_>,
    penalty: L1,
    options: &CoordinateDescent,
    initial: Option<crate::InitialPoint<'_>>,
    observer: &mut T,
) -> Result<Solution, NumericalFailure> {
    let mut work = Workspace::new(matrix, datafit, options, 1)?;
    if let Some(initial) = initial {
        // Public entry points validate the parameters before the numerical kernel.
        work.coefficients.copy_from_slice(initial.coefficients);
        work.intercept = initial.intercept;
        work.residual.refresh(
            matrix,
            datafit.response,
            &work.coefficients,
            work.intercept,
            (&work.summaries, &mut work.cache),
            0,
        )?;
    }
    solve_with_workspace_observed(
        matrix,
        gram_kernel,
        datafit,
        PathPoint::single(&penalty),
        options,
        &mut work,
        observer,
    )
}

pub(crate) fn solve_with_workspace<M: Design>(
    matrix: &M,
    gram_kernel: Option<M::Kernel>,
    datafit: Gaussian<'_>,
    path_point: PathPoint<'_, L1>,
    options: &CoordinateDescent,
    work: &mut Workspace,
) -> Result<Solution, M::Error> {
    solve_with_workspace_observed(
        matrix,
        gram_kernel,
        datafit,
        path_point,
        options,
        work,
        &mut NoObserver,
    )
}

pub(crate) fn solve_with_workspace_observed<M: Design, T: SolverObserver + ?Sized>(
    matrix: &M,
    gram_kernel: Option<M::Kernel>,
    datafit: Gaussian<'_>,
    path_point: PathPoint<'_, L1>,
    options: &CoordinateDescent,
    work: &mut Workspace,
    observer: &mut T,
) -> Result<Solution, M::Error> {
    let (outcome, criterion, threshold) = run_point(
        matrix,
        gram_kernel,
        datafit,
        path_point,
        options,
        work,
        observer,
    )?;
    let check = outcome
        .check
        .diagnostics
        .expect("returned point has complete diagnostics");
    Ok(Solution {
        coefficients: work.coefficients.clone(),
        intercept: work.intercept,
        termination: outcome.termination,
        iterations: outcome.iteration,
        objective: check.objective,
        kkt_violation: check.kkt_violation,
        dual_certificate: work.dual_certificate.clone(),
        dual_objective: check.dual_objective,
        duality_gap: check.duality_gap,
        reference_loss: work.reference_loss,
        stopping_criterion: criterion,
        stopping_value: outcome.check.value,
        stopping_threshold: threshold,
        working_set: work.working.diagnostics.clone(),
    })
}

#[cfg(feature = "parallel")]
pub(crate) fn solve_anchor<M: RawColumns<f64>>(
    matrix: &LazyMatrix<M>,
    gram_kernel: Option<GramKernel<M>>,
    datafit: Gaussian<'_>,
    path_point: PathPoint<'_, L1>,
    options: &CoordinateDescent,
    work: &mut Workspace,
) -> Result<Termination, NumericalFailure> {
    let (outcome, _, _) = run_point(
        matrix,
        gram_kernel,
        datafit,
        path_point,
        options,
        work,
        &mut NoObserver,
    )?;
    Ok(outcome.termination)
}

type PointResult = (point::Outcome<Option<Diagnostics>>, StoppingCriterion, f64);

fn run_point<M: Design, T: SolverObserver + ?Sized>(
    matrix: &M,
    gram_kernel: Option<M::Kernel>,
    datafit: Gaussian<'_>,
    path_point: PathPoint<'_, L1>,
    options: &CoordinateDescent,
    work: &mut Workspace,
    observer: &mut T,
) -> Result<PointResult, M::Error> {
    let penalty = *path_point.penalty;
    let criterion = options.criterion(penalty);
    let n = matrix.nrows() as f64;
    let reference_loss = work.reference_loss;
    let threshold = match criterion {
        StoppingCriterion::DualityGap { absolute, relative } => finite(
            absolute + relative * reference_loss,
            "computing the duality-gap threshold",
            0,
        )?,
        StoppingCriterion::KktViolation { absolute } => absolute,
        StoppingCriterion::ProximalGradientMapping { .. } => unreachable!("validated criterion"),
    };
    let stationarity_tolerance = match criterion {
        StoppingCriterion::KktViolation { absolute } => absolute,
        _ => 0.0,
    };
    work.working.begin(
        options.working_set_policy,
        path_point.on_path,
        &work.coefficients,
    );
    work.screened.fill(false);
    if let Some(gram) = &mut work.gram {
        gram.begin_point();
    }
    work.strong.begin(
        &path_point,
        work.working.diagnostics.policy,
        &work.correlations,
    );
    notify(
        observer,
        &work.coefficients,
        work.intercept,
        0,
        StepKind::Initial,
    );
    let outcome = point::solve(
        &mut CoordinateKernel {
            matrix,
            gram_kernel,
            datafit,
            penalty,
            options,
            criterion,
            stationarity_tolerance,
            gap_tolerance: criterion.uses_gap().then_some(threshold),
            work,
            observer,
            n,
            eligible: matrix.ncols(),
            reuse_initial: M::BUFFERED_PATH && path_point.previous.is_some(),
        },
        Limits {
            iterations: options.max_iterations,
            tolerance: threshold,
            stationarity: stationarity_tolerance,
        },
    )?;
    notify(
        observer,
        &work.coefficients,
        work.intercept,
        outcome.iteration,
        StepKind::Final(outcome.termination),
    );
    Ok((outcome, criterion, threshold))
}

struct CoordinateKernel<'s, 'a, M: Design, T: ?Sized> {
    matrix: &'s M,
    gram_kernel: Option<M::Kernel>,
    datafit: Gaussian<'a>,
    penalty: L1,
    options: &'s CoordinateDescent,
    criterion: StoppingCriterion,
    stationarity_tolerance: f64,
    gap_tolerance: Option<f64>,
    work: &'s mut Workspace,
    observer: &'s mut T,
    n: f64,
    eligible: usize,
    reuse_initial: bool,
}

impl<M: Design, T: SolverObserver + ?Sized> CoordinateKernel<'_, '_, M, T> {
    fn check_interval(&self) -> usize {
        // A cached check needs no training-row pass. Check sooner when
        // each coordinate change updates a long vector of correlations.
        if self.work.gram.is_some() && self.work.coefficients.len() >= 64 {
            GRAM_CHECK_INTERVAL
        } else {
            CHECK_INTERVAL
        }
    }

    fn small_working_set(&self) -> bool {
        self.work.working.active.len() <= self.work.coefficients.len() / 2
            && self.work.working.active.len() < self.work.coefficients.len()
    }
}

impl<M: Design, T: SolverObserver + ?Sized> Kernel for CoordinateKernel<'_, '_, M, T> {
    type Error = M::Error;
    type Diagnostics = Option<Diagnostics>;

    const RESTRICTED_PROGRESS_FRACTION: f64 = point::COORDINATE_PROGRESS_FRACTION;

    fn full_check_due(&self, iteration: usize, moved: bool) -> bool {
        !self.small_working_set() && (!moved || iteration % self.check_interval() == 0)
    }

    fn check_intermediate(
        &mut self,
        iteration: usize,
        tolerance: f64,
    ) -> Option<Check<Self::Diagnostics>> {
        let work = &mut *self.work;
        let gram = work.gram.as_mut()?;
        let p = work.coefficients.len();
        let lambda = self.penalty.lambda;
        gram.refresh(&work.coefficients, work.intercept, iteration)?;
        let gap = if self.criterion.uses_gap() {
            let gap = gram.estimate_gap(&work.coefficients, lambda)?;
            if gap <= tolerance {
                return None;
            }
            Some(gap)
        } else {
            None
        };
        let mut stationarity = gram.correlations.get(p).copied().unwrap_or(0.0).abs();
        for ((score, &coefficient), &correlation) in work
            .working
            .scores
            .iter_mut()
            .zip(&work.coefficients)
            .zip(&gram.correlations)
        {
            if !correlation.is_finite() {
                return None;
            }
            *score = coordinate_violation(coefficient, correlation, lambda);
            stationarity = stationarity.max(*score);
        }
        let value = gap.unwrap_or(stationarity);
        (stationarity.is_finite() && value > tolerance).then_some(Check {
            value,
            stationarity,
            diagnostics: None,
        })
    }

    fn check_full(&mut self, iteration: usize) -> Result<Check<Self::Diagnostics>, Self::Error> {
        let refresh = iteration != 0 || !self.reuse_initial;
        let diagnostics = self.work.diagnose(
            refresh.then_some(self.matrix),
            self.datafit,
            self.penalty,
            iteration,
            self.gap_tolerance,
        )?;
        Ok(Check {
            value: stopping_value(&diagnostics, self.criterion),
            stationarity: diagnostics.kkt_violation,
            diagnostics: Some(diagnostics),
        })
    }

    fn update_set(
        &mut self,
        check: &Check<Self::Diagnostics>,
        context: CheckContext,
    ) -> Result<bool, Self::Error> {
        let work = &mut *self.work;
        if let Some(row_check) = &check.diagnostics {
            self.eligible = work.screen(self.penalty, self.options, row_check);
        }
        if context.iteration == 0
            && self.options.working_set_policy == WorkingSetPolicy::Auto
            && work.working.diagnostics.policy != WorkingSetPolicy::EverActive
        {
            // The first complete check already identifies the initially violated coordinates.
            work.working
                .size_from_violations(self.stationarity_tolerance);
        }
        work.working.select_after_check(
            &work.coefficients,
            &work.screened,
            &work.strong,
            CheckContext {
                expand: context.iteration > 0,
                ..context
            },
            self.stationarity_tolerance,
        );
        Ok(false)
    }

    fn check_working(&mut self, iteration: usize, moved: bool) -> Result<Option<f64>, Self::Error> {
        if !self.small_working_set() || (moved && iteration % self.check_interval() != 0) {
            return Ok(None);
        }
        let work = &mut *self.work;
        let mut violation = if self.datafit.fit_intercept {
            let mean = if let Some(gram) = &work.gram {
                finite(
                    gram.correlations[work.coefficients.len()],
                    "checking a cached residual mean",
                    iteration,
                )?
            } else {
                work.residual.mean(iteration)?
            };
            mean.abs()
        } else {
            0.0
        };
        for index in 0..work.working.active.len() {
            let j = work.working.active[index];
            let correlation = work.working_correlation(self.matrix, j, self.n, iteration)?;
            violation = violation.max(coordinate_violation(
                work.coefficients[j],
                correlation,
                self.penalty.lambda,
            ));
        }
        work.working.diagnostics.restricted_checks += 1;
        Ok(Some(violation))
    }

    fn expand_strong(&mut self, iteration: usize) -> Result<Option<f64>, Self::Error> {
        let work = &mut *self.work;
        if !work
            .strong
            .prepare_additions(&work.working, &work.screened, self.eligible)
        {
            return Ok(None);
        }
        let mut violation: f64 = 0.0;
        for index in 0..work.strong.active.len() {
            let j = work.strong.active[index];
            let correlation = work.working_correlation(self.matrix, j, self.n, iteration)?;
            let score =
                coordinate_violation(work.coefficients[j], correlation, self.penalty.lambda);
            work.working.scores[j] = score;
            violation = violation.max(score);
        }
        work.working.diagnostics.restricted_checks += 1;
        Ok(work
            .working
            .add_violations(&work.strong.active, self.stationarity_tolerance)
            .then_some(violation))
    }

    fn advance(&mut self, iteration: usize) -> Result<bool, Self::Error> {
        let work = &mut *self.work;
        if let Some(pending) = &mut work.pending_gram {
            // A full check provides the residual and correlations for the switch.
            if work.last_check == iteration && pending.ready() {
                self.matrix
                    .build_gram(work, self.datafit.fit_intercept, self.gram_kernel);
                work.pending_gram = None;
                if work.gram.is_some() {
                    let loss = work.residual.loss(iteration)?;
                    work.refresh_gram(self.datafit.fit_intercept, loss, iteration)?;
                }
            } else {
                pending.record_visits(work.working.active.len());
            }
        }
        if work.gram.is_some() {
            self.advance_sweep::<true>(iteration)
        } else {
            self.advance_sweep::<false>(iteration)
        }
    }
}

impl<M: Design, T: SolverObserver + ?Sized> CoordinateKernel<'_, '_, M, T> {
    fn advance_sweep<const GRAM: bool>(&mut self, iteration: usize) -> Result<bool, M::Error> {
        let work = &mut *self.work;
        let matrix = self.matrix;
        let penalty = self.penalty;
        let datafit = self.datafit;
        let observer = &mut *self.observer;
        let n = self.n;
        let iterations = iteration + 1;
        let mut moved = false;
        #[cfg(feature = "experimental-block-reader")]
        work.cache.begin_sweep();
        for index in 0..work.working.active.len() {
            let j = work.working.active[index];
            work.working.diagnostics.feature_visits += 1;
            let summary = &work.summaries[j];
            if summary.norm_squared == 0.0 {
                continue;
            }
            let column = (!GRAM)
                .then(|| matrix.load(j, &work.working.active, &mut work.cache))
                .transpose()?;
            let correlation = if GRAM {
                work.gram.as_ref().unwrap().correlations[j]
            } else {
                work.residual
                    .dot(column.as_ref().unwrap(), summary, iterations)?
                    / n
            };
            let curvature = summary.norm_squared / n;
            let partial = finite(
                correlation + curvature * work.coefficients[j],
                "computing a coordinate update",
                iterations,
            )?;
            let updated = finite(
                penalty.coordinate_minimum(partial, curvature),
                "solving a coordinate subproblem",
                iterations,
            )?;
            let delta = finite(
                updated - work.coefficients[j],
                "computing a coefficient change",
                iterations,
            )?;
            if delta != 0.0 {
                if GRAM {
                    work.gram.as_mut().unwrap().subtract(j, delta);
                } else {
                    work.residual.subtract_column(
                        column.as_ref().unwrap(),
                        summary,
                        delta,
                        iterations,
                    )?;
                }
                work.coefficients[j] = updated;
                work.working.record_coordinate(j, updated);
                moved = true;
                notify(
                    observer,
                    &work.coefficients,
                    work.intercept,
                    iterations,
                    StepKind::Coordinate { index: j },
                );
            }
        }
        if datafit.fit_intercept {
            let p = work.coefficients.len();
            let delta = if GRAM {
                work.gram.as_ref().unwrap().correlations[p]
            } else {
                work.residual.mean(iterations)?
            };
            work.intercept = finite(work.intercept + delta, "updating the intercept", iterations)?;
            if GRAM {
                work.gram.as_mut().unwrap().subtract(p, delta);
            } else {
                work.residual.offset = finite(
                    work.residual.offset - delta,
                    "updating the intercept residual",
                    iterations,
                )?;
            }
            moved |= delta != 0.0;
            notify(
                observer,
                &work.coefficients,
                work.intercept,
                iterations,
                StepKind::Intercept,
            );
        }
        // A cold ever-active path starts with every eligible feature.
        // After one complete sweep, retain all coordinates that moved and
        // all initial violations. Full checks can reactivate any excluded zero.
        if M::BUFFERED_PATH
            && iteration == 0
            && penalty.lambda > 0.0
            && self.options.working_set_policy == WorkingSetPolicy::Auto
            && work.working.diagnostics.policy == WorkingSetPolicy::EverActive
            && work.working.active.len() == self.eligible
        {
            work.working.restrict_after_first_sweep();
        }
        Ok(moved)
    }
}
