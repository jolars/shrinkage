//! Regularization sequences and reusable path-fitting capabilities.

pub(crate) mod coordinate;
mod datafit;
mod irls;
#[cfg(feature = "parallel")]
pub(crate) mod parallel;
mod penalty;
pub(crate) mod proximal;
pub(crate) use proximal::null_state;

pub use datafit::{NullModelDatafit, PathDatafit};
#[cfg(feature = "parallel")]
pub use parallel::{ParallelCoordinateDescent, ParallelPathOptions};
pub use penalty::{ErasedPathPenalty, PathPenalty};

use crate::error::{finite, invalid};
use crate::{FitError, Termination};

/// The smallest strength at which the zero-coefficient model is optimal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PenaltyMaximum {
    /// A finite threshold, including zero when the null gradient is zero.
    Finite(f64),
    /// No finite strength makes the zero-coefficient model optimal.
    Unbounded,
}

impl PenaltyMaximum {
    /// Return the finite threshold, or `None` when no finite threshold exists.
    pub fn finite(self) -> Option<f64> {
        match self {
            Self::Finite(value) => Some(value),
            Self::Unbounded => None,
        }
    }
}

/// Options for a decreasing, log-spaced automatic regularization sequence.
///
/// Defaults to 100 points and an endpoint ratio of `0.0001` when observations
/// outnumber features, or `0.01` otherwise. Automatic paths stop early
/// on deviance by default, after at least five points. Disable early stopping
/// to fit the entire sequence. Losses without deviance support fit every point.
/// Options are checked when fitting. A zero start generates zero strengths.
#[derive(Clone, Copy, Debug)]
#[must_use]
pub struct PathOptions {
    nlambda: usize,
    lambda_min_ratio: Option<f64>,
    lambda_start: Option<f64>,
    early_stopping: bool,
    min_points: usize,
    deviance_change_tolerance: f64,
    deviance_ratio_tolerance: f64,
}

impl PathOptions {
    /// Use the default sequence length and dimension-dependent endpoint ratio.
    pub fn new() -> Self {
        Self {
            nlambda: 100,
            lambda_min_ratio: None,
            lambda_start: None,
            early_stopping: true,
            min_points: 5,
            deviance_change_tolerance: 1e-5,
            deviance_ratio_tolerance: 0.999,
        }
    }

    /// Set a strictly positive number of points; one returns the starting value.
    pub fn nlambda(mut self, count: usize) -> Self {
        self.nlambda = count;
        self
    }

    /// Maximum number of points requested for the automatic sequence.
    pub fn requested_points(&self) -> usize {
        self.nlambda
    }

    /// Set the finite endpoint ratio in `(0, 1]`.
    pub fn lambda_min_ratio(mut self, ratio: f64) -> Self {
        self.lambda_min_ratio = Some(ratio);
        self
    }

    /// Override the starting value with a finite, nonnegative strength.
    /// The result still records the independently calculated true threshold.
    pub fn lambda_start(mut self, value: f64) -> Self {
        self.lambda_start = Some(value);
        self
    }

    /// Enable deviance-based early stopping for automatic paths (the default).
    pub fn early_stopping(mut self, enabled: bool) -> Self {
        self.early_stopping = enabled;
        self
    }

    /// Require this many fitted points before early stopping; defaults to five.
    /// Shorter requested sequences are fitted completely.
    pub fn min_points(mut self, count: usize) -> Self {
        self.min_points = count;
        self
    }

    /// Stop below this fractional decrease in consecutive deviances (`1e-5`).
    /// Zero disables this criterion. Only converged, nonincreasing fits qualify.
    pub fn deviance_change_tolerance(mut self, tolerance: f64) -> Self {
        self.deviance_change_tolerance = tolerance;
        self
    }

    /// Stop at this explained fraction of null deviance; defaults to `0.999`.
    pub fn deviance_ratio_tolerance(mut self, tolerance: f64) -> Self {
        self.deviance_ratio_tolerance = tolerance;
        self
    }

    pub(crate) fn validate<E>(&self) -> Result<(), FitError<E>> {
        if self.nlambda == 0 {
            return Err(invalid("nlambda must be strictly positive"));
        }
        if self.min_points == 0 {
            return Err(invalid("min_points must be strictly positive"));
        }
        if !self.deviance_change_tolerance.is_finite() || self.deviance_change_tolerance < 0.0 {
            return Err(invalid(
                "deviance_change_tolerance must be finite and nonnegative",
            ));
        }
        if !self.deviance_ratio_tolerance.is_finite()
            || self.deviance_ratio_tolerance <= 0.0
            || self.deviance_ratio_tolerance > 1.0
        {
            return Err(invalid(
                "deviance_ratio_tolerance must be finite and in (0, 1]",
            ));
        }
        if self
            .lambda_min_ratio
            .is_some_and(|r| !r.is_finite() || r <= 0.0 || r > 1.0)
        {
            return Err(invalid("lambda_min_ratio must be finite and in (0, 1]"));
        }
        if self.lambda_start.is_some_and(|v| !v.is_finite() || v < 0.0) {
            return Err(invalid("lambda_start must be finite and nonnegative"));
        }
        Ok(())
    }

    pub(crate) fn sequence<P: PathPenalty>(
        &self,
        penalty: &P,
        gradient: &[f64],
        nobs: usize,
        nfeatures: usize,
    ) -> Result<Sequence<P::AtStrength>, FitError> {
        self.validate()?;
        let maximum = penalty.maximum_penalty(gradient)?;
        let start = match self.lambda_start {
            Some(value) => value,
            None => penalty.path_anchor(gradient)?,
        };
        if !start.is_finite() || start < 0.0 {
            return Err(invalid(
                "penalty path anchor must be finite and nonnegative",
            ));
        }
        let ratio = self.endpoint_ratio(nobs, nfeatures);
        let mut lambdas = Vec::with_capacity(self.nlambda);
        for point in 0..self.nlambda {
            let value = if point == 0 || start == 0.0 {
                start
            } else if point + 1 == self.nlambda {
                start * ratio
            } else {
                start * (ratio.ln() * point as f64 / (self.nlambda - 1) as f64).exp()
            };
            lambdas.push(finite(value, "generating a regularization sequence", 0)?);
        }
        let penalties = lambdas
            .iter()
            .map(|&lambda| penalty.at_strength(lambda))
            .collect::<Result<_, _>>()?;
        Ok(Sequence {
            penalties,
            lambdas,
            maximum,
            start,
            diagnostics: PathDiagnostics::default(),
        })
    }

    fn endpoint_ratio(&self, nobs: usize, nfeatures: usize) -> f64 {
        self.lambda_min_ratio
            .unwrap_or(if nobs > nfeatures { 0.0001 } else { 0.01 })
    }

    pub(crate) fn cross_validation(self, nobs: usize, nfeatures: usize) -> (Self, Vec<f64>) {
        let ratio = self.endpoint_ratio(nobs, nfeatures);
        let options = self.lambda_min_ratio(ratio).early_stopping(false);
        let fractions = (0..self.nlambda)
            .map(|point| {
                if point == 0 {
                    1.0
                } else if point + 1 == self.nlambda {
                    ratio
                } else {
                    (ratio.ln() * point as f64 / (self.nlambda - 1) as f64).exp()
                }
            })
            .collect();
        (options, fractions)
    }
}

impl Default for PathOptions {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) struct Sequence<P> {
    pub penalties: Vec<P>,
    lambdas: Vec<f64>,
    maximum: PenaltyMaximum,
    start: f64,
    diagnostics: PathDiagnostics,
}

/// Why path fitting stopped, independently of each model's convergence status.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PathTermination {
    /// Every requested tuning point was fitted.
    #[default]
    Completed,
    /// Consecutive converged fits improved deviance by less than the tolerance.
    DevianceChange,
    /// A converged fit explained the requested fraction of null deviance.
    DevianceRatio,
}

#[derive(Clone, Debug, Default)]
struct PathDiagnostics {
    termination: PathTermination,
    null_deviance: Option<f64>,
    deviances: Option<Vec<f64>>,
}

pub(crate) fn null_deviance<D: NullModelDatafit + ?Sized, E>(
    datafit: &D,
    nobs: usize,
) -> Result<Option<f64>, FitError<E>> {
    let intercepts = datafit
        .null_intercepts()
        .map_err(|e| FitError::from_component(e, 0))?;
    let predictor = intercepts
        .iter()
        .flat_map(|&intercept| std::iter::repeat_n(intercept, nobs))
        .collect::<Vec<_>>();
    datafit
        .deviance(&predictor)
        .map_err(|e| FitError::from_component(e, 0))
}

/// The current penalty and the converged penalty that supplied its warm start.
pub(crate) struct PathPoint<'a, P: ?Sized> {
    pub penalty: &'a P,
    pub previous: Option<&'a P>,
    pub on_path: bool,
}

impl<'a, P: ?Sized> PathPoint<'a, P> {
    pub(crate) fn single(penalty: &'a P) -> Self {
        Self {
            penalty,
            previous: None,
            on_path: false,
        }
    }
}

fn fit_points<P, S, E>(
    penalties: &[P],
    mut fit: impl FnMut(PathPoint<'_, P>) -> Result<(S, Termination, bool), E>,
) -> Result<Vec<S>, E> {
    let mut previous = None;
    let mut solutions = Vec::with_capacity(penalties.len());
    for penalty in penalties {
        let (solution, termination, stop) = fit(PathPoint {
            penalty,
            previous,
            on_path: true,
        })?;
        solutions.push(solution);
        if stop {
            break;
        }
        previous = (termination == Termination::Converged).then_some(penalty);
    }
    Ok(solutions)
}

pub(crate) fn fit_explicit<P, S, E>(
    penalties: &[P],
    mut fit: impl FnMut(PathPoint<'_, P>) -> Result<(S, Termination), E>,
) -> Result<Vec<S>, E> {
    fit_points(penalties, |point| {
        let (solution, termination) = fit(point)?;
        Ok((solution, termination, false))
    })
}

struct PathProgress {
    options: PathOptions,
    points: usize,
    count: usize,
    previous: Option<(f64, bool)>,
    diagnostics: PathDiagnostics,
}

impl PathProgress {
    fn new<E>(
        options: &PathOptions,
        null: Option<f64>,
        points: usize,
    ) -> Result<Self, FitError<E>> {
        if null.is_some_and(|value| !value.is_finite() || value < 0.0) {
            return Err(invalid("null deviance must be finite and nonnegative"));
        }
        Ok(Self {
            options: *options,
            points,
            count: 0,
            previous: None,
            diagnostics: PathDiagnostics {
                null_deviance: null,
                deviances: null.map(|_| Vec::with_capacity(points)),
                ..PathDiagnostics::default()
            },
        })
    }

    fn record<E>(
        &mut self,
        deviance: Option<f64>,
        termination: Termination,
    ) -> Result<bool, FitError<E>> {
        self.count += 1;
        if deviance.is_some_and(|value| !value.is_finite() || value < 0.0) {
            return Err(invalid("path deviance must be finite and nonnegative"));
        }
        let (Some(null), Some(deviances)) = (
            self.diagnostics.null_deviance,
            &mut self.diagnostics.deviances,
        ) else {
            return Ok(false);
        };
        let deviance = deviance
            .ok_or_else(|| invalid("datafit deviance support must be consistent along a path"))?;
        deviances.push(deviance);
        let converged = termination == Termination::Converged;
        if self.options.early_stopping
            && null > 0.0
            && converged
            && self.count >= self.options.min_points
            && self.count < self.points
        {
            if 1.0 - deviance / null >= self.options.deviance_ratio_tolerance {
                self.diagnostics.termination = PathTermination::DevianceRatio;
                return Ok(true);
            }
            if let Some((last, true)) = self.previous {
                if last > 0.0
                    && deviance <= last
                    && (last - deviance) / last < self.options.deviance_change_tolerance
                {
                    self.diagnostics.termination = PathTermination::DevianceChange;
                    return Ok(true);
                }
            }
        }
        self.previous = Some((deviance, converged));
        Ok(false)
    }
}

impl<P> Sequence<P> {
    fn finish(&mut self, progress: PathProgress) {
        self.penalties.truncate(progress.count);
        self.lambdas.truncate(progress.count);
        self.diagnostics = progress.diagnostics;
    }

    pub(crate) fn fit<S, E>(
        &mut self,
        options: &PathOptions,
        null: Option<f64>,
        mut fit: impl FnMut(PathPoint<'_, P>) -> Result<(S, Option<f64>, Termination), FitError<E>>,
    ) -> Result<Vec<S>, FitError<E>> {
        let mut progress = PathProgress::new(options, null, self.penalties.len())?;
        let solutions = fit_points(&self.penalties, |point| {
            let (solution, deviance, termination) = fit(point)?;
            Ok::<_, FitError<E>>((
                solution,
                termination,
                progress.record(deviance, termination)?,
            ))
        })?;
        self.finish(progress);
        Ok(solutions)
    }
}

pub(crate) enum PathPlan<P> {
    Explicit(Vec<P>),
    Automatic {
        sequence: Sequence<P>,
        options: PathOptions,
        null_deviance: Option<f64>,
    },
}

impl<P> PathPlan<P> {
    pub(crate) fn penalties(&self) -> &[P] {
        match self {
            Self::Explicit(penalties) => penalties,
            Self::Automatic { sequence, .. } => &sequence.penalties,
        }
    }

    pub(crate) fn fit<S, E>(
        self,
        mut fit: impl FnMut(
            PathPoint<'_, P>,
            bool,
        ) -> Result<(S, Option<f64>, Termination), FitError<E>>,
    ) -> Result<PathFit<S, P>, FitError<E>> {
        match self {
            Self::Explicit(penalties) => {
                let fits = fit_explicit(&penalties, |point| {
                    let (solution, _, termination) = fit(point, false)?;
                    Ok::<_, FitError<E>>((solution, termination))
                })?;
                Ok(PathFit::explicit(fits, penalties))
            }
            Self::Automatic {
                mut sequence,
                options,
                null_deviance,
            } => {
                let fits = sequence.fit(&options, null_deviance, |point| fit(point, true))?;
                Ok(PathFit::automatic(fits, sequence))
            }
        }
    }
}

/// Owned fits and their penalty settings in path order.
///
/// Parameters and diagnostics belong to each fit. Automatic paths additionally
/// retain scalar strengths and distinguish their starting anchor from a true
/// zero-coefficient threshold. Arbitrary explicit paths have no inferred
/// scalar tuning parameter; inspect their complete penalty settings instead.
#[derive(Clone, Debug)]
#[must_use]
pub struct PathFit<F, P> {
    fits: Vec<F>,
    penalties: Vec<P>,
    lambdas: Option<Vec<f64>>,
    maximum: Option<PenaltyMaximum>,
    start: Option<f64>,
    diagnostics: PathDiagnostics,
}

impl<F, P> PathFit<F, P> {
    /// Build an explicit path from ordered pairs of complete penalties and fits.
    pub fn from_points(points: impl IntoIterator<Item = (P, F)>) -> Self {
        let (penalties, fits) = points.into_iter().unzip();
        Self::explicit(fits, penalties)
    }

    pub(crate) fn explicit(fits: Vec<F>, penalties: Vec<P>) -> Self {
        Self {
            fits,
            penalties,
            lambdas: None,
            maximum: None,
            start: None,
            diagnostics: PathDiagnostics::default(),
        }
    }

    pub(crate) fn automatic(fits: Vec<F>, sequence: Sequence<P>) -> Self {
        Self {
            fits,
            penalties: sequence.penalties,
            lambdas: Some(sequence.lambdas),
            maximum: Some(sequence.maximum),
            start: Some(sequence.start),
            diagnostics: sequence.diagnostics,
        }
    }

    pub(crate) fn with_lambdas(mut self, lambdas: Vec<f64>) -> Self {
        self.lambdas = Some(lambdas);
        self
    }

    pub(crate) fn try_map_fits<G, E>(
        self,
        convert: impl FnMut(F) -> Result<G, E>,
    ) -> Result<PathFit<G, P>, E> {
        Ok(PathFit {
            fits: self
                .fits
                .into_iter()
                .map(convert)
                .collect::<Result<_, _>>()?,
            penalties: self.penalties,
            lambdas: self.lambdas,
            maximum: self.maximum,
            start: self.start,
            diagnostics: self.diagnostics,
        })
    }

    /// Fitted models, including finite results that reached their iteration limit.
    pub fn fits(&self) -> &[F] {
        &self.fits
    }
    /// Complete penalty settings for each fitted point.
    pub fn penalties(&self) -> &[P] {
        &self.penalties
    }
    /// Scalar strengths for generated paths and explicit lasso lambda paths.
    pub fn lambdas(&self) -> Option<&[f64]> {
        self.lambdas.as_deref()
    }
    /// True zero-coefficient threshold, calculated for automatic paths.
    pub fn maximum_penalty(&self) -> Option<PenaltyMaximum> {
        self.maximum
    }
    /// Starting anchor used for an automatic path, including a caller override.
    pub fn lambda_start(&self) -> Option<f64> {
        self.start
    }
    /// Path completion or early stopping, independent of per-model convergence.
    pub fn termination(&self) -> PathTermination {
        self.diagnostics.termination
    }
    /// Averaged deviance of the automatic path's optimized zero-coefficient model.
    /// Unavailable for explicit paths and losses without deviance support.
    pub fn null_deviance(&self) -> Option<f64> {
        self.diagnostics.null_deviance
    }
    /// Averaged original-loss deviances, aligned with the fitted automatic points.
    /// Unavailable for explicit paths and losses without deviance support.
    pub fn deviances(&self) -> Option<&[f64]> {
        self.diagnostics.deviances.as_deref()
    }
    /// Number of fitted points.
    pub fn len(&self) -> usize {
        self.fits.len()
    }
    /// Whether the path contains no points.
    pub fn is_empty(&self) -> bool {
        self.fits.is_empty()
    }
    /// Iterate over corresponding penalty settings and fits.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (&P, &F)> {
        self.penalties.iter().zip(&self.fits)
    }
    /// Consume the result and recover its fits and complete penalty settings.
    pub fn into_parts(self) -> (Vec<F>, Vec<P>) {
        (self.fits, self.penalties)
    }
}

/// Fit an explicit penalty sequence using one prepared problem and workspace.
pub trait PathSolver<Problem, P> {
    /// Owned model at each point.
    type Fit;
    /// Validation, component, numerical, or backend failure.
    type Error;
    /// Fit points in caller order, retaining iteration-limit warm starts.
    ///
    /// # Errors
    /// Returns errors without a partial path. No penalty cloning is required.
    fn solve_path(
        &self,
        problem: &Problem,
        penalties: Vec<P>,
    ) -> Result<PathFit<Self::Fit, P>, Self::Error>;
}

/// Generate and fit a family-specific regularization path with one preparation.
pub trait RegularizationPathSolver<Problem, P> {
    /// Owned model at each point.
    type Fit;
    /// Complete penalty type retained in the result.
    type Penalty;
    /// Validation, component, numerical, or backend failure.
    type Error;
    /// Calculate the true zero-coefficient threshold on the optimization scale.
    ///
    /// # Errors
    /// Reject undefined null models or invalid components and preserve backend errors.
    fn maximum_penalty(
        &self,
        problem: &Problem,
        template: &P,
    ) -> Result<PenaltyMaximum, Self::Error>;
    /// Generate and fit a path, starting from the optimized null intercepts.
    /// Automatic paths may stop early according to [`PathOptions`].
    ///
    /// # Errors
    /// Reject invalid sequence options or fitting failures without a partial path.
    fn solve_regularization_path(
        &self,
        problem: &Problem,
        template: &P,
        options: &PathOptions,
    ) -> Result<PathFit<Self::Fit, Self::Penalty>, Self::Error>;
}

/// Fit these complete penalties in the supplied order.
#[derive(Clone, Debug)]
pub struct Explicit<P>(pub(crate) Vec<P>);

impl<P> Explicit<P> {
    /// Take ownership of the path candidates.
    pub fn new(penalties: Vec<P>) -> Self {
        Self(penalties)
    }
}

/// Generate a path from a penalty template and sequence options.
#[derive(Clone, Debug)]
pub struct Automatic<P> {
    pub(crate) template: P,
    pub(crate) options: PathOptions,
}

impl<P> Automatic<P> {
    /// Use the template to construct a complete penalty at each generated strength.
    pub fn new(template: P, options: PathOptions) -> Self {
        Self { template, options }
    }
}

/// Penalty candidates for a path fitted by a particular solver.
pub trait PathRequest<I, S> {
    /// Owned model at each point.
    type Fit;
    /// Complete penalty retained at each point.
    type Penalty;
    /// Validation, numerical, or backend failure.
    type Error;

    /// Fit this request using the supplied problem and solver.
    ///
    /// # Errors
    /// Returns validation or fitting errors without a partial path.
    fn fit_path(
        self,
        problem: &I,
        solver: &S,
    ) -> Result<PathFit<Self::Fit, Self::Penalty>, Self::Error>;
}

impl<I, S: PathSolver<I, P>, P> PathRequest<I, S> for Explicit<P> {
    type Fit = S::Fit;
    type Penalty = P;
    type Error = S::Error;

    fn fit_path(self, problem: &I, solver: &S) -> Result<PathFit<S::Fit, P>, S::Error> {
        solver.solve_path(problem, self.0)
    }
}

impl<I, S: RegularizationPathSolver<I, P>, P> PathRequest<I, S> for Automatic<P> {
    type Fit = S::Fit;
    type Penalty = S::Penalty;
    type Error = S::Error;

    fn fit_path(self, problem: &I, solver: &S) -> Result<PathFit<S::Fit, S::Penalty>, S::Error> {
        solver.solve_regularization_path(problem, &self.template, &self.options)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::L1;

    #[test]
    fn only_a_converged_immediately_preceding_point_supplies_path_candidates() {
        use std::convert::Infallible;
        let results = fit_explicit(&[3, 2, 1, 0], |point| {
            let termination = if *point.penalty == 2 {
                Termination::IterationLimit
            } else {
                Termination::Converged
            };
            Ok::<_, Infallible>((point.previous.copied(), termination))
        })
        .unwrap();
        assert_eq!(results, [None, Some(3), None, Some(1)]);
    }

    #[test]
    fn unconverged_points_never_trigger_deviance_stopping() {
        let options = PathOptions::new()
            .nlambda(8)
            .min_points(2)
            .deviance_change_tolerance(0.1)
            .deviance_ratio_tolerance(1.0);
        let mut sequence = options.sequence(&L1::new(1.0), &[1.0], 2, 1).unwrap();
        let mut point = 0;
        let solutions = sequence
            .fit::<_, std::convert::Infallible>(&options, Some(1.0), |_| {
                point += 1;
                let termination = if point == 2 {
                    Termination::IterationLimit
                } else {
                    Termination::Converged
                };
                Ok(((), Some(if point <= 2 { 0.6 } else { 0.59 }), termination))
            })
            .unwrap();
        assert_eq!(solutions.len(), 4);
        assert_eq!(sequence.penalties.len(), 4);
        assert_eq!(
            sequence.diagnostics.termination,
            PathTermination::DevianceChange
        );
        let mut sequence = options.sequence(&L1::new(1.0), &[1.0], 2, 1).unwrap();
        let solutions = sequence
            .fit::<_, std::convert::Infallible>(&options, Some(1.0), |_| {
                Ok(((), Some(0.0), Termination::IterationLimit))
            })
            .unwrap();
        assert_eq!(solutions.len(), 8);
        assert_eq!(sequence.diagnostics.termination, PathTermination::Completed);
    }

    #[test]
    fn invalid_deviances_and_missing_values_are_errors() {
        let options = PathOptions::new().nlambda(2);
        for deviance in [Some(f64::NAN), Some(f64::INFINITY), Some(-1.0), None] {
            let mut sequence = options.sequence(&L1::new(1.0), &[1.0], 2, 1).unwrap();
            assert!(
                sequence
                    .fit::<_, std::convert::Infallible>(&options, Some(1.0), |_| {
                        Ok(((), deviance, Termination::Converged))
                    })
                    .is_err()
            );
        }
    }
}
