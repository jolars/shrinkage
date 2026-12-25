//! Solver capabilities, configuration, and stopping rules.

mod column_products;
pub(crate) mod gram;
mod layout;
pub use layout::DesignLayout;
mod observer;
mod point;
mod strong;
pub(crate) mod working_set;
pub use observer::{InitialPoint, ObservedSolver, SolverObserver, SolverStep, StepKind};
pub use working_set::{WorkingSetDiagnostics, WorkingSetPolicy};

pub(crate) mod coordinate;
pub(crate) mod hybrid;
pub(crate) mod irls;
pub(crate) mod proximal;

pub use crate::path::{PathSolver, RegularizationPathSolver};
pub use hybrid::{HybridCoordinateDescent, HybridStep};
pub use irls::Irls;
pub use proximal::{ProximalDesign, ProximalGradient, SelectedColumns};

use crate::error::{finite, invalid, unsupported};
use crate::{FitError, L1, SmoothDatafit};

/// A solver for a supported problem type.
///
/// Implementations own their compatibility bounds and result and error types.
/// Unsupported typed combinations have no implementation. Runtime selections
/// may return [`FitError::UnsupportedCombination`] with a supported alternative.
pub trait Solver<I, P> {
    /// Owned result returned after fitting.
    type Fit;
    /// Input, numerical, or backend failure.
    type Error;

    /// Fit a problem using this solver.
    ///
    /// # Errors
    /// Returns an error if validation or a required numerical operation fails.
    fn solve(&self, problem: &I, penalty: &P) -> Result<Self::Fit, Self::Error>;
}

/// Cyclic coordinate descent settings for Gaussian lasso.
///
/// Small working sets use restricted KKT checks to widen the search when the
/// violation reaches 30% of the last wider check's violation or the KKT
/// tolerance if larger. Full checks refresh residuals and establish convergence.
#[derive(Clone, Copy, Debug)]
pub struct CoordinateDescent {
    stopping_criterion: Option<StoppingCriterion>,
    max_iterations: usize,
    screening: bool,
    precompute_gram: Option<bool>,
    #[cfg(feature = "experimental-block-reader")]
    buffered_cache_bytes: usize,
    working_set_policy: WorkingSetPolicy,
}

impl CoordinateDescent {
    /// Use a relative duality-gap tolerance of `1e-6` and at most 10,000 sweeps.
    /// Zero-penalty problems use the lasso's absolute KKT default instead.
    pub fn new() -> Self {
        Self {
            stopping_criterion: None,
            max_iterations: 10_000,
            screening: true,
            precompute_gram: None,
            #[cfg(feature = "experimental-block-reader")]
            buffered_cache_bytes: 0,
            working_set_policy: WorkingSetPolicy::Auto,
        }
    }

    /// Set the absolute KKT tolerance, checked when fitting.
    pub fn tolerance(mut self, tolerance: f64) -> Self {
        self.stopping_criterion = Some(StoppingCriterion::kkt_violation(tolerance));
        self
    }

    /// Select a stopping criterion with its own tolerances.
    pub fn terminate_on(mut self, criterion: StoppingCriterion) -> Self {
        self.stopping_criterion = Some(criterion);
        self
    }

    /// Set the maximum number of sweeps over the current working set, checked when fitting.
    pub fn max_iterations(mut self, max_iterations: usize) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    /// Enable Gap Safe zero restrictions in single fits and paths.
    /// At zero penalty every coefficient remains eligible for selection.
    pub fn screening(mut self, enabled: bool) -> Self {
        self.screening = enabled;
        self
    }

    /// Precompute dense column cross-products for coordinate sweeps.
    ///
    /// For paths of at least eight points with more rows than features, the
    /// solver estimates when coordinate visits will repay the build cost.
    /// Automatic caches use at most 16 MiB per design.
    /// Single fits default to residual updates. This setter overrides that
    /// choice. Setting it to `true` builds the `O(p²)` cache at the first sweep.
    /// Path points share the cache once it is built.
    /// The cache also supports duality-gap checks without an intercept or
    /// column centering. The solver recomputes correlations from training
    /// rows periodically and whenever rounding could affect convergence.
    /// Designs without dense column access use residual updates.
    pub fn precompute_gram(mut self, enabled: bool) -> Self {
        self.precompute_gram = Some(enabled);
        self
    }

    /// Limit cached raw column data for a buffered Gaussian lasso call, in bytes.
    ///
    /// The default is zero. Parallel cross-validation divides the budget
    /// equally among concurrent folds. The full-data refit can use the entire
    /// budget once the folds finish. Each fit also needs a read buffer,
    /// one scratch column and cache metadata outside this budget.
    /// In-memory and borrowed columns do not use the cache.
    #[cfg(feature = "experimental-block-reader")]
    pub fn buffered_cache_bytes(mut self, bytes: usize) -> Self {
        self.buffered_cache_bytes = bytes;
        self
    }

    #[cfg(all(feature = "experimental-block-reader", feature = "parallel"))]
    pub(crate) fn for_concurrent_folds(self, workers: usize) -> Self {
        self.buffered_cache_bytes(self.buffered_cache_bytes / workers)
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
}

impl Default for CoordinateDescent {
    fn default() -> Self {
        Self::new()
    }
}

/// A convergence check with tolerances in its own units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StoppingCriterion {
    /// Stop when the certified duality gap is at most
    /// `absolute + relative * null_loss`.
    DualityGap {
        /// Absolute gap tolerance.
        absolute: f64,
        /// Tolerance relative to the averaged zero-coefficient loss, with the
        /// intercept optimized when enabled.
        relative: f64,
    },
    /// Stop when the maximum absolute KKT violation is at most `absolute`.
    KktViolation {
        /// Absolute KKT tolerance.
        absolute: f64,
    },
    /// Stop when the infinity norm of the proximal-gradient mapping, including
    /// the unpenalized intercept derivative, is at most `absolute`.
    ProximalGradientMapping {
        /// Absolute stationarity tolerance on the optimization scale.
        absolute: f64,
    },
}

impl StoppingCriterion {
    /// Select a relative duality-gap tolerance.
    pub const fn duality_gap(relative: f64) -> Self {
        Self::DualityGap {
            absolute: 0.0,
            relative,
        }
    }

    /// Select an absolute KKT tolerance.
    pub const fn kkt_violation(absolute: f64) -> Self {
        Self::KktViolation { absolute }
    }

    /// Select an absolute proximal-gradient mapping tolerance.
    pub const fn proximal_gradient_mapping(absolute: f64) -> Self {
        Self::ProximalGradientMapping { absolute }
    }

    pub(crate) fn uses_gap(self) -> bool {
        matches!(self, Self::DualityGap { .. })
    }

    pub(super) fn stationarity_tolerance(self, threshold: f64) -> f64 {
        // Working-set and inner-solve targets use mapping units.
        if self.uses_gap() { 0.0 } else { threshold }
    }

    fn validate_gap<E>(absolute: f64, relative: f64) -> Result<(), FitError<E>> {
        if !absolute.is_finite()
            || !relative.is_finite()
            || absolute < 0.0
            || relative < 0.0
            || (absolute == 0.0 && relative == 0.0)
        {
            return Err(invalid(
                "duality-gap tolerances must be finite, nonnegative, and at least one positive",
            ));
        }
        Ok(())
    }

    pub(super) fn proximal_threshold<D: SmoothDatafit + ?Sized, E>(
        self,
        datafit: &D,
        solver: &'static str,
    ) -> Result<f64, FitError<E>> {
        match self {
            Self::ProximalGradientMapping { absolute } => {
                if !absolute.is_finite() || absolute <= 0.0 {
                    return Err(invalid(
                        "proximal-gradient mapping tolerance must be finite and strictly positive",
                    ));
                }
                Ok(absolute)
            }
            Self::DualityGap { absolute, relative } => {
                Self::validate_gap(absolute, relative)?;
                let loss = datafit.gap_safe().ok_or_else(|| gap_unavailable(solver))?;
                if relative == 0.0 {
                    return Ok(absolute);
                }
                let null_loss = loss
                    .null_loss()
                    .map_err(|error| FitError::from_component(error, 0))?
                    .ok_or_else(|| {
                        unsupported(
                            solver,
                            "the datafit does not provide a null loss for relative gap stopping",
                            "select an absolute duality gap or StoppingCriterion::proximal_gradient_mapping",
                        )
                    })?;
                if !null_loss.is_finite() || null_loss < 0.0 {
                    return Err(invalid("null loss must be finite and nonnegative"));
                }
                Ok(finite(
                    absolute + relative * null_loss,
                    "computing the duality-gap threshold",
                    0,
                )?)
            }
            Self::KktViolation { .. } => Err(unsupported(
                solver,
                "KKT violation stopping is not implemented for this solver",
                "select StoppingCriterion::proximal_gradient_mapping or a supported duality gap",
            )),
        }
    }
}

pub(crate) fn gap_unavailable<E>(solver: &'static str) -> FitError<E> {
    unsupported(
        solver,
        "duality-gap stopping requires certificate support from the design, datafit, and penalty",
        "select StoppingCriterion::proximal_gradient_mapping",
    )
}

impl CoordinateDescent {
    pub(crate) fn criterion(&self, penalty: L1) -> StoppingCriterion {
        self.stopping_criterion.unwrap_or_else(|| {
            if penalty.lambda == 0.0 {
                StoppingCriterion::kkt_violation(1e-6)
            } else {
                StoppingCriterion::duality_gap(1e-6)
            }
        })
    }

    pub(crate) fn validate<E>(&self, criterion: StoppingCriterion) -> Result<(), FitError<E>> {
        self.working_set_policy.validate()?;
        match criterion {
            StoppingCriterion::ProximalGradientMapping { .. } => {
                return Err(unsupported(
                    "CoordinateDescent",
                    "proximal-gradient mapping is not implemented for coordinate descent",
                    "select KKT violation or duality gap",
                ));
            }
            StoppingCriterion::KktViolation { absolute } => {
                if !absolute.is_finite() || absolute <= 0.0 {
                    return Err(invalid(
                        "KKT tolerance must be finite and strictly positive",
                    ));
                }
            }
            StoppingCriterion::DualityGap { absolute, relative } => {
                StoppingCriterion::validate_gap(absolute, relative)?;
            }
        }
        if self.max_iterations == 0 {
            return Err(invalid("max_iterations must be strictly positive"));
        }
        Ok(())
    }
}
