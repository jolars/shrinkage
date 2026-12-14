//! Owned fitted parameters and proximal-gradient diagnostics.

use lazymatrix::RawColumns;

use super::{Preprocessing, Termination, back_transform, predict};
use crate::{LassoError, StoppingCriterion};

/// Owned original-scale parameters and proximal-gradient diagnostics.
///
/// The objective and convergence checks use optimization-scale coefficients.
/// Supported fits with screening or gap stopping report a dual certificate.
#[derive(Clone, Debug)]
#[must_use]
pub struct ProximalFit {
    coefficients: Vec<f64>,
    intercept: f64,
    preprocessing: Preprocessing,
    termination: Termination,
    iterations: usize,
    approximate_prox_steps: usize,
    objective: f64,
    stopping_criterion: StoppingCriterion,
    stopping_value: f64,
    stopping_threshold: f64,
    step: f64,
    certificate: Option<crate::DualCertificate>,
    screening: crate::ScreeningDiagnostics,
    working_set: crate::WorkingSetDiagnostics,
}

impl ProximalFit {
    /// Feasible observation-scale dual vector, when a certificate was constructed.
    pub fn dual_certificate(&self) -> Option<&[f64]> {
        self.certificate
            .as_ref()
            .map(crate::DualCertificate::dual_vector)
    }

    /// Dual objective `D(theta)`, when a certificate was constructed.
    pub fn dual_objective(&self) -> Option<f64> {
        self.certificate
            .as_ref()
            .map(crate::DualCertificate::dual_objective)
    }

    /// Padded `G(beta_0, beta, theta)`, independently of stopping choice.
    pub fn duality_gap(&self) -> Option<f64> {
        self.certificate
            .as_ref()
            .map(crate::DualCertificate::duality_gap)
    }

    /// Work and dimension reductions certified by Gap Safe screening.
    pub fn screening_diagnostics(&self) -> &crate::ScreeningDiagnostics {
        &self.screening
    }

    /// Work performed by the working-set policy.
    pub fn working_set_diagnostics(&self) -> &crate::WorkingSetDiagnostics {
        &self.working_set
    }

    /// Original-scale coefficients, in training-column order.
    pub fn coefficients(&self) -> &[f64] {
        &self.coefficients
    }
    /// Original-scale intercept, including the correction for centering.
    pub fn intercept(&self) -> f64 {
        self.intercept
    }
    /// Training normalization metadata, reused for predictions.
    pub fn preprocessing(&self) -> &Preprocessing {
        &self.preprocessing
    }
    /// Whether the fit converged or exhausted its iteration budget.
    pub fn termination(&self) -> Termination {
        self.termination
    }
    /// Number of accepted proximal updates.
    pub fn iterations(&self) -> usize {
        self.iterations
    }
    /// Number of accepted proximal updates computed by PDHG.
    pub fn approximate_prox_steps(&self) -> usize {
        self.approximate_prox_steps
    }
    /// Final primal objective `P(beta_0, beta) = F(beta_0, beta) + R(beta)`.
    pub fn objective(&self) -> f64 {
        self.objective
    }
    /// Criterion selected for this fit.
    pub fn stopping_criterion(&self) -> StoppingCriterion {
        self.stopping_criterion
    }
    /// Value of the selected criterion at the returned parameters.
    /// The mapping is the infinity norm of `(beta - prox(beta - step * gradient)) / step`,
    /// maximized with the absolute free-intercept derivative. Gap stopping
    /// uses the padded [`Self::duality_gap`].
    pub fn stopping_value(&self) -> f64 {
        self.stopping_value
    }
    /// Absolute threshold in the units of the selected criterion.
    pub fn stopping_threshold(&self) -> f64 {
        self.stopping_threshold
    }
    /// Step size at termination.
    pub fn step_size(&self) -> f64 {
        self.step
    }

    /// Predict from raw columns using original-scale parameters.
    ///
    /// # Errors
    /// Reject feature-count mismatches, invalid entries, or nonfinite arithmetic.
    pub fn predict<M: RawColumns<f64> + ?Sized>(&self, x: &M) -> Result<Vec<f64>, LassoError> {
        predict(&self.coefficients, self.intercept, self.iterations, x)
    }

    pub(crate) fn from_solution<E>(
        solution: crate::solver::proximal::Solution,
        preprocessing: Preprocessing,
    ) -> Result<Self, LassoError<E>> {
        let (coefficients, intercept) = back_transform(
            solution.coefficients,
            solution.intercept,
            &preprocessing,
            solution.iterations,
        )?;
        Ok(Self {
            coefficients,
            intercept,
            preprocessing,
            termination: solution.termination,
            iterations: solution.iterations,
            approximate_prox_steps: solution.approximate_prox_steps,
            objective: solution.objective,
            stopping_criterion: solution.stopping_criterion,
            stopping_value: solution.stopping_value,
            stopping_threshold: solution.stopping_threshold,
            step: solution.step,
            certificate: solution.certificate,
            screening: solution.screening,
            working_set: solution.working_set,
        })
    }
}
