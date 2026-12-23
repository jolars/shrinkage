//! Regularized statistical models with lazy matrix normalization.
//!
//! [`Lasso`] fits Gaussian lasso models using dense or sparse CSC columns.
//! Fits return original-scale parameters, reusable training preprocessing,
//! and explicit convergence diagnostics. See [`Lasso::terminate_on`] for the
//! stopping criterion and [`LassoFit::termination`] before using a fit.
//!
//! The primal objective is `P(beta_0, beta) = F(beta_0, beta) + R(beta)`,
//! with datafit `F`, complete penalty `R`, coefficients `beta`, and intercept
//! `beta_0`. For a feasible dual variable `theta`, the dual objective is
//! `D(theta)` and the duality gap is
//! `G(beta_0, beta, theta) = P(beta_0, beta) - D(theta)`.
//!
//! Enable `faer_v0_24` or its `faer` alias for dense and sparse CSC matrices.
//! Fitting and cross-validation accept borrowed views of both formats.
//!
//! ```
//! # #[cfg(feature = "faer_v0_24")] {
//! use faer::mat;
//! use shrinkage::Lasso;
//!
//! let x = mat![[0.0], [1.0], [2.0]];
//! let fit = Lasso::new(0.1).fit(&x.as_ref(), &[1.0, 3.0, 5.0])?;
//! let predictions = fit.predict(&x)?;
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! [`lazymatrix::IndexedRows`] borrows a raw row selection. Normalization uses
//! only those observations, and predictions retain the original feature scale:
//!
//! ```
//! # #[cfg(feature = "faer_v0_24")] {
//! use faer::mat;
//! use shrinkage::{Lasso, lazymatrix::IndexedRows};
//!
//! let x = mat![[0.0], [100.0], [2.0]];
//! let rows = [0, 2];
//! let training = IndexedRows::new(&x, &rows);
//! let fit = Lasso::new(0.1).fit(&training, &[1.0, 5.0])?;
//! assert_eq!(fit.preprocessing().centers(), Some([1.0].as_slice()));
//! let predictions = fit.predict(&x)?;
//! # }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! Indexed columns filter the source on each traversal. Built-in
//! cross-validation instead copies selected entries into owned fold matrices
//! once, keeping repeated solver sweeps on that storage.

#[cfg(test)]
extern crate self as shrinkage;

pub mod cross_validation;
pub mod datafit;
pub mod error;
#[cfg(feature = "experimental-block-reader")]
pub mod experimental;
pub mod fit;
pub mod layout;
pub mod link;
pub mod model;
pub mod normalization;
#[cfg(feature = "parallel")]
pub mod parallel;
pub mod path;
pub mod penalty;
pub mod problem;
pub mod screening;
pub mod solver;
mod sum;

pub use cross_validation::{
    CrossValidation, CrossValidationDatafit, CrossValidationError, CrossValidationFit,
    CrossValidationPathRequest, CrossValidationResult, FoldAssignments, FoldPath, RowSubset,
    SelectionRule, ValidationFit, ValidationMetric,
};
pub use datafit::{
    Binomial, Datafit, DiagonalHessianDatafit, DifferentiableDatafit, Gaussian, LinkedDatafit,
    MultivariateGaussian, QuadraticModelDatafit, SmoothDatafit,
};
pub use error::FitError as LassoError;
pub use error::{BackendError, FitError};
pub use fit::{
    HybridFit, IrlsFit, LassoFit, MultivariateFit, Preprocessing, ProximalFit, Termination,
};
pub use layout::CoefficientLayout;
pub use link::{ConvexLink, Identity, Link, Logit, Probit, TwiceDifferentiableLink};
pub use model::{Lasso, lasso};
pub use normalization::{Centering, Normalization, QuantileRange, Scaling};
pub use path::{
    Automatic, ErasedPathPenalty, Explicit, NullModelDatafit, PathDatafit, PathFit, PathOptions,
    PathPenalty, PathRequest, PathSolver, PathTermination, PenaltyMaximum,
    RegularizationPathSolver,
};
#[cfg(feature = "parallel")]
pub use path::{ParallelCoordinateDescent, ParallelPathOptions};
pub use penalty::{
    AxisPenalty, ChainFusedLasso, ClusteredLasso, CoordinatePenalty, DisjointGroups, ElasticNet,
    FixedZeroPenalty, GraphFusedLasso, GroupLasso, GroupLinf, HypergraphTotalVariation, L1, Masked,
    Penalty, PenaltyAxis, ProximalPenalty, RestrictedProximalPenalty, Ridge, Scaled, Slope,
    UncoveredPolicy,
};
pub use problem::{
    ConfiguredProblem, DefaultPathSolver, DefaultSolverFor, MatrixDesign, PenalizedProblem,
    Problem, RuntimeDesign, RuntimeMultivariateProblem, RuntimePathPenalty, RuntimePathProblem,
    RuntimeProblem,
};
pub use screening::{
    DualCertificate, GapSafeDatafit, GapSafePenalty, ScreeningDesign, ScreeningDiagnostics,
};
pub use solver::DesignLayout;
pub use solver::{
    CoordinateDescent, HybridCoordinateDescent, HybridStep, InitialPoint, Irls, ObservedSolver,
    ProximalDesign, ProximalGradient, ProximalMatrix, ProximalVector, SelectedColumns, Solver,
    SolverObserver, SolverStep, StepKind, StoppingCriterion, WorkingSetDiagnostics,
    WorkingSetPolicy,
};

/// Matrix capabilities, borrowed columns, and lazy normalization.
pub use lazymatrix;
