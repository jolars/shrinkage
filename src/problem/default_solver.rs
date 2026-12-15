use super::Problem;
use crate::{
    Automatic, Binomial, CoordinateDescent, ElasticNet, Explicit, Gaussian, Irls, L1, PathPenalty,
    ProximalGradient, ProximalPenalty, Ridge, SmoothDatafit,
};

/// A datafit's default solver for a complete penalty type.
///
/// Gaussian L1 uses coordinate descent. Gaussian ridge and elastic net use
/// IRLS, as do the three separable penalties with binomial loss. Boxed smooth
/// losses with proximal penalties use proximal gradient.
///
/// The selected solver must also support the design backend and the requested
/// operation. Implement this trait on a custom datafit to provide a default,
/// or select a solver directly with [`Problem::with_solver`].
pub trait DefaultSolverFor<P> {
    /// Settings for the default solver.
    type Solver: Default;
}

impl DefaultSolverFor<L1> for Gaussian<'_> {
    type Solver = CoordinateDescent;
}

impl DefaultSolverFor<Ridge> for Gaussian<'_> {
    type Solver = Irls;
}

impl DefaultSolverFor<ElasticNet> for Gaussian<'_> {
    type Solver = Irls;
}

impl DefaultSolverFor<L1> for Binomial<'_> {
    type Solver = Irls;
}

impl DefaultSolverFor<Ridge> for Binomial<'_> {
    type Solver = Irls;
}

impl DefaultSolverFor<ElasticNet> for Binomial<'_> {
    type Solver = Irls;
}

impl<D: SmoothDatafit + ?Sized, P: ProximalPenalty> DefaultSolverFor<P> for Box<D> {
    type Solver = ProximalGradient;
}

/// Select the default solver for a path request before preparing the design.
///
/// Explicit paths use the supplied penalty type and automatic paths use the
/// generated penalty type. Cross-validation reuses the selected solver across
/// the training-fold paths and full-data refit.
pub trait DefaultPathSolver<I> {
    /// Settings for the default solver.
    type Solver: Default;
}

impl<X, D, P> DefaultPathSolver<Problem<X, D>> for Explicit<P>
where
    D: DefaultSolverFor<P>,
{
    type Solver = D::Solver;
}

impl<X, D, P> DefaultPathSolver<Problem<X, D>> for Automatic<P>
where
    P: PathPenalty,
    D: DefaultSolverFor<P::AtStrength>,
{
    type Solver = D::Solver;
}
