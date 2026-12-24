#[cfg(feature = "experimental-block-reader")]
pub(crate) mod buffered;
use lazymatrix::{ColumnStats, RawColumns};

use super::PathPlan;
use crate::error::finite;
use crate::problem::Prepared;
use crate::solver::coordinate::{Workspace, solve_with_workspace};
use crate::{
    CoordinateDescent, FitError, Gaussian, L1, LassoFit, NullModelDatafit, PathFit, PathOptions,
    PathPenalty, PathSolver, PenaltyMaximum, Problem, RegularizationPathSolver,
};

impl<M> PathSolver<Problem<&M, Gaussian<'_>>, L1> for CoordinateDescent
where
    M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
{
    type Fit = LassoFit;
    type Error = FitError<M::Error>;
    fn solve_path(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        penalties: Vec<L1>,
    ) -> Result<PathFit<LassoFit, L1>, Self::Error> {
        validate_explicit(self, problem, &penalties)?;
        if penalties.is_empty() {
            return Ok(PathFit::explicit(Vec::new(), penalties));
        }
        let prepared = problem.prepare(problem.datafit().fits_intercept())?;
        fit_prepared(
            self,
            prepared,
            *problem.datafit(),
            PathPlan::Explicit(penalties),
        )
    }
}

impl<M, P> RegularizationPathSolver<Problem<&M, Gaussian<'_>>, P> for CoordinateDescent
where
    M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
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
        self.validate(self.criterion(L1::new(1.0)))?;
        problem.datafit().validate(problem.design().nrows())?;
        let prepared = problem.prepare(problem.datafit().fits_intercept())?;
        let gradient = null_gradient(&prepared.matrix, *problem.datafit())?;
        template
            .maximum_penalty(&gradient)
            .map_err(|e| FitError::from_component(e, 0))
    }
    fn solve_regularization_path(
        &self,
        problem: &Problem<&M, Gaussian<'_>>,
        template: &P,
        options: &PathOptions,
    ) -> Result<PathFit<LassoFit, L1>, Self::Error> {
        options.validate()?;
        self.validate(self.criterion(L1::new(1.0)))?;
        problem.datafit().validate(problem.design().nrows())?;
        let prepared = problem.prepare(problem.datafit().fits_intercept())?;
        let gradient = null_gradient(&prepared.matrix, *problem.datafit())?;
        let sequence = options
            .sequence(
                template,
                &gradient,
                prepared.matrix.nrows(),
                prepared.matrix.ncols(),
            )
            .map_err(|e| FitError::from_component(e, 0))?;
        validate_penalties(self, &sequence.penalties)?;
        let null_deviance = super::null_deviance(problem.datafit(), prepared.matrix.nrows())?;
        let plan = PathPlan::Automatic {
            sequence,
            options: *options,
            null_deviance,
        };
        fit_prepared(self, prepared, *problem.datafit(), plan)
    }
}

fn fit_prepared<M: RawColumns<f64> + lazymatrix::MatrixErrorType + ?Sized>(
    solver: &CoordinateDescent,
    prepared: Prepared<&M>,
    datafit: Gaussian<'_>,
    plan: PathPlan<L1>,
) -> Result<PathFit<LassoFit, L1>, FitError<M::Error>> {
    let mut work = Workspace::for_path(&prepared, datafit, solver, plan.penalties())?;
    let path = plan.fit(|point, measure_deviance| {
        let solution = solve_with_workspace(
            &prepared.matrix,
            prepared.gram_kernel,
            datafit,
            point,
            solver,
            &mut work,
        )?;
        let deviance = measure_deviance.then(|| work.deviance()).transpose()?;
        let termination = solution.termination;
        Ok((solution, deviance, termination))
    })?;
    let preprocessing = prepared.into_preprocessing();
    path.try_map_fits(|solution| LassoFit::from_solution(solution, preprocessing.clone()))
}

pub(super) fn validate_explicit<M>(
    solver: &CoordinateDescent,
    problem: &Problem<&M, Gaussian<'_>>,
    penalties: &[L1],
) -> Result<(), FitError<M::Error>>
where
    M: RawColumns<f64> + ColumnStats<f64> + ?Sized,
{
    solver.validate(solver.criterion(L1::new(1.0)))?;
    problem.datafit().validate(problem.design().nrows())?;
    validate_penalties(solver, penalties)
}

pub(super) fn validate_penalties<E>(
    solver: &CoordinateDescent,
    penalties: &[L1],
) -> Result<(), FitError<E>> {
    for &penalty in penalties {
        penalty.validate()?;
        solver.validate(solver.criterion(penalty))?;
    }
    Ok(())
}

pub(super) fn null_gradient<M: RawColumns<f64>, E>(
    matrix: &lazymatrix::LazyMatrix<M>,
    datafit: Gaussian<'_>,
) -> Result<Vec<f64>, FitError<E>> {
    let derivative = null_derivative(datafit)?;
    let sum = finite(derivative.iter().sum(), "summing the null gradient", 0)?;
    (0..matrix.ncols())
        .map(|j| {
            Ok(finite(
                matrix.column(j).dot_with_sum(&derivative, sum),
                "computing the null coefficient gradient",
                0,
            )?)
        })
        .collect()
}

impl<D, Q> PathSolver<Problem<Box<dyn crate::RuntimeDesign + '_>, D>, Q> for CoordinateDescent
where
    D: crate::SmoothDatafit,
    Q: crate::ProximalPenalty,
{
    type Fit = LassoFit;
    type Error = FitError<crate::BackendError>;
    fn solve_path(
        &self,
        _problem: &Problem<Box<dyn crate::RuntimeDesign + '_>, D>,
        _penalties: Vec<Q>,
    ) -> Result<PathFit<LassoFit, Q>, Self::Error> {
        Err(runtime_unsupported())
    }
}

impl<D, P> RegularizationPathSolver<Problem<Box<dyn crate::RuntimeDesign + '_>, D>, P>
    for CoordinateDescent
where
    D: crate::SmoothDatafit + NullModelDatafit,
    P: PathPenalty,
{
    type Fit = LassoFit;
    type Penalty = P::AtStrength;
    type Error = FitError<crate::BackendError>;
    fn maximum_penalty(
        &self,
        _problem: &Problem<Box<dyn crate::RuntimeDesign + '_>, D>,
        _template: &P,
    ) -> Result<PenaltyMaximum, Self::Error> {
        Err(runtime_unsupported())
    }
    fn solve_regularization_path(
        &self,
        _problem: &Problem<Box<dyn crate::RuntimeDesign + '_>, D>,
        _template: &P,
        _options: &PathOptions,
    ) -> Result<PathFit<LassoFit, P::AtStrength>, Self::Error> {
        Err(runtime_unsupported())
    }
}

fn runtime_unsupported<E>() -> FitError<E> {
    crate::error::unsupported(
        "CoordinateDescent",
        "runtime proximal oracles do not expose Gaussian/L1 coordinate updates or a dual certificate",
        "use ProximalGradient for runtime paths, or a typed Gaussian/L1 problem",
    )
}

fn null_derivative<E>(datafit: Gaussian<'_>) -> Result<Vec<f64>, FitError<E>> {
    let intercept = datafit
        .null_intercepts()
        .map_err(|e| FitError::from_component(e, 0))?[0];
    let n = datafit.response().len() as f64;
    let derivative = datafit
        .response()
        .iter()
        .map(|y| finite((intercept - y) / n, "computing the null gradient", 0))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(derivative)
}
