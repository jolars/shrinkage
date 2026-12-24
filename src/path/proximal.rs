use faer::Col;
use lazymatrix::{ColumnStats, MatTransposeVecInto, MatVecInto, RawColumns};

use super::PathPlan;
use crate::error::{finite, invalid};
use crate::solver::proximal::{NativeDesign, Solution, Workspace, iterate_with_workspace};
use crate::{
    BackendError, FitError, NullModelDatafit, PathFit, PathOptions, PathPenalty, PathSolver,
    PenaltyMaximum, Problem, ProximalDesign, ProximalFit, ProximalGradient, ProximalPenalty,
    RegularizationPathSolver, RuntimeDesign, SmoothDatafit,
};

impl<M, D, Q> PathSolver<Problem<&M, D>, Q> for ProximalGradient
where
    M: RawColumns<f64>
        + ColumnStats<f64>
        + MatVecInto<Col<f64>>
        + MatTransposeVecInto<Col<f64>>
        + ?Sized,
    D: SmoothDatafit,
    Q: ProximalPenalty,
{
    type Fit = ProximalFit;
    type Error = FitError<M::Error>;
    fn solve_path(
        &self,
        problem: &Problem<&M, D>,
        penalties: Vec<Q>,
    ) -> Result<PathFit<ProximalFit, Q>, Self::Error> {
        let threshold = self.stopping_threshold(problem.datafit())?;
        validate_rows(problem.design().nrows(), problem.datafit())?;
        if penalties.is_empty() {
            return Ok(PathFit::explicit(Vec::new(), penalties));
        }
        let prepared = problem.prepare(problem.datafit().fits_intercept())?;
        let mut design = NativeDesign::new_screenable(prepared);
        let path = fit_prepared(
            &mut design,
            problem.datafit(),
            self,
            threshold,
            0.0,
            PathPlan::Explicit(penalties),
            |_| Ok(None),
        )?;
        let preprocessing = design.into_preprocessing();
        path.try_map_fits(|solution| ProximalFit::from_solution(solution, preprocessing.clone()))
    }
}

impl<M, D, P> RegularizationPathSolver<Problem<&M, D>, P> for ProximalGradient
where
    M: RawColumns<f64>
        + ColumnStats<f64>
        + MatVecInto<Col<f64>>
        + MatTransposeVecInto<Col<f64>>
        + ?Sized,
    D: SmoothDatafit + NullModelDatafit,
    P: PathPenalty,
    P::AtStrength: ProximalPenalty,
{
    type Fit = ProximalFit;
    type Penalty = P::AtStrength;
    type Error = FitError<M::Error>;
    fn maximum_penalty(
        &self,
        problem: &Problem<&M, D>,
        template: &P,
    ) -> Result<PenaltyMaximum, Self::Error> {
        self.stopping_threshold(problem.datafit())?;
        validate_rows(problem.design().nrows(), problem.datafit())?;
        let prepared = problem.prepare(problem.datafit().fits_intercept())?;
        let mut design = NativeDesign::new_screenable(prepared);
        let (_, gradient) = null_state(&mut design, problem.datafit())?;
        template
            .maximum_penalty(&gradient)
            .map_err(|e| FitError::from_component(e, 0))
    }
    fn solve_regularization_path(
        &self,
        problem: &Problem<&M, D>,
        template: &P,
        options: &PathOptions,
    ) -> Result<PathFit<ProximalFit, P::AtStrength>, Self::Error> {
        options.validate()?;
        let threshold = self.stopping_threshold(problem.datafit())?;
        validate_rows(problem.design().nrows(), problem.datafit())?;
        let prepared = problem.prepare(problem.datafit().fits_intercept())?;
        let mut design = NativeDesign::new_screenable(prepared);
        let path = automatic(
            &mut design,
            problem.datafit(),
            template,
            self,
            options,
            threshold,
        )?;
        let preprocessing = design.into_preprocessing();
        path.try_map_fits(|solution| ProximalFit::from_solution(solution, preprocessing.clone()))
    }
}

impl<D, Q> PathSolver<Problem<Box<dyn RuntimeDesign + '_>, D>, Q> for ProximalGradient
where
    D: SmoothDatafit,
    Q: ProximalPenalty,
{
    type Fit = ProximalFit;
    type Error = FitError<BackendError>;
    fn solve_path(
        &self,
        problem: &Problem<Box<dyn RuntimeDesign + '_>, D>,
        penalties: Vec<Q>,
    ) -> Result<PathFit<ProximalFit, Q>, Self::Error> {
        let threshold = self.stopping_threshold(problem.datafit())?;
        validate_rows(problem.design().nrows(), problem.datafit())?;
        if penalties.is_empty() {
            return Ok(PathFit::explicit(Vec::new(), penalties));
        }
        let mut design = problem.design().prepare(
            problem.normalization(),
            problem.centers(),
            problem.scales(),
            problem.datafit().fits_intercept(),
        )?;
        let path = fit_prepared(
            design.as_mut(),
            problem.datafit(),
            self,
            threshold,
            0.0,
            PathPlan::Explicit(penalties),
            |_| Ok(None),
        )?;
        let preprocessing = design.into_preprocessing();
        path.try_map_fits(|solution| ProximalFit::from_solution(solution, preprocessing.clone()))
    }
}

impl<D, P> RegularizationPathSolver<Problem<Box<dyn RuntimeDesign + '_>, D>, P> for ProximalGradient
where
    D: SmoothDatafit + NullModelDatafit,
    P: PathPenalty,
    P::AtStrength: ProximalPenalty,
{
    type Fit = ProximalFit;
    type Penalty = P::AtStrength;
    type Error = FitError<BackendError>;
    fn maximum_penalty(
        &self,
        problem: &Problem<Box<dyn RuntimeDesign + '_>, D>,
        template: &P,
    ) -> Result<PenaltyMaximum, Self::Error> {
        self.stopping_threshold(problem.datafit())?;
        validate_rows(problem.design().nrows(), problem.datafit())?;
        let mut design = problem.design().prepare(
            problem.normalization(),
            problem.centers(),
            problem.scales(),
            problem.datafit().fits_intercept(),
        )?;
        let (_, gradient) = null_state(design.as_mut(), problem.datafit())?;
        template
            .maximum_penalty(&gradient)
            .map_err(|e| FitError::from_component(e, 0))
    }
    fn solve_regularization_path(
        &self,
        problem: &Problem<Box<dyn RuntimeDesign + '_>, D>,
        template: &P,
        options: &PathOptions,
    ) -> Result<PathFit<ProximalFit, P::AtStrength>, Self::Error> {
        options.validate()?;
        let threshold = self.stopping_threshold(problem.datafit())?;
        validate_rows(problem.design().nrows(), problem.datafit())?;
        let mut design = problem.design().prepare(
            problem.normalization(),
            problem.centers(),
            problem.scales(),
            problem.datafit().fits_intercept(),
        )?;
        let path = automatic(
            design.as_mut(),
            problem.datafit(),
            template,
            self,
            options,
            threshold,
        )?;
        let preprocessing = design.into_preprocessing();
        path.try_map_fits(|solution| ProximalFit::from_solution(solution, preprocessing.clone()))
    }
}

fn validate_rows<D: SmoothDatafit, E>(nrows: usize, datafit: &D) -> Result<(), FitError<E>> {
    if datafit.n_obs() != nrows {
        return Err(invalid(
            "datafit observation count must match training rows",
        ));
    }
    Ok(())
}

pub(crate) fn null_state<O, D>(
    design: &mut O,
    datafit: &D,
) -> Result<(f64, Vec<f64>), FitError<O::Error>>
where
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit + NullModelDatafit,
{
    let intercepts = datafit
        .null_intercepts()
        .map_err(|e| FitError::from_component(e, 0))?;
    if intercepts.len() != 1
        || !intercepts[0].is_finite()
        || (!datafit.fits_intercept() && intercepts[0] != 0.0)
    {
        return Err(invalid(
            "a vector datafit must return one finite null intercept, zero when disabled",
        ));
    }
    let predictor = vec![intercepts[0]; design.nrows()];
    let mut derivative = vec![0.0; design.nrows()];
    datafit
        .gradient(&predictor, &mut derivative)
        .map_err(|e| FitError::from_component(e, 0))?;
    for &value in &derivative {
        finite(value, "checking the null gradient", 0)?;
    }
    let mut gradient = vec![0.0; design.ncols()];
    design.transpose(&derivative, &mut gradient)?;
    Ok((intercepts[0], gradient))
}

fn automatic<O, D, P>(
    design: &mut O,
    datafit: &D,
    template: &P,
    solver: &ProximalGradient,
    options: &PathOptions,
    threshold: f64,
) -> Result<PathFit<Solution, P::AtStrength>, FitError<O::Error>>
where
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit + NullModelDatafit,
    P: PathPenalty,
    P::AtStrength: ProximalPenalty,
{
    let (intercept, gradient) = null_state(design, datafit)?;
    let sequence = options
        .sequence(template, &gradient, design.nrows(), design.ncols())
        .map_err(|e| FitError::from_component(e, 0))?;
    let null_deviance = super::null_deviance(datafit, design.nrows())?;
    let plan = PathPlan::Automatic {
        sequence,
        options: *options,
        null_deviance,
    };
    fit_prepared(design, datafit, solver, threshold, intercept, plan, |eta| {
        datafit.deviance(eta)
    })
}

fn fit_prepared<O, D, P>(
    design: &mut O,
    datafit: &D,
    solver: &ProximalGradient,
    threshold: f64,
    intercept: f64,
    plan: PathPlan<P>,
    deviance: impl Fn(&[f64]) -> Result<Option<f64>, FitError>,
) -> Result<PathFit<Solution, P>, FitError<O::Error>>
where
    O: ProximalDesign + ?Sized,
    D: SmoothDatafit,
    P: ProximalPenalty,
{
    let mut work = Workspace::new(design.nrows(), design.ncols());
    work.intercept = intercept;
    plan.fit(|point, measure_deviance| {
        let solution =
            iterate_with_workspace(design, datafit, point, solver, threshold, &mut work)?;
        let deviance = if measure_deviance {
            deviance(&work.eta).map_err(|e| FitError::from_component(e, 0))?
        } else {
            None
        };
        let termination = solution.termination;
        Ok((solution, deviance, termination))
    })
}

#[cfg(feature = "experimental-block-reader")]
pub(crate) use buffered::solve;
#[cfg(feature = "experimental-block-reader")]
pub use buffered::{BufferedPath, fit_buffered_path};

#[cfg(feature = "experimental-block-reader")]
mod buffered;
