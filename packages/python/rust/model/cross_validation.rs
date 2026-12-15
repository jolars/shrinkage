//! Delegate path validation and selection to the typed Rust API.

use super::*;
use path::{PointFit, Request};
use shrinkage::cross_validation::RowSubset;
use shrinkage::{
    CrossValidation, CrossValidationFit, FoldAssignments, SelectionRule, ValidationMetric,
};

pub(crate) type OptionsInput = (
    Option<Vec<isize>>,
    Option<isize>,
    u64,
    bool,
    Option<String>,
    String,
);

enum Folds {
    Assigned(Vec<usize>),
    Generated {
        count: Option<usize>,
        seed: u64,
        stratified: bool,
    },
}

pub(crate) struct Options {
    folds: Folds,
    metric: Option<ValidationMetric>,
    rule: SelectionRule,
}

impl Options {
    pub(crate) fn parse(
        (fold_ids, count, seed, stratified, metric, rule): OptionsInput,
        family: Family,
    ) -> PyResult<Self> {
        let folds = if let Some(fold_ids) = fold_ids {
            if count.is_some() || stratified {
                return Err(PyValueError::new_err(
                    "fold_ids cannot be combined with n_folds or stratified folds",
                ));
            }
            Folds::Assigned(
                fold_ids
                    .into_iter()
                    .map(|fold| nonnegative("fold ID", fold))
                    .collect::<PyResult<_>>()?,
            )
        } else {
            if stratified && !matches!(family, Family::Binomial) {
                return Err(PyValueError::new_err(
                    "stratified folds require a binary binomial response",
                ));
            }
            Folds::Generated {
                count: count.map(|count| positive("n_folds", count)).transpose()?,
                seed,
                stratified,
            }
        };
        let metric = match metric.as_deref() {
            None => None,
            Some("mse") => Some(ValidationMetric::MeanSquaredError),
            Some("mae") => Some(ValidationMetric::MeanAbsoluteError),
            Some("log_loss") => Some(ValidationMetric::LogLoss),
            Some("deviance") => Some(ValidationMetric::BinomialDeviance),
            _ => {
                return Err(PyValueError::new_err(
                    "metric must be mse, mae, log_loss, or deviance",
                ));
            }
        };
        let rule = match rule.as_str() {
            "minimum_error" => SelectionRule::MinimumError,
            "one_standard_error" => SelectionRule::OneStandardError,
            _ => {
                return Err(PyValueError::new_err(
                    "selection_rule must be minimum_error or one_standard_error",
                ));
            }
        };
        Ok(Self {
            folds,
            metric,
            rule,
        })
    }

    pub(crate) fn build(self, response: &[f64]) -> Result<CrossValidation, DetachedError> {
        let folds = match self.folds {
            Folds::Assigned(ids) => FoldAssignments::new(ids),
            Folds::Generated {
                count,
                seed,
                stratified,
            } => {
                let count = count.unwrap_or_else(|| response.len().min(10));
                if stratified {
                    FoldAssignments::stratified_binomial(response, count, seed)
                } else {
                    FoldAssignments::kfold(response.len(), count, seed)
                }
            }
        }
        .map_err(DetachedError::from)?;
        let cv = CrossValidation::new(folds).selection_rule(self.rule);
        Ok(match self.metric {
            Some(metric) => cv.metric(metric),
            None => cv,
        })
    }
}

#[pyclass(
    frozen,
    name = "_ModelCrossValidation",
    module = "shrinkage._shrinkage"
)]
pub(crate) struct PyModelCrossValidation {
    #[pyo3(get)]
    fold_ids: Vec<usize>,
    #[pyo3(get)]
    fold_scores: Vec<Vec<f64>>,
    #[pyo3(get)]
    mean_scores: Vec<f64>,
    #[pyo3(get)]
    standard_errors: Vec<f64>,
    #[pyo3(get)]
    relative_strengths: Option<Vec<f64>>,
    #[pyo3(get)]
    metric: &'static str,
    #[pyo3(get)]
    selection_rule: &'static str,
    #[pyo3(get)]
    minimum_index: usize,
    #[pyo3(get)]
    one_standard_error_index: usize,
    #[pyo3(get)]
    selected_index: usize,
}

pub(crate) type Output = (PyModelCrossValidation, Vec<PyModelPath>, PyModelPath);

#[allow(clippy::too_many_arguments)]
pub(super) fn solve<M>(
    method: Method,
    matrix: &M,
    response: &[f64],
    family: Family,
    fit_intercept: bool,
    normalization: Normalization,
    base: Penalty,
    request: Request,
    cv: &CrossValidation,
    parallel: bool,
) -> Result<Output, DetachedError>
where
    M: ModelMatrix + RowSubset + Sync,
    M::Subset: ModelMatrix + Sync,
{
    let solver_name = method.name();
    macro_rules! solve {
        ($base:expr, $request:expr, $record:expr) => {{
            let base = $base;
            macro_rules! validate {
                ($datafit:expr, $solver:expr, $wrap:expr) => {{
                    let problem =
                        PenalizedProblem::new(matrix, $datafit, base).normalize(normalization);
                    let result = match ($request, parallel) {
                        (Request::Explicit(points), true) => {
                            problem.cross_validate_path_parallel_with(&$solver, points, cv)
                        }
                        (Request::Automatic(options), true) => problem
                            .cross_validate_regularization_path_parallel_with(
                                &$solver, &options, cv,
                            ),
                        (Request::Explicit(points), false) => {
                            problem.cross_validate_path_with(&$solver, points, cv)
                        }
                        (Request::Automatic(options), false) => {
                            problem.cross_validate_regularization_path_with(&$solver, &options, cv)
                        }
                    }
                    .map_err(DetachedError::from)?;
                    Ok(collect(
                        result,
                        family,
                        solver_name,
                        matrix.ncols(),
                        $wrap,
                        $record,
                    ))
                }};
            }
            macro_rules! family {
                ($datafit:expr) => {{
                    let datafit = $datafit.fit_intercept(fit_intercept);
                    match method {
                        Method::Hybrid(solver) => {
                            validate!(datafit, solver, |fit| {
                                PointFit::model(NativeFit::Hybrid(Box::new(fit)), family)
                            })
                        }
                        Method::Proximal(settings) => {
                            validate!(datafit, settings.solver::<Col<f64>>(), |fit| {
                                PointFit::model(NativeFit::Proximal(Box::new(fit)), family)
                            })
                        }
                    }
                }};
            }
            match family {
                Family::Gaussian => family!(Gaussian::new(response)),
                Family::Binomial => family!(Binomial::new(response)),
            }
        }};
    }
    path::with_penalty!(base, request, solve, matrix.ncols())
}

pub(crate) fn collect<F: Clone, P: Clone>(
    result: CrossValidationFit<F, P>,
    family: Family,
    solver: &'static str,
    nfeatures: usize,
    wrap: impl Fn(F) -> PointFit,
    record: impl Fn(usize, &P) -> PenaltyRecord,
) -> Output {
    let wrap_path = |path: &shrinkage::PathFit<F, P>| {
        path::collect(path.clone(), family, solver, nfeatures, &wrap, &record)
    };
    let summary = PyModelCrossValidation {
        fold_ids: result.assignments().assignments().to_vec(),
        fold_scores: result
            .folds()
            .iter()
            .map(|fold| fold.scores().to_vec())
            .collect(),
        mean_scores: result.mean_scores().to_vec(),
        standard_errors: result.standard_errors().to_vec(),
        relative_strengths: result.relative_strengths().map(<[f64]>::to_vec),
        metric: match result.metric() {
            ValidationMetric::MeanSquaredError => "mse",
            ValidationMetric::MeanAbsoluteError => "mae",
            ValidationMetric::LogLoss => "log_loss",
            ValidationMetric::BinomialDeviance => "deviance",
        },
        selection_rule: match result.selection_rule() {
            SelectionRule::MinimumError => "minimum_error",
            SelectionRule::OneStandardError => "one_standard_error",
        },
        minimum_index: result.minimum_index(),
        one_standard_error_index: result.one_standard_error_index(),
        selected_index: result.selected_index(),
    };
    let folds = result
        .folds()
        .iter()
        .map(|fold| wrap_path(fold.path()))
        .collect();
    (summary, folds, wrap_path(result.refit_path()))
}
