//! Coarse dispatch into typed hybrid and runtime proximal fitting.

pub(crate) mod cross_validation;
pub(crate) mod path;

pub(crate) use cross_validation::PyModelCrossValidation;
pub(crate) use path::PyModelPath;

use std::{num::NonZeroUsize, sync::Arc};

use faer::Col;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use shrinkage::DesignLayout;
use shrinkage::lazymatrix::{
    ColumnStats, MatTransposeVecInto, MatVecInto, RawColumns, WeightedGramKernel,
};
use shrinkage::{
    Binomial, ChainFusedLasso, ClusteredLasso, Gaussian, GraphFusedLasso, GroupLinf,
    HybridCoordinateDescent, HybridFit, HybridStep, HypergraphTotalVariation, MatrixDesign,
    Normalization, PenalizedProblem, ProximalFit, ProximalGradient, RuntimeProblem, Slope,
    WorkingSetPolicy,
};

use crate::common::{
    self, DetachedError, fit_error, nonnegative, normalization, parse_stopping, positive,
};
use crate::input::{Design, FileDesign, Inputs, read_response, with_matrix};

type PenaltyInput<'py> = (String, f64, f64, Bound<'py, PyAny>);
pub(crate) type PenaltyRecord = (String, f64, f64, Option<Vec<f64>>, Option<Vec<Vec<usize>>>);
type Topology = (Vec<Vec<usize>>, Option<Vec<f64>>);
type PolicyInput = (String, isize, bool);
type StepInput = (String, Option<f64>, isize);
type PolicyRecord = (&'static str, usize, bool);
type StepRecord = (&'static str, Option<f64>, usize);
type ScreeningRecord = (bool, usize, usize, usize, usize, usize, usize);
type WorkingRecord = (
    PolicyRecord,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
);

#[derive(Clone, Copy)]
pub(crate) enum Family {
    Gaussian,
    Binomial,
}

impl Family {
    fn parse(value: &str) -> PyResult<Self> {
        match value {
            "gaussian" => Ok(Self::Gaussian),
            "binomial" => Ok(Self::Binomial),
            _ => Err(PyValueError::new_err("family must be gaussian or binomial")),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Gaussian => "gaussian",
            Self::Binomial => "binomial",
        }
    }
}

enum Penalty {
    Clustered(f64, f64),
    Chain(f64, f64, Option<Vec<f64>>),
    Slope(Vec<f64>),
    Graph(f64, f64, Topology),
    Hypergraph(f64, f64, Topology),
    Group(f64, Topology),
}

impl Penalty {
    fn parse((name, l1, fusion, payload): PenaltyInput<'_>, family: Family) -> PyResult<Self> {
        let topology = match name.as_str() {
            "clustered_lasso" if payload.is_none() => return Ok(Self::Clustered(l1, fusion)),
            "chain_fused_lasso" => return Ok(Self::Chain(l1, fusion, payload.extract()?)),
            "slope" => return Ok(Self::Slope(payload.extract()?)),
            "graph_fused_lasso" | "hypergraph_total_variation" | "group_linf" => {
                payload.extract()?
            }
            _ => return Err(PyValueError::new_err("unknown model penalty")),
        };
        if matches!(family, Family::Binomial) {
            return Err(PyValueError::new_err(format!(
                "the {name} penalty requires a Gaussian datafit"
            )));
        }
        Ok(match name.as_str() {
            "graph_fused_lasso" => Self::Graph(l1, fusion, topology),
            "hypergraph_total_variation" => Self::Hypergraph(l1, fusion, topology),
            _ => Self::Group(l1, topology),
        })
    }

    fn topology(&self) -> Option<&Topology> {
        match self {
            Self::Graph(_, _, topology)
            | Self::Hypergraph(_, _, topology)
            | Self::Group(_, topology) => Some(topology),
            _ => None,
        }
    }
}

fn invalid_topology(message: &str) -> shrinkage::FitError {
    shrinkage::FitError::InvalidInput {
        message: message.into(),
    }
}

fn weighted_topology(
    (members, weights): Topology,
) -> Result<impl Iterator<Item = (Vec<usize>, f64)>, shrinkage::FitError> {
    if weights
        .as_ref()
        .is_some_and(|weights| weights.len() != members.len())
    {
        return Err(invalid_topology(
            "weights must contain one value per edge, hyperedge, or group",
        ));
    }
    Ok(members
        .into_iter()
        .zip(weights.into_iter().flatten().chain(std::iter::repeat(1.0))))
}

fn graph(
    nfeatures: usize,
    l1: f64,
    fusion: f64,
    topology: Topology,
) -> Result<GraphFusedLasso, shrinkage::FitError> {
    let edges = weighted_topology(topology)?
        .map(|(edge, weight)| {
            let [i, j] = edge.as_slice() else {
                return Err(invalid_topology("graph edges must contain two endpoints"));
            };
            Ok((*i, *j, weight))
        })
        .collect::<Result<_, _>>()?;
    GraphFusedLasso::new(nfeatures, l1, fusion, edges)
}

fn hypergraph(
    nfeatures: usize,
    l1: f64,
    fusion: f64,
    topology: Topology,
) -> Result<HypergraphTotalVariation, shrinkage::FitError> {
    HypergraphTotalVariation::new(
        nfeatures,
        l1,
        fusion,
        weighted_topology(topology)?.collect(),
    )
}

fn group_linf(
    nfeatures: usize,
    strength: f64,
    topology: Topology,
) -> Result<GroupLinf, shrinkage::FitError> {
    GroupLinf::new(nfeatures, strength, weighted_topology(topology)?.collect())
}

fn chain(l1: f64, fusion: f64, weights: Option<Vec<f64>>) -> ChainFusedLasso {
    let penalty = ChainFusedLasso::new(l1, fusion);
    match weights {
        Some(weights) => penalty.with_weights(weights),
        None => penalty,
    }
}

fn policy((kind, size, prune): PolicyInput) -> PyResult<WorkingSetPolicy> {
    match kind.as_str() {
        "auto" => Ok(WorkingSetPolicy::Auto),
        "disabled" => Ok(WorkingSetPolicy::Disabled),
        "ever_active" => Ok(WorkingSetPolicy::EverActive),
        "adaptive" => Ok(WorkingSetPolicy::Adaptive {
            initial_size: positive("working-set initial_size", size)?,
            prune,
        }),
        _ => Err(PyValueError::new_err(
            "working-set policy must be auto, disabled, ever_active, or adaptive",
        )),
    }
}

fn policy_record(policy: WorkingSetPolicy) -> PolicyRecord {
    match policy {
        WorkingSetPolicy::Auto => ("auto", 10, true),
        WorkingSetPolicy::Disabled => ("disabled", 10, true),
        WorkingSetPolicy::EverActive => ("ever_active", 10, true),
        WorkingSetPolicy::Adaptive {
            initial_size,
            prune,
        } => ("adaptive", initial_size, prune),
    }
}

fn step((kind, initial_curvature, max_backtracks): StepInput) -> PyResult<HybridStep> {
    match kind.as_str() {
        "backtracking" => Ok(HybridStep::Backtracking {
            initial_curvature,
            max_backtracks: nonnegative("max_backtracks", max_backtracks)?,
        }),
        "fixed_bound" if initial_curvature.is_none() && max_backtracks == 100 => {
            Ok(HybridStep::FixedBound)
        }
        "fixed_bound" => Err(PyValueError::new_err(
            "fixed_bound accepts no backtracking overrides; use HybridStep.fixed_bound()",
        )),
        _ => Err(PyValueError::new_err(
            "step policy must be backtracking or fixed_bound",
        )),
    }
}

#[derive(Clone)]
enum Method {
    Hybrid(HybridCoordinateDescent),
    Proximal(ProximalGradient),
}

trait ModelMatrix:
    RawColumns<f64>
    + ColumnStats<f64, Error = std::convert::Infallible>
    + MatVecInto<Col<f64>>
    + MatTransposeVecInto<Col<f64>>
    + WeightedGramKernel<f64>
{
}

impl<M> ModelMatrix for M where
    M: RawColumns<f64>
        + ColumnStats<f64, Error = std::convert::Infallible>
        + MatVecInto<Col<f64>>
        + MatTransposeVecInto<Col<f64>>
        + WeightedGramKernel<f64>
{
}

// Keep family and penalty dispatch identical for snapshots and file-backed fits.
macro_rules! dispatch_model {
    ($solve:ident, $family:expr, $penalty_value:expr, $nfeatures:expr, $gaussian:expr, $response:expr, $intercept:expr) => {{
        macro_rules! solve_either {
            ($penalty:expr) => {
                match $family {
                    Family::Gaussian => $solve!($gaussian, $penalty),
                    Family::Binomial => {
                        $solve!(Binomial::new($response).fit_intercept($intercept), $penalty)
                    }
                }
            };
        }
        match $penalty_value {
            Penalty::Clustered(l1, fusion) => solve_either!(ClusteredLasso::new(l1, fusion)),
            Penalty::Chain(l1, fusion, weights) => solve_either!(chain(l1, fusion, weights)),
            Penalty::Slope(weights) => solve_either!(Slope::new(weights)),
            Penalty::Graph(l1, fusion, topology) => {
                $solve!($gaussian, graph($nfeatures, l1, fusion, topology)?)
            }
            Penalty::Hypergraph(l1, fusion, topology) => {
                $solve!($gaussian, hypergraph($nfeatures, l1, fusion, topology)?)
            }
            Penalty::Group(strength, topology) => {
                $solve!($gaussian, group_linf($nfeatures, strength, topology)?)
            }
        }
    }};
}

fn solve_file(
    file: &FileDesign,
    solver: &ProximalGradient,
    response: &[f64],
    family: Family,
    fit_intercept: bool,
    normalization: Normalization,
    penalty: Penalty,
) -> Result<NativeFit, DetachedError> {
    let nfeatures = file.reader.ncols();
    let gaussian = Gaussian::new(response).fit_intercept(fit_intercept);
    let mut buffer = vec![0.; file.block[0] * file.block[1]];
    macro_rules! solve {
        ($datafit:expr, $penalty:expr) => {{
            let problem = PenalizedProblem::new(file.reader.as_ref(), $datafit, $penalty)
                .normalize(normalization);
            shrinkage::experimental::fit_buffered(&problem, solver, file.block, &mut buffer)
                .map(|fit| NativeFit::Proximal(Box::new(fit)))
                .map_err(DetachedError::from)
        }};
    }
    dispatch_model!(
        solve,
        family,
        penalty,
        nfeatures,
        gaussian,
        response,
        fit_intercept
    )
}

impl Method {
    fn name(&self) -> &'static str {
        match self {
            Self::Hybrid(_) => "hybrid",
            Self::Proximal(_) => "proximal_gradient",
        }
    }

    fn solve<M: ModelMatrix>(
        self,
        matrix: &M,
        response: &[f64],
        family: Family,
        fit_intercept: bool,
        normalization: Normalization,
        penalty: Penalty,
    ) -> Result<NativeFit, DetachedError> {
        let nfeatures = matrix.ncols();
        let gaussian = Gaussian::new(response).fit_intercept(fit_intercept);
        macro_rules! solve {
            ($datafit:expr, $penalty:expr) => {{
                let datafit = $datafit;
                let penalty = $penalty;
                match self {
                    Self::Hybrid(solver) => PenalizedProblem::new(matrix, datafit, penalty)
                        .with_native_gram()
                        .normalize(normalization)
                        .fit_with(&solver)
                        .map(|fit| NativeFit::Hybrid(Box::new(fit)))
                        .map_err(DetachedError::from),
                    Self::Proximal(solver) => RuntimeProblem::new(
                        Box::new(MatrixDesign::new(matrix)),
                        Box::new(datafit),
                        Box::new(penalty),
                    )
                    .normalize(normalization)
                    .fit_with(&solver)
                    .map(|fit| NativeFit::Proximal(Box::new(fit)))
                    .map_err(DetachedError::from),
                }
            }};
        }
        dispatch_model!(
            solve,
            family,
            penalty,
            nfeatures,
            gaussian,
            response,
            fit_intercept
        )
    }
}

#[pyclass(frozen, name = "_Solver", module = "shrinkage._shrinkage")]
pub(crate) struct PySolver {
    method: Method,
    n_threads: Option<NonZeroUsize>,
}

impl DesignLayout for PySolver {
    fn prefers_column_major(&self, nrows: usize, ncols: usize) -> bool {
        match &self.method {
            Method::Hybrid(solver) => solver.prefers_column_major(nrows, ncols),
            Method::Proximal(solver) => solver.prefers_column_major(nrows, ncols),
        }
    }
}

#[pymethods]
impl PySolver {
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (stopping, max_iterations, max_outer_iterations, max_inner_iterations, max_outer_backtracks, cluster_sweeps, check_every, screening, working_set_policy, step_policy, *, n_threads = None, precompute_gram = None))]
    fn hybrid(
        stopping: Option<(String, f64, f64)>,
        max_iterations: isize,
        max_outer_iterations: isize,
        max_inner_iterations: isize,
        max_outer_backtracks: isize,
        cluster_sweeps: isize,
        check_every: isize,
        screening: bool,
        working_set_policy: PolicyInput,
        step_policy: StepInput,
        n_threads: Option<isize>,
        precompute_gram: Option<bool>,
    ) -> PyResult<Self> {
        let mut solver = HybridCoordinateDescent::new()
            .max_iterations(positive("max_iterations", max_iterations)?)
            .max_outer_iterations(positive("max_outer_iterations", max_outer_iterations)?)
            .max_inner_iterations(positive("max_inner_iterations", max_inner_iterations)?)
            .max_outer_backtracks(nonnegative("max_outer_backtracks", max_outer_backtracks)?)
            .cluster_sweeps(positive("cluster_sweeps", cluster_sweeps)?)
            .check_every(positive("check_every", check_every)?)
            .screening(screening)
            .working_set_policy(policy(working_set_policy)?)
            .step_policy(step(step_policy)?);
        if let Some(enabled) = precompute_gram {
            solver = solver.precompute_gram(enabled);
        }
        if let Some(stopping) = stopping {
            solver = solver.terminate_on(parse_stopping(stopping)?);
        }
        Ok(Self {
            method: Method::Hybrid(solver),
            n_threads: crate::common::thread_budget(n_threads)?,
        })
    }

    #[staticmethod]
    #[pyo3(signature = (stopping, max_iterations, initial_step, max_backtracks, screening, working_set_policy, *, n_threads = None))]
    fn proximal_gradient(
        stopping: Option<(String, f64, f64)>,
        max_iterations: isize,
        initial_step: f64,
        max_backtracks: isize,
        screening: bool,
        working_set_policy: PolicyInput,
        n_threads: Option<isize>,
    ) -> PyResult<Self> {
        let mut solver = ProximalGradient::new()
            .max_iterations(positive("max_iterations", max_iterations)?)
            .initial_step(initial_step)
            .max_backtracks(nonnegative("max_backtracks", max_backtracks)?)
            .screening(screening)
            .working_set_policy(policy(working_set_policy)?);
        if let Some(stopping) = stopping {
            solver = solver.terminate_on(parse_stopping(stopping)?);
        }
        Ok(Self {
            method: Method::Proximal(solver),
            n_threads: crate::common::thread_budget(n_threads)?,
        })
    }

    #[pyo3(signature = (x, y, family, fit_intercept, normalization_name, penalty, *, copy = true))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        family: &str,
        fit_intercept: bool,
        normalization_name: &str,
        penalty: PenaltyInput<'_>,
        copy: bool,
    ) -> PyResult<PyModelFit> {
        let family = Family::parse(family)?;
        let normalization = normalization(normalization_name)?;
        let penalty = Penalty::parse(penalty, family)?;
        let method = self.method.clone();
        if let Some(file) = FileDesign::from_python(x, copy)? {
            let Method::Proximal(solver) = method else {
                return Err(PyValueError::new_err(
                    "memmap fitting requires ProximalGradient",
                ));
            };
            let response = read_response(y, file.reader.nrows())?;
            let fit = py
                .detach(move || {
                    solve_file(
                        &file,
                        &solver,
                        &response,
                        family,
                        fit_intercept,
                        normalization,
                        penalty,
                    )
                })
                .map_err(DetachedError::into_python)?;
            return Ok(PyModelFit {
                fit: Arc::new(fit),
                family,
            });
        }
        let data = Inputs::snapshot(x, y, copy, self)?;
        // Penalties and runtime oracles are created only after detaching. Neither
        // their mutable scratch nor borrowed Python storage crosses this boundary.
        let fit = py
            .detach(move || {
                data.design
                    .with_execution(self.n_threads, None, 0, |execution| {
                        execution.install(|| {
                            with_matrix!(&data.design, |matrix| method.solve(
                                &execution.matrix(matrix),
                                &data.response,
                                family,
                                fit_intercept,
                                normalization,
                                penalty
                            ))
                        })
                    })
            })
            .map_err(DetachedError::into_python)?;
        Ok(PyModelFit {
            fit: Arc::new(fit),
            family,
        })
    }

    #[pyo3(signature = (x, y, family, fit_intercept, normalization_name, penalty, *, penalties = None, options = None, copy = true))]
    #[allow(clippy::too_many_arguments)]
    fn path(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        family: &str,
        fit_intercept: bool,
        normalization_name: &str,
        penalty: PenaltyInput<'_>,
        penalties: Option<Vec<PenaltyInput<'_>>>,
        options: Option<path::OptionsInput>,
        copy: bool,
    ) -> PyResult<PyModelPath> {
        let family = Family::parse(family)?;
        let normalization = normalization(normalization_name)?;
        let penalty = Penalty::parse(penalty, family)?;
        let request = path::Request::parse(penalties, options, family)?;
        let method = self.method.clone();
        if let Some(file) = FileDesign::from_python(x, copy)? {
            let Method::Proximal(solver) = method else {
                return Err(PyValueError::new_err(
                    "memmap fitting requires ProximalGradient",
                ));
            };
            let response = read_response(y, file.reader.nrows())?;
            return py
                .detach(move || {
                    path::solve_file!(
                        fit_buffered_path,
                        path,
                        file,
                        solver,
                        response,
                        family,
                        fit_intercept,
                        normalization,
                        penalty,
                        request
                    )
                })
                .map_err(DetachedError::into_python);
        }
        let data = Inputs::snapshot(x, y, copy, self)?;
        if matches!(&request, path::Request::Explicit(penalties) if penalties.is_empty()) {
            // An empty path returns before Rust validates the matrix values.
            data.design.validate_dense_values()?;
        }
        py.detach(move || {
            data.design
                .with_execution(self.n_threads, None, 0, |execution| {
                    execution.install(|| {
                        with_matrix!(&data.design, |matrix| path::solve(
                            method,
                            &execution.matrix(matrix),
                            &data.response,
                            family,
                            fit_intercept,
                            normalization,
                            penalty,
                            request,
                        ))
                    })
                })
        })
        .map_err(DetachedError::into_python)
    }

    #[pyo3(signature = (x, y, family, fit_intercept, normalization_name, penalty, *, cv, penalties = None, options = None, copy = true))]
    #[allow(clippy::too_many_arguments)]
    fn cross_validate(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        family: &str,
        fit_intercept: bool,
        normalization_name: &str,
        penalty: PenaltyInput<'_>,
        cv: cross_validation::OptionsInput,
        penalties: Option<Vec<PenaltyInput<'_>>>,
        options: Option<path::OptionsInput>,
        copy: bool,
    ) -> PyResult<cross_validation::Output> {
        let family = Family::parse(family)?;
        let normalization = normalization(normalization_name)?;
        let penalty = Penalty::parse(penalty, family)?;
        let request = path::Request::parse(penalties, options, family)?;
        let cv = cross_validation::Options::parse(cv, family)?;
        let method = self.method.clone();
        if let Some(file) = FileDesign::from_python(x, copy)? {
            let Method::Proximal(solver) = method else {
                return Err(PyValueError::new_err(
                    "memmap fitting requires ProximalGradient",
                ));
            };
            let response = read_response(y, file.reader.nrows())?;
            return py
                .detach(move || {
                    let cv = cv.build(&response)?;
                    let threads = shrinkage::parallel::thread_budget(self.n_threads, None)
                        .map_err(DetachedError::value)?;
                    shrinkage::parallel::Execution::with_fold_pool(
                        threads,
                        cv.folds().nfolds(),
                        move |parallel| {
                            path::solve_file!(
                                cross_validate_buffered,
                                cross_validation,
                                file,
                                solver,
                                response,
                                family,
                                fit_intercept,
                                normalization,
                                penalty,
                                request,
                                cv,
                                parallel
                            )
                        },
                    )
                    .map_err(DetachedError::runtime)?
                })
                .map_err(DetachedError::into_python);
        }
        let data = Inputs::snapshot(x, y, copy, self)?;
        py.detach(move || {
            let cv = cv.build(&data.response)?;
            data.design
                .with_execution(self.n_threads, Some(cv.folds().nfolds()), 0, |execution| {
                    execution.install(|| {
                        with_matrix!(&data.design, |matrix| cross_validation::solve(
                            method,
                            &execution.matrix(matrix),
                            &data.response,
                            family,
                            fit_intercept,
                            normalization,
                            penalty,
                            request,
                            &cv,
                            execution.is_parallel(),
                        ))
                    })
                })
        })
        .map_err(DetachedError::into_python)
    }
}

enum NativeFit {
    Hybrid(Box<HybridFit>),
    Proximal(Box<ProximalFit>),
}

#[pyclass(frozen, name = "_ModelFit", module = "shrinkage._shrinkage")]
#[derive(Clone)]
pub(crate) struct PyModelFit {
    fit: Arc<NativeFit>,
    family: Family,
}

macro_rules! fitted {
    ($this:expr, $method:ident) => {
        match $this.fit.as_ref() {
            NativeFit::Hybrid(fit) => fit.$method(),
            NativeFit::Proximal(fit) => fit.$method(),
        }
    };
}

impl PyModelFit {
    fn predict_file(&self, file: &FileDesign) -> PyResult<Vec<f64>> {
        file.predict(fitted!(self, coefficients), fitted!(self, intercept))
    }

    fn hybrid_fit(&self) -> PyResult<&HybridFit> {
        match self.fit.as_ref() {
            NativeFit::Hybrid(fit) => Ok(fit),
            NativeFit::Proximal(_) => Err(PyValueError::new_err(
                "hybrid diagnostics are available only for HybridCoordinateDescent fits",
            )),
        }
    }
}

#[pymethods]
impl PyModelFit {
    #[getter]
    fn solver(&self) -> &'static str {
        match self.fit.as_ref() {
            NativeFit::Hybrid(_) => "hybrid",
            NativeFit::Proximal(_) => "proximal_gradient",
        }
    }
    #[getter]
    fn family(&self) -> &'static str {
        self.family.name()
    }
    #[getter]
    fn coefficients(&self) -> Vec<f64> {
        fitted!(self, coefficients).to_vec()
    }
    #[getter]
    fn intercept(&self) -> f64 {
        fitted!(self, intercept)
    }
    #[getter]
    fn centers(&self) -> Option<Vec<f64>> {
        fitted!(self, preprocessing).centers().map(<[f64]>::to_vec)
    }
    #[getter]
    fn scales(&self) -> Option<Vec<f64>> {
        fitted!(self, preprocessing).scales().map(<[f64]>::to_vec)
    }
    #[getter]
    fn centering(&self) -> &'static str {
        common::centering(fitted!(self, preprocessing).centering())
    }
    #[getter]
    fn scaling(&self) -> &'static str {
        common::scaling(fitted!(self, preprocessing).scaling())
    }
    #[getter]
    fn termination(&self) -> &'static str {
        common::termination(fitted!(self, termination))
    }
    #[getter]
    fn iterations(&self) -> usize {
        fitted!(self, iterations)
    }
    #[getter]
    fn objective(&self) -> f64 {
        fitted!(self, objective)
    }
    #[getter]
    fn stopping(&self) -> (&'static str, f64, f64) {
        common::stopping(fitted!(self, stopping_criterion))
    }
    #[getter]
    fn stopping_value(&self) -> f64 {
        fitted!(self, stopping_value)
    }
    #[getter]
    fn stopping_threshold(&self) -> f64 {
        fitted!(self, stopping_threshold)
    }
    #[getter]
    fn step_size(&self) -> f64 {
        fitted!(self, step_size)
    }
    #[getter]
    fn dual_certificate(&self) -> Option<Vec<f64>> {
        fitted!(self, dual_certificate).map(<[f64]>::to_vec)
    }
    #[getter]
    fn dual_objective(&self) -> Option<f64> {
        fitted!(self, dual_objective)
    }
    #[getter]
    fn duality_gap(&self) -> Option<f64> {
        fitted!(self, duality_gap)
    }
    #[getter]
    fn screening_diagnostics(&self) -> ScreeningRecord {
        let d = fitted!(self, screening_diagnostics);
        (
            d.supported,
            d.certificate_passes,
            d.zero_tests,
            d.screened_features,
            d.active_dimension,
            d.rebuilds,
            d.fallback_certificates,
        )
    }
    #[getter]
    fn working_set_diagnostics(&self) -> WorkingRecord {
        let d = fitted!(self, working_set_diagnostics);
        (
            policy_record(d.policy),
            d.full_checks,
            d.restricted_checks,
            d.rebuilds,
            d.expansions,
            d.reactivations,
            d.active_dimension,
            d.peak_active_dimension,
            d.feature_visits,
            d.block_visits,
        )
    }
    #[getter]
    fn cluster_labels(&self) -> PyResult<Vec<usize>> {
        Ok(self.hybrid_fit()?.cluster_labels().to_vec())
    }
    #[getter]
    fn cluster_values(&self) -> PyResult<Vec<f64>> {
        Ok(self.hybrid_fit()?.cluster_values().to_vec())
    }
    #[getter]
    fn coefficient_signs(&self) -> PyResult<Vec<f64>> {
        Ok(self.hybrid_fit()?.coefficient_signs().to_vec())
    }
    #[getter]
    fn pg_steps(&self) -> PyResult<usize> {
        Ok(self.hybrid_fit()?.pg_steps())
    }
    #[getter]
    fn coordinate_sweeps(&self) -> PyResult<usize> {
        Ok(self.hybrid_fit()?.coordinate_sweeps())
    }
    #[getter]
    fn diagnostic_checks(&self) -> PyResult<usize> {
        Ok(self.hybrid_fit()?.diagnostic_checks())
    }
    #[getter]
    fn backtracks(&self) -> PyResult<usize> {
        Ok(self.hybrid_fit()?.backtracks())
    }
    #[getter]
    fn outer_iterations(&self) -> PyResult<usize> {
        Ok(self.hybrid_fit()?.outer_iterations())
    }
    #[getter]
    fn outer_backtracks(&self) -> PyResult<usize> {
        Ok(self.hybrid_fit()?.outer_backtracks())
    }
    #[getter]
    fn step_policy(&self) -> PyResult<StepRecord> {
        Ok(match self.hybrid_fit()?.step_policy() {
            HybridStep::Backtracking {
                initial_curvature,
                max_backtracks,
            } => ("backtracking", initial_curvature, max_backtracks),
            HybridStep::FixedBound => ("fixed_bound", None, 100),
        })
    }

    #[pyo3(signature = (x, *, copy = true))]
    fn predict(&self, py: Python<'_>, x: &Bound<'_, PyAny>, copy: bool) -> PyResult<Vec<f64>> {
        if let Some(file) = crate::input::FileDesign::from_python(x, copy)? {
            return py.detach(|| self.predict_file(&file));
        }
        let data = Design::for_prediction(x, copy)?;
        py.detach(|| {
            with_matrix!(&data, |matrix| match self.fit.as_ref() {
                NativeFit::Hybrid(fit) => fit.predict(matrix),
                NativeFit::Proximal(fit) => fit.predict(matrix),
            })
        })
        .map_err(fit_error)
    }
}
