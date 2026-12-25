//! Preserve Rust path orchestration, complete penalties, and owned point fits.

use super::*;
use shrinkage::lazymatrix::MatrixShape;
use shrinkage::{PathFit, PathOptions, PathTermination, PenaltyMaximum, RuntimeDesign};

pub(crate) type OptionsInput = (isize, Option<f64>, Option<f64>, bool, isize, f64, f64);
type Predictions = (usize, Vec<Vec<f64>>);

pub(super) enum Request<P = Penalty> {
    Explicit(Vec<P>),
    Automatic(PathOptions),
}

pub(crate) fn path_options(
    (count, ratio, start, early, minimum, change, explained): OptionsInput,
) -> PyResult<PathOptions> {
    let mut options = PathOptions::new()
        .nlambda(positive("nlambda", count)?)
        .early_stopping(early)
        .min_points(positive("min_points", minimum)?)
        .deviance_change_tolerance(change)
        .deviance_ratio_tolerance(explained);
    if let Some(ratio) = ratio {
        options = options.lambda_min_ratio(ratio);
    }
    if let Some(start) = start {
        options = options.lambda_start(start);
    }
    Ok(options)
}

impl Request {
    pub(super) fn parse(
        penalties: Option<Vec<PenaltyInput<'_>>>,
        options: Option<OptionsInput>,
        family: Family,
    ) -> PyResult<Self> {
        match (penalties, options) {
            (Some(points), None) => Ok(Self::Explicit(
                points
                    .into_iter()
                    .map(|point| Penalty::parse(point, family))
                    .collect::<PyResult<_>>()?,
            )),
            (None, Some(options)) => Ok(Self::Automatic(path_options(options)?)),
            _ => Err(PyValueError::new_err(
                "supply exactly one of penalties or options",
            )),
        }
    }

    pub(super) fn map<P>(
        self,
        convert: impl FnMut(Penalty) -> Result<P, DetachedError>,
    ) -> Result<Request<P>, DetachedError> {
        match self {
            Self::Explicit(points) => Ok(Request::Explicit(
                points.into_iter().map(convert).collect::<Result<_, _>>()?,
            )),
            Self::Automatic(options) => Ok(Request::Automatic(options)),
        }
    }
}

// Match the complete penalty type before solving so each path can reuse its
// workspace. Both the ordinary path and CV use the same converters and records.
macro_rules! with_penalty {
    ($base:expr, $request:expr, $solve:ident, $nfeatures:expr) => {{
        let mismatch = || {
            DetachedError::from(
                shrinkage::FitError::<std::convert::Infallible>::InvalidInput {
                    message: "path penalties must have the same type as the problem penalty".into(),
                },
            )
        };
        let nfeatures = $nfeatures;
        macro_rules! dispatch {
            ($typed_base:expr, $candidate:pat => $typed:expr, $record:expr) => {{
                let request = $request.map(|penalty| match penalty {
                    $candidate => $typed,
                    _ => Err(mismatch()),
                })?;
                $solve!($typed_base, request, $record)
            }};
        }
        // Keep caller topology as supplied, including omitted weights and
        // member order, even if a numerical penalty canonicalizes its inputs.
        let topologies: Vec<_> = match &$request {
            Request::Explicit(points) => points.iter().filter_map(Penalty::topology).cloned().collect(),
            Request::Automatic(_) => $base.topology().cloned().into_iter().collect(),
        };
        let explicit = matches!(&$request, Request::Explicit(_));
        let record = |index: usize, name: &str, l1, fusion| {
            let (members, weights) = topologies[if explicit { index } else { 0 }].clone();
            (name.into(), l1, fusion, weights, Some(members))
        };
        match $base {
            Penalty::Clustered(l1, fusion) => dispatch!(
                ClusteredLasso::new(l1, fusion),
                Penalty::Clustered(l1, fusion) => Ok(ClusteredLasso::new(l1, fusion)),
                |_, p: &ClusteredLasso| ("clustered_lasso".into(), p.l1(), p.fusion(), None, None)
            ),
            Penalty::Chain(l1, fusion, weights) => dispatch!(
                chain(l1, fusion, weights),
                Penalty::Chain(l1, fusion, weights) => Ok(chain(l1, fusion, weights)),
                |_, p: &ChainFusedLasso| (
                    "chain_fused_lasso".into(),
                    p.l1(),
                    p.fusion(),
                    p.weights().map(<[f64]>::to_vec),
                    None,
                )
            ),
            Penalty::Slope(weights) => dispatch!(
                Slope::new(weights),
                Penalty::Slope(weights) => Ok(Slope::new(weights)),
                |_, p: &Slope| ("slope".into(), 0.0, 0.0, Some(p.weights().to_vec()), None)
            ),
            Penalty::Graph(l1, fusion, topology) => dispatch!(
                if explicit { GraphFusedLasso::new(nfeatures, 0.0, 0.0, vec![])? }
                else { graph(nfeatures, l1, fusion, topology)? },
                Penalty::Graph(l1, fusion, topology) => Ok(graph(nfeatures, l1, fusion, topology)?),
                |i, p: &GraphFusedLasso| record(i, "graph_fused_lasso", p.l1(), p.fusion())
            ),
            Penalty::Hypergraph(l1, fusion, topology) => dispatch!(
                if explicit { HypergraphTotalVariation::new(nfeatures, 0.0, 0.0, vec![])? }
                else { hypergraph(nfeatures, l1, fusion, topology)? },
                Penalty::Hypergraph(l1, fusion, topology) => Ok(hypergraph(nfeatures, l1, fusion, topology)?),
                |i, p: &HypergraphTotalVariation| record(i, "hypergraph_total_variation", p.l1(), p.fusion())
            ),
            Penalty::Group(strength, topology) => dispatch!(
                if explicit { GroupLinf::new(nfeatures, 0.0, vec![])? }
                else { group_linf(nfeatures, strength, topology)? },
                Penalty::Group(strength, topology) => Ok(group_linf(nfeatures, strength, topology)?),
                |i, p: &GroupLinf| record(i, "group_linf", p.strength(), 0.0)
            ),
        }
    }};
}
pub(super) use with_penalty;

#[allow(clippy::too_many_arguments)]
pub(super) fn solve<M: ModelMatrix>(
    method: Method,
    matrix: &M,
    response: &[f64],
    family: Family,
    fit_intercept: bool,
    normalization: Normalization,
    base: Penalty,
    request: Request,
) -> Result<PyModelPath, DetachedError> {
    let nfeatures = matrix.ncols();
    let solver_name = method.name();
    macro_rules! solve {
        ($base:expr, $request:expr, $record:expr) => {{
            let base = $base;
            macro_rules! fit {
                ($problem:expr, $solver:expr, $wrap:expr) => {{
                    let problem = $problem.normalize(normalization);
                    let path = match $request {
                        Request::Explicit(points) => problem.fit_path_with(&$solver, points),
                        Request::Automatic(options) => {
                            problem.fit_regularization_path_with(&$solver, &options)
                        }
                    }
                    .map_err(DetachedError::from)?;
                    Ok(collect(
                        path,
                        family,
                        solver_name,
                        nfeatures,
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
                            fit!(
                                PenalizedProblem::new(matrix, datafit, base).with_native_gram(),
                                solver,
                                |fit| { PointFit::model(NativeFit::Hybrid(Box::new(fit)), family) }
                            )
                        }
                        Method::Proximal(solver) => fit!(
                            PenalizedProblem::new(
                                Box::new(MatrixDesign::new(matrix)) as Box<dyn RuntimeDesign>,
                                datafit,
                                base,
                            ),
                            solver,
                            |fit| PointFit::model(NativeFit::Proximal(Box::new(fit)), family)
                        ),
                    }
                }};
            }
            match family {
                Family::Gaussian => family!(Gaussian::new(response)),
                Family::Binomial => family!(Binomial::new(response)),
            }
        }};
    }
    with_penalty!(base, request, solve, nfeatures)
}

pub(crate) enum PointFit {
    Model(PyModelFit),
    Lasso(crate::lasso::PyLassoFit),
}

impl PointFit {
    pub(super) fn model(fit: NativeFit, family: Family) -> Self {
        Self::Model(PyModelFit {
            fit: Arc::new(fit),
            family,
        })
    }
}

pub(crate) fn collect<F, P>(
    path: PathFit<F, P>,
    family: Family,
    solver: &'static str,
    nfeatures: usize,
    wrap: impl Fn(F) -> PointFit,
    record: impl Fn(usize, &P) -> PenaltyRecord,
) -> PyModelPath {
    let penalties: Vec<_> = path
        .penalties()
        .iter()
        .enumerate()
        .map(|(i, point)| record(i, point))
        .collect();
    let lambdas = path.lambdas().map(<[f64]>::to_vec).or_else(|| {
        (solver == "coordinate_descent").then(|| penalties.iter().map(|record| record.1).collect())
    });
    let maximum_penalty = path.maximum_penalty().map(|maximum| match maximum {
        PenaltyMaximum::Finite(value) => value,
        PenaltyMaximum::Unbounded => f64::INFINITY,
    });
    let lambda_start = path.lambda_start();
    let termination = match path.termination() {
        PathTermination::Completed => "completed",
        PathTermination::DevianceChange => "deviance_change",
        PathTermination::DevianceRatio => "deviance_ratio",
        _ => "unknown",
    };
    let null_deviance = path.null_deviance();
    let deviances = path.deviances().map(<[f64]>::to_vec);
    let fits = path.into_parts().0.into_iter().map(wrap).collect();
    PyModelPath {
        fits,
        penalties,
        family,
        solver,
        nfeatures,
        lambdas,
        maximum_penalty,
        lambda_start,
        termination,
        null_deviance,
        deviances,
    }
}

#[pyclass(frozen, name = "_ModelPath", module = "shrinkage._shrinkage")]
pub(crate) struct PyModelPath {
    fits: Vec<PointFit>,
    #[pyo3(get)]
    penalties: Vec<PenaltyRecord>,
    family: Family,
    #[pyo3(get)]
    solver: &'static str,
    #[pyo3(get)]
    nfeatures: usize,
    #[pyo3(get)]
    lambdas: Option<Vec<f64>>,
    #[pyo3(get)]
    maximum_penalty: Option<f64>,
    #[pyo3(get)]
    lambda_start: Option<f64>,
    #[pyo3(get)]
    termination: &'static str,
    #[pyo3(get)]
    null_deviance: Option<f64>,
    #[pyo3(get)]
    deviances: Option<Vec<f64>>,
}

#[pymethods]
impl PyModelPath {
    #[getter]
    fn npoints(&self) -> usize {
        self.fits.len()
    }
    #[getter]
    fn family(&self) -> &'static str {
        self.family.name()
    }
    #[getter]
    fn fits(&self) -> PyResult<Vec<PyModelFit>> {
        self.fits
            .iter()
            .map(|fit| match fit {
                PointFit::Model(fit) => Ok(fit.clone()),
                PointFit::Lasso(_) => Err(PyValueError::new_err("expected a compositional path")),
            })
            .collect()
    }
    #[getter]
    fn lasso_fits(&self) -> PyResult<Vec<crate::lasso::PyLassoFit>> {
        self.fits
            .iter()
            .map(|fit| match fit {
                PointFit::Lasso(fit) => Ok(fit.clone()),
                PointFit::Model(_) => {
                    Err(PyValueError::new_err("expected a coordinate descent path"))
                }
            })
            .collect()
    }
    #[getter]
    fn coefficients(&self) -> Vec<Vec<f64>> {
        self.fits
            .iter()
            .map(|fit| match fit {
                PointFit::Model(fit) => fit.coefficients(),
                PointFit::Lasso(fit) => fit.coefficients(),
            })
            .collect()
    }
    #[getter]
    fn intercepts(&self) -> Vec<f64> {
        self.fits
            .iter()
            .map(|fit| match fit {
                PointFit::Model(fit) => fit.intercept(),
                PointFit::Lasso(fit) => fit.intercept(),
            })
            .collect()
    }
    #[pyo3(signature = (x, *, copy = true))]
    fn predict(&self, py: Python<'_>, x: &Bound<'_, PyAny>, copy: bool) -> PyResult<Predictions> {
        let validate_columns = |columns: usize| {
            if columns != self.nfeatures {
                return Err(PyValueError::new_err(format!(
                    "prediction matrix has {columns} columns; expected {}",
                    self.nfeatures
                )));
            }
            Ok(())
        };
        if let Some(file) = crate::input::FileDesign::from_python(x, copy)? {
            validate_columns(file.reader.ncols())?;
            return py.detach(|| {
                // Nonempty paths validate values while computing predictions.
                if self.fits.is_empty() {
                    file.validate_prediction_input()?;
                }
                let predictions = self
                    .fits
                    .iter()
                    .map(|point| match point {
                        PointFit::Model(fit) => fit.predict_file(&file),
                        PointFit::Lasso(fit) => {
                            file.predict(fit.fit.coefficients(), fit.fit.intercept())
                        }
                    })
                    .collect::<PyResult<_>>()?;
                Ok((file.reader.nrows(), predictions))
            });
        }
        let data = Design::for_prediction(x, copy)?;
        py.detach(|| {
            with_matrix!(&data, |matrix| {
                validate_columns(matrix.ncols())?;
                let predictions = self
                    .fits
                    .iter()
                    .map(|fit| match fit {
                        PointFit::Model(fit) => match fit.fit.as_ref() {
                            NativeFit::Hybrid(fit) => fit.predict(matrix),
                            NativeFit::Proximal(fit) => fit.predict(matrix),
                        }
                        .map_err(fit_error),
                        PointFit::Lasso(fit) => fit.fit.predict(matrix).map_err(fit_error),
                    })
                    .collect::<PyResult<_>>()?;
                Ok((matrix.nrows(), predictions))
            })
        })
    }
}

// Share typed penalty conversion and fit records across the two file entry points.
macro_rules! solve_file {
    ($run:ident, $output:ident, $file:ident, $solver:ident, $response:ident,
     $family:ident, $intercept:ident, $normalization:ident, $base:ident,
     $request:ident $(, $cv:ident, $parallel:ident)?) => {{
        use path::{PointFit, Request};
        use shrinkage::experimental::BufferedPath;
        let nfeatures = $file.reader.ncols();
        let mut buffer = vec![0.; $file.block[0] * $file.block[1]];
        macro_rules! solve {
            ($template:expr, $points:expr, $record:expr) => {{
                let candidates = match $points {
                    Request::Explicit(points) => BufferedPath::Explicit(points),
                    Request::Automatic(options) => BufferedPath::Automatic(options),
                };
                macro_rules! fit {
                    ($datafit:expr) => {{
                        let problem = PenalizedProblem::new(
                            $file.reader.as_ref(),
                            $datafit.fit_intercept($intercept),
                            $template,
                        ).normalize($normalization);
                        let run = shrinkage::experimental::$run;
                        $(let run = if $parallel {
                            shrinkage::experimental::cross_validate_buffered_parallel
                        } else {
                            run
                        };)?
                        run(
                            &problem, &$solver, candidates, $(&$cv,)? $file.block, &mut buffer,
                        ).map_err(DetachedError::from)?
                    }};
                }
                let result = match $family {
                    Family::Gaussian => fit!(Gaussian::new(&$response)),
                    Family::Binomial => fit!(Binomial::new(&$response)),
                };
                Ok($output::collect(
                    result, $family, "proximal_gradient", nfeatures,
                    |fit| PointFit::model(NativeFit::Proximal(Box::new(fit)), $family),
                    $record,
                ))
            }};
        }
        path::with_penalty!($base, $request, solve, nfeatures)
    }};
}
pub(super) use solve_file;
