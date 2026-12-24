//! Gaussian lasso calls over owned input, detached from the Python interpreter.

use std::{num::NonZeroUsize, sync::Arc};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use shrinkage::lazymatrix::MatrixShape;
use shrinkage::{L1, Lasso, LassoFit, PathOptions};

use crate::common::{
    self, DetachedError, fit_error, normalization as normalization_name, parse_stopping, positive,
};

use crate::input::{Design, Inputs, with_matrix};

use crate::model::{Family, PenaltyRecord, PyModelPath, cross_validation, path};

enum Request {
    Explicit(Vec<f64>),
    Automatic(PathOptions),
}

impl Request {
    fn parse(lambdas: Option<Vec<f64>>, options: Option<path::OptionsInput>) -> PyResult<Self> {
        match (lambdas, options) {
            (Some(lambdas), None) => Ok(Self::Explicit(lambdas)),
            (None, Some(options)) => Ok(Self::Automatic(path::path_options(options)?)),
            _ => Err(PyValueError::new_err(
                "supply exactly one of lambdas or options",
            )),
        }
    }

    fn points(&self) -> usize {
        match self {
            Self::Explicit(lambdas) => lambdas.len(),
            Self::Automatic(options) => options.requested_points(),
        }
    }
}

fn point(fit: LassoFit) -> path::PointFit {
    path::PointFit::Lasso(PyLassoFit { fit: Arc::new(fit) })
}

fn penalty(_: usize, penalty: &L1) -> PenaltyRecord {
    ("l1".into(), penalty.lambda(), 0.0, None, None)
}

#[pyclass(frozen, name = "_Lasso", module = "shrinkage._shrinkage")]
pub(crate) struct PyLasso {
    model: Lasso,
    n_threads: Option<NonZeroUsize>,
}

#[pymethods]
impl PyLasso {
    #[new]
    #[pyo3(signature = (lambda_, fit_intercept, normalization, stopping, max_iterations, *, n_threads = None))]
    fn new(
        lambda_: f64,
        fit_intercept: bool,
        normalization: &str,
        stopping: Option<(String, f64, f64)>,
        max_iterations: isize,
        n_threads: Option<isize>,
    ) -> PyResult<Self> {
        let normalization = normalization_name(normalization)?;
        let max_iterations = positive("max_iterations", max_iterations)?;
        let mut model = Lasso::new(lambda_)
            .fit_intercept(fit_intercept)
            .normalize(normalization)
            .max_iterations(max_iterations);
        if let Some(stopping) = stopping {
            model = model.terminate_on(parse_stopping(stopping)?);
        }
        Ok(Self {
            model,
            n_threads: common::thread_budget(n_threads)?,
        })
    }

    #[pyo3(signature = (x, y, *, copy = true))]
    fn fit(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        copy: bool,
    ) -> PyResult<PyLassoFit> {
        let data = Inputs::from_python(x, y, copy, &self.model)?;
        // All buffer exports have ended, and the closure reads only Rust-owned data.
        let fit = py.detach(|| {
            data.design
                .with_execution(self.n_threads, None, 0, |execution| {
                    execution.install(|| {
                        with_matrix!(&data.design, |matrix| self
                            .model
                            .fit(&execution.matrix(matrix), &data.response)
                            .map_err(DetachedError::from))
                    })
                })
        });
        fit.map(|fit| PyLassoFit { fit: Arc::new(fit) })
            .map_err(DetachedError::into_python)
    }

    #[pyo3(signature = (x, y, *, lambdas = None, options = None, copy = true))]
    fn path(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        lambdas: Option<Vec<f64>>,
        options: Option<path::OptionsInput>,
        copy: bool,
    ) -> PyResult<PyModelPath> {
        let request = Request::parse(lambdas, options)?;
        let data = Inputs::from_python(x, y, copy, &self.model)?;
        if matches!(&request, Request::Explicit(lambdas) if lambdas.is_empty()) {
            // An empty path returns before Rust validates the matrix values.
            data.design.validate_dense_values()?;
        }
        py.detach(|| {
            data.design
                .with_execution(self.n_threads, None, request.points(), |execution| {
                    execution.install(|| {
                        with_matrix!(&data.design, |matrix| {
                            let matrix = &execution.matrix(matrix);
                            let path = match (&request, execution.path_options()) {
                                (Request::Explicit(lambdas), Some(parallel)) => self
                                    .model
                                    .fit_path_parallel(matrix, &data.response, lambdas, parallel),
                                (Request::Automatic(options), Some(parallel)) => {
                                    self.model.fit_regularization_path_parallel(
                                        matrix,
                                        &data.response,
                                        options,
                                        parallel,
                                    )
                                }
                                (Request::Explicit(lambdas), None) => {
                                    self.model.fit_path(matrix, &data.response, lambdas)
                                }
                                (Request::Automatic(options), None) => self
                                    .model
                                    .fit_regularization_path(matrix, &data.response, options),
                            }
                            .map_err(DetachedError::from)?;
                            Ok(path::collect(
                                path,
                                Family::Gaussian,
                                "coordinate_descent",
                                matrix.ncols(),
                                point,
                                penalty,
                            ))
                        })
                    })
                })
        })
        .map_err(DetachedError::into_python)
    }

    #[pyo3(signature = (x, y, *, cv, lambdas = None, options = None, copy = true))]
    #[allow(clippy::too_many_arguments)]
    fn cross_validate(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        cv: cross_validation::OptionsInput,
        lambdas: Option<Vec<f64>>,
        options: Option<path::OptionsInput>,
        copy: bool,
    ) -> PyResult<cross_validation::Output> {
        let request = Request::parse(lambdas, options)?;
        let cv = cross_validation::Options::parse(cv, Family::Gaussian)?;
        let data = Inputs::from_python(x, y, copy, &self.model)?;
        py.detach(|| {
            let cv = cv.build(&data.response)?;
            data.design.with_execution(
                self.n_threads,
                Some(cv.folds().nfolds()),
                request.points(),
                |execution| {
                    execution.install(|| {
                        with_matrix!(&data.design, |matrix| {
                            let matrix = &execution.matrix(matrix);
                            let result =
                                match (&request, execution.path_options(), execution.is_parallel())
                                {
                                    (Request::Explicit(lambdas), Some(parallel), _) => {
                                        self.model.cross_validate_path_with_parallel_paths(
                                            matrix,
                                            &data.response,
                                            lambdas,
                                            &cv,
                                            parallel,
                                        )
                                    }
                                    (Request::Automatic(options), Some(parallel), _) => self
                                        .model
                                        .cross_validate_regularization_path_with_parallel_paths(
                                            matrix,
                                            &data.response,
                                            options,
                                            &cv,
                                            parallel,
                                        ),
                                    (Request::Explicit(lambdas), None, true) => {
                                        self.model.cross_validate_path_parallel(
                                            matrix,
                                            &data.response,
                                            lambdas,
                                            &cv,
                                        )
                                    }
                                    (Request::Automatic(options), None, true) => {
                                        self.model.cross_validate_regularization_path_parallel(
                                            matrix,
                                            &data.response,
                                            options,
                                            &cv,
                                        )
                                    }
                                    (Request::Explicit(lambdas), None, false) => self
                                        .model
                                        .cross_validate_path(matrix, &data.response, lambdas, &cv),
                                    (Request::Automatic(options), None, false) => {
                                        self.model.cross_validate_regularization_path(
                                            matrix,
                                            &data.response,
                                            options,
                                            &cv,
                                        )
                                    }
                                }
                                .map_err(DetachedError::from)?;
                            Ok(cross_validation::collect(
                                result,
                                Family::Gaussian,
                                "coordinate_descent",
                                matrix.ncols(),
                                point,
                                penalty,
                            ))
                        })
                    })
                },
            )
        })
        .map_err(DetachedError::into_python)
    }
}

#[pyclass(frozen, name = "_LassoFit", module = "shrinkage._shrinkage")]
#[derive(Clone)]
pub(crate) struct PyLassoFit {
    pub(crate) fit: Arc<LassoFit>,
}

#[pymethods]
impl PyLassoFit {
    #[getter]
    pub(crate) fn coefficients(&self) -> Vec<f64> {
        self.fit.coefficients().to_vec()
    }
    #[getter]
    pub(crate) fn intercept(&self) -> f64 {
        self.fit.intercept()
    }
    #[getter]
    fn centers(&self) -> Option<Vec<f64>> {
        self.fit.preprocessing().centers().map(<[f64]>::to_vec)
    }
    #[getter]
    fn scales(&self) -> Option<Vec<f64>> {
        self.fit.preprocessing().scales().map(<[f64]>::to_vec)
    }
    #[getter]
    fn centering(&self) -> &'static str {
        common::centering(self.fit.preprocessing().centering())
    }
    #[getter]
    fn scaling(&self) -> &'static str {
        common::scaling(self.fit.preprocessing().scaling())
    }
    #[getter]
    fn termination(&self) -> &'static str {
        common::termination(self.fit.termination())
    }
    #[getter]
    fn iterations(&self) -> usize {
        self.fit.iterations()
    }
    #[getter]
    fn objective(&self) -> f64 {
        self.fit.objective()
    }
    #[getter]
    fn kkt_violation(&self) -> f64 {
        self.fit.kkt_violation()
    }
    #[getter]
    fn dual_certificate(&self) -> Vec<f64> {
        self.fit.dual_certificate().to_vec()
    }
    #[getter]
    fn dual_objective(&self) -> f64 {
        self.fit.dual_objective()
    }
    #[getter]
    fn duality_gap(&self) -> f64 {
        self.fit.duality_gap()
    }
    #[getter]
    fn reference_loss(&self) -> f64 {
        self.fit.reference_loss()
    }
    #[getter]
    fn stopping(&self) -> (&'static str, f64, f64) {
        common::stopping(self.fit.stopping_criterion())
    }
    #[getter]
    fn stopping_value(&self) -> f64 {
        self.fit.stopping_value()
    }
    #[getter]
    fn stopping_threshold(&self) -> f64 {
        self.fit.stopping_threshold()
    }

    #[pyo3(signature = (x, *, copy = true))]
    fn predict(&self, py: Python<'_>, x: &Bound<'_, PyAny>, copy: bool) -> PyResult<Vec<f64>> {
        if let Some(file) = crate::input::FileDesign::from_python(x, copy)? {
            return py.detach(|| file.predict(self.fit.coefficients(), self.fit.intercept()));
        }
        let data = Design::for_prediction(x, copy)?;
        py.detach(|| with_matrix!(&data, |matrix| self.fit.predict(matrix)))
            .map_err(fit_error)
    }
}
