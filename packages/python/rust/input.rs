//! Owned input for the Python numerical boundary.

mod buffered;
pub(crate) use buffered::FileDesign;
mod sparse;
mod storage;

use std::num::NonZeroUsize;

use faer::{Col, MatRef};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use shrinkage::DesignLayout;
use sparse::CscDesign;
use storage::DenseStorage;

/// A matrix snapshot with no borrowed Python storage.
pub(crate) enum Design {
    Dense(DenseDesign),
    Csc(CscDesign),
}

// Dispatch once so the solvers retain each backend's native operations.
macro_rules! with_matrix {
    ($design:expr, |$matrix:ident| $body:expr) => {
        match $design {
            $crate::input::Design::Dense(dense) => {
                let $matrix = &dense.matrix();
                $body
            }
            $crate::input::Design::Csc($matrix) => $body,
        }
    };
}
pub(crate) use with_matrix;

impl Design {
    fn from_python(
        x: &Bound<'_, PyAny>,
        copy: bool,
        layout: Option<&dyn DesignLayout>,
    ) -> PyResult<Self> {
        require_copy(copy)?;
        if x.hasattr("format")? && x.hasattr("toarray")? {
            sparse::from_python(x).map(Self::Csc)
        } else {
            DenseDesign::from_python(x, layout).map(Self::Dense)
        }
    }

    pub(crate) fn for_prediction(x: &Bound<'_, PyAny>, copy: bool) -> PyResult<Self> {
        let design = Self::from_python(x, copy, None)?;
        design.validate_dense_values()?;
        Ok(design)
    }

    pub(crate) fn validate_dense_values(&self) -> PyResult<()> {
        if let Self::Dense(dense) = self {
            validate_finite("X", dense.values.as_slice())?;
        }
        Ok(())
    }

    pub(crate) fn with_execution<T>(
        &self,
        requested: Option<NonZeroUsize>,
        folds: Option<usize>,
        path_points: usize,
        fit: impl FnOnce(&shrinkage::parallel::Execution<'_>) -> Result<T, crate::common::DetachedError>,
    ) -> Result<T, crate::common::DetachedError> {
        use crate::common::DetachedError;
        use shrinkage::parallel::Execution;

        let threads =
            shrinkage::parallel::thread_budget(requested, None).map_err(DetachedError::value)?;
        let (stored_values, columns) = match self {
            Self::Dense(dense) => (dense.values.as_slice().len(), dense.shape.1),
            Self::Csc(sparse) => (sparse.val().len(), sparse.ncols()),
        };
        Execution::with_path_pool(
            Some(threads),
            stored_values,
            columns,
            folds,
            path_points,
            fit,
        )
        .map_err(DetachedError::runtime)?
    }

    fn nrows(&self) -> usize {
        use shrinkage::lazymatrix::MatrixShape;
        with_matrix!(self, |matrix| matrix.nrows())
    }
}

pub(crate) struct Inputs {
    pub(crate) design: Design,
    pub(crate) response: Vec<f64>,
}

impl Inputs {
    pub(crate) fn from_python(
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        copy: bool,
        solver: &dyn DesignLayout,
    ) -> PyResult<Self> {
        if FileDesign::from_python(x, copy)?.is_some() {
            return Err(PyValueError::new_err(
                "memmap fitting requires a single Problem.fit_with(ProximalGradient()) call; paths and cross-validation are unsupported",
            ));
        }
        Self::snapshot(x, y, copy, solver)
    }

    pub(crate) fn snapshot(
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        copy: bool,
        solver: &dyn DesignLayout,
    ) -> PyResult<Self> {
        // The Rust training entry points validate the owned dense values.
        let design = Design::from_python(x, copy, Some(solver))?;
        let response = read_response(y, design.nrows())?;
        Ok(Self { design, response })
    }
}

/// A contiguous snapshot with no borrowed Python storage.
pub(crate) struct DenseDesign {
    values: DenseStorage,
    row_major: bool,
    shape: (usize, usize),
}

impl DenseDesign {
    fn from_python(x: &Bound<'_, PyAny>, layout: Option<&dyn DesignLayout>) -> PyResult<Self> {
        let numpy = x.py().import("numpy")?;
        let array_type = numpy.getattr("ndarray")?;
        let dtype = numpy.getattr("dtype")?.call1(("float64",))?;
        let buffer = array_buffer::<f64>(x, "X", 2, &array_type, &dtype)?;
        let shape = (buffer.shape()[0], buffer.shape()[1]);
        let row_major = buffer.is_c_contiguous()
            && layout.is_some_and(|solver| !solver.prefers_column_major(shape.0, shape.1));
        let values = DenseStorage::copy_from(&buffer, x.py(), row_major)?;
        if shape.0.checked_mul(shape.1) != Some(values.as_slice().len()) {
            return Err(PyValueError::new_err("invalid dense matrix dimensions"));
        }
        Ok(Self {
            values,
            shape,
            row_major,
        })
    }

    pub(crate) fn matrix(&self) -> MatRef<'_, f64> {
        if self.row_major {
            MatRef::from_row_major_slice(self.values.as_slice(), self.shape.0, self.shape.1)
        } else {
            MatRef::from_column_major_slice(self.values.as_slice(), self.shape.0, self.shape.1)
        }
    }
}

/// A dense single-response problem whose storage is independent of Python objects.
#[pyclass(frozen, name = "_DenseInputs", module = "shrinkage._shrinkage")]
pub(crate) struct DenseInputs {
    pub(crate) design: DenseDesign,
    pub(crate) response: Vec<f64>,
}

impl DenseInputs {
    pub(crate) fn from_python(
        x: &Bound<'_, PyAny>,
        y: &Bound<'_, PyAny>,
        copy: bool,
        layout: Option<&dyn DesignLayout>,
    ) -> PyResult<Self> {
        require_copy(copy)?;
        let design = DenseDesign::from_python(x, layout)?;
        validate_finite("X", design.values.as_slice())?;
        let response = read_response(y, design.shape.0)?;
        Ok(Self { design, response })
    }
}

#[pymethods]
impl DenseInputs {
    #[getter]
    fn shape(&self) -> (usize, usize) {
        self.design.shape
    }

    /// Inspect the owned buffers while exercising detached native access.
    fn _snapshot(&self, py: Python<'_>) -> (Vec<f64>, Vec<f64>) {
        py.detach(|| {
            (
                self.design.values.as_slice().to_vec(),
                self.response.clone(),
            )
        })
    }
}

pub(crate) fn read_response(y: &Bound<'_, PyAny>, nrows: usize) -> PyResult<Vec<f64>> {
    let py = y.py();
    let numpy = py.import("numpy")?;
    let dtype = numpy.getattr("dtype")?.call1(("float64",))?;
    let buffer = array_buffer::<f64>(y, "y", 1, &numpy.getattr("ndarray")?, &dtype)?;
    if nrows == 0 {
        return Err(PyValueError::new_err(
            "X must contain at least one observation",
        ));
    }
    if buffer.shape()[0] != nrows {
        return Err(PyValueError::new_err(format!(
            "y length ({}) must equal the number of X rows ({nrows})",
            buffer.shape()[0],
        )));
    }
    let response = buffer.to_vec(py)?;
    validate_finite("y", &response)?;
    Ok(response)
}

fn array_buffer<T: Element>(
    value: &Bound<'_, PyAny>,
    name: &str,
    dimensions: usize,
    array_type: &Bound<'_, PyAny>,
    dtype: &Bound<'_, PyAny>,
) -> PyResult<PyBuffer<T>> {
    // Exact arrays keep subclass hooks and implicit array protocols out of this boundary.
    if !value.get_type().is(array_type) {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a numpy.ndarray; subclasses and array-like objects are unsupported",
        )));
    }
    if !value.getattr("dtype")?.eq(dtype)? {
        return Err(PyTypeError::new_err(format!(
            "{name} must have native-endian {dtype} dtype; convert explicitly with numpy.asarray",
        )));
    }
    if !value.getattr("flags")?.getattr("aligned")?.is_truthy()? {
        return Err(PyValueError::new_err(format!(
            "{name} must have aligned storage; make an aligned copy with numpy.require",
        )));
    }
    let actual_dimensions: usize = value.getattr("ndim")?.extract()?;
    if actual_dimensions != dimensions {
        let expected = if dimensions == 2 {
            "two-dimensional"
        } else {
            "one-dimensional"
        };
        return Err(PyValueError::new_err(format!(
            "{name} must be {expected}; got {} dimensions",
            actual_dimensions,
        )));
    }
    PyBuffer::<T>::get(value)
}

fn require_copy(copy: bool) -> PyResult<()> {
    if !copy {
        return Err(PyValueError::new_err(
            "copy=False is unsupported; numerical operations require Rust-owned storage",
        ));
    }
    Ok(())
}

fn validate_finite(name: &str, values: &[f64]) -> PyResult<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(PyValueError::new_err(format!(
            "{name} must contain only finite values",
        )));
    }
    Ok(())
}

/// Inspect the owned snapshot selected for a solver.
#[pyfunction]
#[pyo3(signature = (x, y, *, copy = true, solver = None))]
pub(crate) fn _prepare_dense_inputs(
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    copy: bool,
    solver: Option<&crate::model::PySolver>,
) -> PyResult<DenseInputs> {
    DenseInputs::from_python(x, y, copy, solver.map(|s| s as &dyn DesignLayout))
}

/// Predict from owned, checked sparse storage using fitted original-scale parameters.
#[pyfunction]
pub(crate) fn _predict_sparse(
    x: &Bound<'_, PyAny>,
    coefficients: Vec<f64>,
    intercept: f64,
) -> PyResult<Vec<f64>> {
    use pyo3::exceptions::PyFloatingPointError;
    use shrinkage::lazymatrix::MatVecInto;

    let matrix = sparse::from_python(x)?;
    if matrix.ncols() != coefficients.len() {
        return Err(PyValueError::new_err(format!(
            "X has {} features, but PenalizedRegressor is expecting {} features as input",
            matrix.ncols(),
            coefficients.len()
        )));
    }
    x.py().detach(|| {
        let coefficients = Col::from_iter(coefficients);
        let mut predictions = Col::zeros(matrix.nrows());
        matrix.matvec_into(&coefficients, &mut predictions).unwrap();
        predictions
            .iter()
            .map(|&product| {
                let prediction = product + intercept;
                if prediction.is_finite() {
                    Ok(prediction)
                } else {
                    Err(PyFloatingPointError::new_err("nonfinite CSC prediction"))
                }
            })
            .collect()
    })
}

#[pyfunction]
pub(crate) fn _predict_memmap(
    x: &Bound<'_, PyAny>,
    coefficients: Vec<f64>,
    intercept: f64,
) -> PyResult<Vec<f64>> {
    let file = FileDesign::from_python(x, true)?
        .ok_or_else(|| PyValueError::new_err("expected a memmap"))?;
    x.py().detach(|| file.predict(&coefficients, intercept))
}
