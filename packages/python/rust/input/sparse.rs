//! Checked SciPy sparse snapshots for the Rust sparse backend.

use super::{array_buffer, validate_finite};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use shrinkage::lazymatrix::SprsCsc;
use sprs::CsMat;

pub(super) type CscDesign = SprsCsc<CsMat<f64>>;

pub(super) fn from_python(x: &Bound<'_, PyAny>) -> PyResult<CscDesign> {
    let py = x.py();
    let scipy = py.import("scipy.sparse")?;
    let format = x.getattr("format")?.extract::<String>()?;
    let csc = format == "csc"
        && (x.is_instance(&scipy.getattr("csc_matrix")?)?
            || x.is_instance(&scipy.getattr("csc_array")?)?);
    let csr = format == "csr"
        && (x.is_instance(&scipy.getattr("csr_matrix")?)?
            || x.is_instance(&scipy.getattr("csr_array")?)?);
    if !csc && !csr {
        return Err(PyTypeError::new_err(
            "unsupported sparse X format. Use a SciPy CSC or CSR matrix or array",
        ));
    }
    let shape: (usize, usize) = x.getattr("shape")?.extract()?;
    let numpy = py.import("numpy")?;
    let ndarray = numpy.getattr("ndarray")?;
    let dtype = numpy.getattr("dtype")?.call1(("float64",))?;
    let values =
        array_buffer::<f64>(&x.getattr("data")?, "X.data", 1, &ndarray, &dtype)?.to_vec(py)?;
    validate_finite("X.data", &values)?;
    let indices = read_indices(&x.getattr("indices")?, "X.indices", &numpy, &ndarray)?;
    let offsets = read_indices(&x.getattr("indptr")?, "X.indptr", &numpy, &ndarray)?;
    // sprs also allows views with shifted pointers. A SciPy snapshot starts at zero.
    let outer = if csc { shape.1 } else { shape.0 };
    if offsets.first() != Some(&0)
        || offsets.last() != Some(&values.len())
        || outer.checked_add(1) != Some(offsets.len())
        || indices.len() != values.len()
    {
        return Err(PyValueError::new_err(format!(
            "invalid {} shape, pointers, or buffer lengths",
            format.to_uppercase(),
        )));
    }
    let matrix = if csc {
        CsMat::try_new_csc(shape, offsets, indices, values)
    } else {
        CsMat::try_new(shape, offsets, indices, values)
    }
    .map_err(|(_, _, _, error)| {
        PyValueError::new_err(format!("invalid {}: {error}", format.to_uppercase()))
    })?;
    let matrix = if csc { matrix } else { matrix.to_csc() };
    SprsCsc::try_new(matrix).map_err(|_| PyValueError::new_err("expected a CSC matrix"))
}

fn read_indices(
    array: &Bound<'_, PyAny>,
    name: &str,
    numpy: &Bound<'_, PyModule>,
    ndarray: &Bound<'_, PyAny>,
) -> PyResult<Vec<usize>> {
    let dtype = numpy.getattr("dtype")?;
    let i32_dtype = dtype.call1(("int32",))?;
    let i64_dtype = dtype.call1(("int64",))?;
    let actual = array.getattr("dtype")?;
    let py = array.py();
    let invalid = || PyValueError::new_err(format!("{name} contains an out-of-range index"));
    if actual.eq(&i32_dtype)? {
        array_buffer::<i32>(array, name, 1, ndarray, &i32_dtype)?
            .to_vec(py)?
            .into_iter()
            .map(|value| usize::try_from(value).map_err(|_| invalid()))
            .collect()
    } else if actual.eq(&i64_dtype)? {
        array_buffer::<i64>(array, name, 1, ndarray, &i64_dtype)?
            .to_vec(py)?
            .into_iter()
            .map(|value| usize::try_from(value).map_err(|_| invalid()))
            .collect()
    } else {
        Err(PyTypeError::new_err(format!(
            "{name} must have native-endian int32 or int64 dtype"
        )))
    }
}
