//! Checked SciPy sparse snapshots for the Rust sparse backend.

use super::{array_buffer, validate_finite};
use faer::sparse::{
    FaerError, SparseColMat, SparseRowMat, SymbolicSparseColMat, SymbolicSparseRowMat,
};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;

pub(super) type CscDesign = SparseColMat<usize, f64>;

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
    let (outer, inner) = if csc { (shape.1, shape.0) } else { shape };
    // Validate before passing Python input to faer's asserting constructors.
    if outer > isize::MAX as usize
        || inner > isize::MAX as usize
        || offsets.first() != Some(&0)
        || offsets.last() != Some(&values.len())
        || outer.checked_add(1) != Some(offsets.len())
        || indices.len() != values.len()
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(PyValueError::new_err(format!(
            "invalid {} shape, pointers, or buffer lengths",
            format.to_uppercase(),
        )));
    }
    if offsets.windows(2).any(|pair| {
        let entries = &indices[pair[0]..pair[1]];
        entries.last().is_some_and(|&index| index >= inner)
            || entries.windows(2).any(|pair| pair[0] >= pair[1])
    }) {
        return Err(PyValueError::new_err(format!(
            "invalid {} indices. Each row or column must contain sorted, unique indices in bounds",
            format.to_uppercase(),
        )));
    }
    if csc {
        let symbolic = SymbolicSparseColMat::new_checked(shape.0, shape.1, offsets, None, indices);
        Ok(SparseColMat::new(symbolic, values))
    } else {
        let symbolic = SymbolicSparseRowMat::new_checked(shape.0, shape.1, offsets, None, indices);
        SparseRowMat::new(symbolic, values)
            .to_col_major()
            .map_err(|error| match error {
                FaerError::OutOfMemory => PyMemoryError::new_err("could not convert CSR to CSC"),
                error => PyValueError::new_err(format!("could not convert CSR to CSC: {error}")),
            })
    }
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
