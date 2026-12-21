//! Checked SciPy sparse snapshots for the Rust sparse backend.

use super::{array_buffer, validate_finite};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use pyo3::buffer::{Element, PyBuffer};
use pyo3::exceptions::{PyMemoryError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PySlice;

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
    let data = array_buffer::<f64>(&x.getattr("data")?, "X.data", 1, &ndarray, &dtype)?;
    let indices = index_buffer(&x.getattr("indices")?, "X.indices", &numpy, &ndarray)?;
    let offsets = index_buffer(&x.getattr("indptr")?, "X.indptr", &numpy, &ndarray)?;
    if csr {
        use IndexBuffer::{I32, I64};
        return match (indices, offsets) {
            (I32(i), I32(p)) => csr_to_csc(py, shape, data, i, p),
            (I32(i), I64(p)) => csr_to_csc(py, shape, data, i, p),
            (I64(i), I32(p)) => csr_to_csc(py, shape, data, i, p),
            (I64(i), I64(p)) => csr_to_csc(py, shape, data, i, p),
        };
    }
    let values = data.to_vec(py)?;
    validate_finite("X.data", &values)?;
    let indices = indices.to_vec(py, "X.indices")?;
    let offsets = offsets.to_vec(py, "X.indptr")?;
    let (outer, inner) = (shape.1, shape.0);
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
    let symbolic = SymbolicSparseColMat::new_checked(shape.0, shape.1, offsets, None, indices);
    Ok(SparseColMat::new(symbolic, values))
}

enum IndexBuffer {
    I32(PyBuffer<i32>),
    I64(PyBuffer<i64>),
}

impl IndexBuffer {
    fn to_vec(&self, py: Python<'_>, name: &str) -> PyResult<Vec<usize>> {
        let invalid = || PyValueError::new_err(format!("{name} contains an out-of-range index"));
        match self {
            Self::I32(buffer) => buffer
                .to_vec(py)?
                .into_iter()
                .map(|value| usize::try_from(value).map_err(|_| invalid()))
                .collect(),
            Self::I64(buffer) => buffer
                .to_vec(py)?
                .into_iter()
                .map(|value| usize::try_from(value).map_err(|_| invalid()))
                .collect(),
        }
    }
}

fn index_buffer(
    array: &Bound<'_, PyAny>,
    name: &str,
    numpy: &Bound<'_, PyModule>,
    ndarray: &Bound<'_, PyAny>,
) -> PyResult<IndexBuffer> {
    let dtype = numpy.getattr("dtype")?;
    let i32_dtype = dtype.call1(("int32",))?;
    let i64_dtype = dtype.call1(("int64",))?;
    let actual = array.getattr("dtype")?;
    if actual.eq(&i32_dtype)? {
        array_buffer(array, name, 1, ndarray, &i32_dtype).map(IndexBuffer::I32)
    } else if actual.eq(&i64_dtype)? {
        array_buffer(array, name, 1, ndarray, &i64_dtype).map(IndexBuffer::I64)
    } else {
        Err(PyTypeError::new_err(format!(
            "{name} must have native-endian int32 or int64 dtype"
        )))
    }
}

// PyO3's safe copy operations require a complete buffer. Slice the NumPy
// array into views so scratch space stays bounded even for a single long row.
const CHUNK: usize = 16_384;

struct Reader<'py, T: Element> {
    py: Python<'py>,
    buffer: PyBuffer<T>,
    scratch: Vec<T>,
    start: usize,
}

impl<'py, T: Element + Default> Reader<'py, T> {
    fn new(py: Python<'py>, buffer: PyBuffer<T>) -> Self {
        let len = buffer.item_count();
        Self {
            py,
            buffer,
            scratch: vec![T::default(); len.min(CHUNK)],
            start: len,
        }
    }

    fn load(&mut self, start: usize) -> PyResult<()> {
        let len = self.buffer.item_count();
        if len <= CHUNK {
            self.buffer.copy_to_slice(self.py, &mut self.scratch)?;
        } else {
            let end = (start + CHUNK).min(len);
            let slice = PySlice::new(self.py, start as isize, end as isize, 1);
            let array = self.buffer.obj(self.py).ok_or_else(invalid_shape)?;
            let view = array.get_item(slice)?;
            PyBuffer::<T>::get(&view)?.copy_to_slice(self.py, &mut self.scratch[..end - start])?;
        }
        self.start = start;
        Ok(())
    }

    fn get(&mut self, index: usize) -> PyResult<T> {
        if index < self.start || index - self.start >= CHUNK {
            self.load(index)?;
        }
        Ok(self.scratch[index - self.start])
    }
}

fn invalid_shape() -> PyErr {
    PyValueError::new_err("invalid CSR shape, pointers, or buffer lengths")
}

fn invalid_indices() -> PyErr {
    PyValueError::new_err(
        "invalid CSR indices. Each row must contain sorted, unique indices in bounds",
    )
}

fn zeros<T: Default + Clone>(len: usize) -> PyResult<Vec<T>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|_| PyMemoryError::new_err("could not convert CSR to CSC"))?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

fn csr_to_csc<I, P>(
    py: Python<'_>,
    (nrows, ncols): (usize, usize),
    data: PyBuffer<f64>,
    indices: PyBuffer<I>,
    indptr: PyBuffer<P>,
) -> PyResult<CscDesign>
where
    I: Element + Default + TryInto<usize>,
    P: Element + Default + TryInto<usize>,
{
    let nnz = data.item_count();
    if nrows > isize::MAX as usize
        || ncols > isize::MAX as usize
        || indptr.item_count() != nrows + 1
        || indices.item_count() != nnz
    {
        return Err(invalid_shape());
    }
    let mut pointers = Reader::new(py, indptr);
    if pointers.get(0)?.try_into().ok() != Some(0) {
        return Err(invalid_shape());
    }
    let mut columns = Reader::new(py, indices);
    let mut offsets = zeros::<usize>(ncols + 1)?;
    for i in 0..nnz {
        let col = columns.get(i)?.try_into().map_err(|_| invalid_indices())?;
        if col >= ncols {
            return Err(invalid_indices());
        }
        offsets[col + 1] += 1;
    }
    for j in 0..ncols {
        offsets[j + 1] += offsets[j];
    }
    let mut next = zeros::<usize>(ncols)?;
    next.copy_from_slice(&offsets[..ncols]);
    let mut rows = zeros::<usize>(nnz)?;
    let mut values = zeros::<f64>(nnz)?;
    let mut data = Reader::new(py, data);
    // Visiting rows in order places each column's entries in sorted order.
    let mut start = 0;
    for row in 0..nrows {
        let end = pointers
            .get(row + 1)?
            .try_into()
            .map_err(|_| invalid_shape())?;
        if end < start || end > nnz {
            return Err(invalid_shape());
        }
        let mut previous = None;
        for i in start..end {
            let col = columns.get(i)?.try_into().map_err(|_| invalid_indices())?;
            // Recheck the column and count before scattering. The Python
            // buffers are mutable between the counting and filling passes.
            if col >= ncols
                || previous.is_some_and(|last| last >= col)
                || next[col] >= offsets[col + 1]
            {
                return Err(invalid_indices());
            }
            previous = Some(col);
            let value = data.get(i)?;
            if !value.is_finite() {
                return Err(PyValueError::new_err(
                    "X.data must contain only finite values",
                ));
            }
            let slot = next[col];
            rows[slot] = row;
            values[slot] = value;
            next[col] += 1;
        }
        start = end;
    }
    if start != nnz {
        return Err(invalid_shape());
    }
    let symbolic = SymbolicSparseColMat::new_checked(nrows, ncols, offsets, None, rows);
    Ok(SparseColMat::new(symbolic, values))
}
