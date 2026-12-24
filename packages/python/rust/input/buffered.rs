//! Read a direct NumPy mapping by path without borrowing Python memory.

use pyo3::exceptions::{PyFloatingPointError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use shrinkage::experimental::{DEFAULT_BLOCK_ELEMENTS, buffered_block_shape};
use shrinkage::lazymatrix::{
    BinaryLayout, BinaryMatrix, BufferedMatrix, ByteOrder, MatVecInto, MatrixShape,
};
use std::path::PathBuf;

type Metadata = (PathBuf, u64, usize, usize, bool, bool);

pub(crate) struct FileDesign {
    pub(crate) reader: BinaryMatrix<f64>,
    pub(crate) block: [usize; 2],
}

impl FileDesign {
    pub(crate) fn from_python(x: &Bound<'_, PyAny>, copy: bool) -> PyResult<Option<Self>> {
        super::require_copy(copy)?;
        let metadata: Option<Metadata> = x
            .py()
            .import("shrinkage._buffered")?
            .call_method1("metadata", (x,))?
            .extract()?;
        let Some((path, offset, rows, cols, fortran, little)) = metadata else {
            return Ok(None);
        };
        let endian = if little {
            ByteOrder::LittleEndian
        } else {
            ByteOrder::BigEndian
        };
        let layout = if fortran {
            BinaryLayout::ColumnMajor
        } else {
            BinaryLayout::RowMajor
        };
        let reader = BinaryMatrix::open_with_options(path, [rows, cols], layout, endian, offset)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let block = buffered_block_shape(&reader, DEFAULT_BLOCK_ELEMENTS);
        Ok(Some(Self { reader, block }))
    }

    pub(crate) fn predict(&self, coefficients: &[f64], intercept: f64) -> PyResult<Vec<f64>> {
        if self.reader.ncols() != coefficients.len() {
            return Err(PyValueError::new_err(format!(
                "prediction matrix has {} columns; expected {}",
                self.reader.ncols(),
                coefficients.len()
            )));
        }
        let matrix = BufferedMatrix::new(&self.reader, self.block);
        let mut result = vec![0.; matrix.nrows()];
        matrix
            .matvec_into(&faer::ColRef::from_slice(coefficients), &mut result)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        for value in &mut result {
            *value += intercept;
            if !value.is_finite() {
                return Err(PyFloatingPointError::new_err("nonfinite memmap prediction"));
            }
        }
        Ok(result)
    }
}
