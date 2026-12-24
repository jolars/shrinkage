//! Read a direct NumPy mapping by path without borrowing Python memory.

use pyo3::exceptions::{PyFloatingPointError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use shrinkage::experimental::{DEFAULT_BLOCK_ELEMENTS, buffered_block_shape};
use shrinkage::lazymatrix::{
    BinaryLayout, BinaryMatrix, BufferedMatrix, ByteOrder, MatVecInto, MatrixShape, ReadBlock,
    WidenF32,
};
use std::path::PathBuf;

type Metadata = (PathBuf, u64, usize, usize, bool, bool, bool);

type Reader = dyn ReadBlock<f64, Error = std::io::Error> + Send + Sync;

pub(crate) struct FileDesign {
    pub(crate) reader: Box<Reader>,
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
        let Some((path, offset, rows, cols, fortran, little, single)) = metadata else {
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
        let reader: Box<Reader> = if single {
            let file =
                BinaryMatrix::<f32>::open_with_options(path, [rows, cols], layout, endian, offset)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
            Box::new(WidenF32::new(file))
        } else {
            Box::new(
                BinaryMatrix::<f64>::open_with_options(path, [rows, cols], layout, endian, offset)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?,
            )
        };
        let block = buffered_block_shape(reader.as_ref(), DEFAULT_BLOCK_ELEMENTS);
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
        let matrix = BufferedMatrix::new(self.reader.as_ref(), self.block);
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
