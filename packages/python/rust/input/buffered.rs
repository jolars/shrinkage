//! Read a direct NumPy mapping by path without borrowing Python memory.

use pyo3::exceptions::{PyFloatingPointError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use shrinkage::experimental::{DEFAULT_BLOCK_ELEMENTS, buffered_block_shape};
use shrinkage::lazymatrix::{
    BinaryLayout, BinaryMatrix, BufferedMatrix, ByteOrder, IntegerMatrix, MatrixShape, ReadBlock,
    WidenF32,
};
use std::path::PathBuf;

type Metadata = (PathBuf, u64, usize, usize, bool, bool, String);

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
        let Some((path, offset, rows, cols, fortran, little, dtype)) = metadata else {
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
        macro_rules! open {
            ($reader:ty) => {
                <$reader>::open_with_options(path, [rows, cols], layout, endian, offset)
                    .map_err(|e| PyValueError::new_err(e.to_string()))?
            };
        }
        let reader: Box<Reader> = match dtype.as_str() {
            "float32" => Box::new(WidenF32::new(open!(BinaryMatrix<f32>))),
            "float64" => Box::new(open!(BinaryMatrix<f64>)),
            "int8" => Box::new(open!(IntegerMatrix<i8>)),
            "uint8" => Box::new(open!(IntegerMatrix<u8>)),
            "int16" => Box::new(open!(IntegerMatrix<i16>)),
            "uint16" => Box::new(open!(IntegerMatrix<u16>)),
            "int32" => Box::new(open!(IntegerMatrix<i32>)),
            "uint32" => Box::new(open!(IntegerMatrix<u32>)),
            "int64" => Box::new(open!(IntegerMatrix<i64>)),
            "uint64" => Box::new(open!(IntegerMatrix<u64>)),
            _ => return Err(PyValueError::new_err("invalid memmap dtype")),
        };
        let block = buffered_block_shape(reader.as_ref(), DEFAULT_BLOCK_ELEMENTS);
        Ok(Some(Self { reader, block }))
    }

    pub(crate) fn validate_prediction_input(&self) -> PyResult<()> {
        use std::ops::ControlFlow;
        let matrix = BufferedMatrix::new(self.reader.as_ref(), self.block);
        let status = matrix
            .scan(|_, _, block| {
                if block.values().iter().all(|value| value.is_finite()) {
                    ControlFlow::Continue(())
                } else {
                    ControlFlow::Break(())
                }
            })
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        if status.is_break() {
            return Err(PyFloatingPointError::new_err(
                "nonfinite memmap prediction input",
            ));
        }
        Ok(())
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
        let mut result = vec![intercept; matrix.nrows()];
        matrix
            .matmat_add_into(
                &faer::MatRef::from_column_major_slice(coefficients, matrix.ncols(), 1),
                &mut faer::MatMut::from_column_major_slice_mut(&mut result, matrix.nrows(), 1),
            )
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        for value in &result {
            if !value.is_finite() {
                return Err(PyFloatingPointError::new_err("nonfinite memmap prediction"));
            }
        }
        Ok(result)
    }
}
