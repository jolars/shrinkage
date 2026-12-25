//! Packed file metadata from the R boundary.

use extendr_api::{Result, prelude::*};
use shrinkage_core::experimental::{DEFAULT_BLOCK_ELEMENTS, buffered_block_shape};
use shrinkage_core::lazymatrix::{
    BinaryLayout, BinaryMatrix, BufferedMatrix, ByteLookupMatrix, ByteOrder, IntegerMatrix,
    MatrixShape, ReadBlock, WidenF32,
};

use crate::{error, field, penalty::string};

type Reader = dyn ReadBlock<f64, Error = std::io::Error> + Send + Sync;

pub(crate) struct FileDesign {
    pub(crate) reader: Box<Reader>,
    pub(crate) block: [usize; 2],
}

impl FileDesign {
    pub(crate) fn open(design: &List) -> Result<Self> {
        let dims = field(design, "dim")?;
        let [rows, cols] = dims.as_integer_slice().unwrap_or_default() else {
            return Err(error("expected a two-dimensional design"));
        };
        let rows = usize::try_from(*rows).map_err(error)?;
        let cols = usize::try_from(*cols).map_err(error)?;
        let layout = match string(design, "layout")?.as_str() {
            "column-major" => BinaryLayout::ColumnMajor,
            "row-major" => BinaryLayout::RowMajor,
            _ => return Err(error("invalid file layout")),
        };
        let endian = match string(design, "endian")?.as_str() {
            "little" => ByteOrder::LittleEndian,
            "big" => ByteOrder::BigEndian,
            _ => return Err(error("invalid byte order")),
        };
        let offset: f64 = field(design, "offset")?.try_into()?;
        if !(0.0..=9_007_199_254_740_991.0).contains(&offset) || offset.fract() != 0.0 {
            return Err(error("invalid file offset"));
        }
        let path = string(design, "path")?;
        let storage = string(design, "type")?;
        macro_rules! integer {
            ($ty:ty) => {
                IntegerMatrix::<$ty>::open_with_options(
                    path,
                    [rows, cols],
                    layout,
                    endian,
                    offset as u64,
                )
                .map_err(error)?
            };
        }
        let reader: Box<Reader> = match storage.as_str() {
            "int8_na" => Box::new(integer!(i8).with_missing_value(i8::MIN)),
            "int16_na" => Box::new(integer!(i16).with_missing_value(i16::MIN)),
            "integer" => Box::new(integer!(i32).with_missing_value(i32::MIN)),
            "int8" => Box::new(integer!(i8)),
            "uint8" => Box::new(integer!(u8)),
            "int16" => Box::new(integer!(i16)),
            "uint16" => Box::new(integer!(u16)),
            "int32" => Box::new(integer!(i32)),
            "uint32" => Box::new(integer!(u32)),
            "int64" => Box::new(integer!(i64)),
            "uint64" => Box::new(integer!(u64)),
            "code256" => {
                let code = field(design, "code")?;
                let table = code
                    .as_real_slice()
                    .and_then(|values| values.try_into().ok())
                    .ok_or_else(|| error("expected 256 numeric values in the FBM code table"))?;
                Box::new(
                    ByteLookupMatrix::open_with_offset(
                        path,
                        [rows, cols],
                        layout,
                        offset as u64,
                        table,
                    )
                    .map_err(error)?,
                )
            }
            "double" => Box::new(
                BinaryMatrix::<f64>::open_with_options(
                    path,
                    [rows, cols],
                    layout,
                    endian,
                    offset as u64,
                )
                .map_err(error)?,
            ),
            "float" | "float_na" => {
                let file = BinaryMatrix::<f32>::open_with_options(
                    path,
                    [rows, cols],
                    layout,
                    endian,
                    offset as u64,
                )
                .map_err(error)?;
                let reader = WidenF32::new(file);
                // Both R packages reserve FLT_MIN for NA. Raw IEEE files do not.
                Box::new(if storage == "float_na" {
                    reader.with_missing_value(f32::MIN_POSITIVE)
                } else {
                    reader
                })
            }
            _ => return Err(error("invalid file storage type")),
        };
        let block = buffered_block_shape(reader.as_ref(), DEFAULT_BLOCK_ELEMENTS);
        Ok(Self { reader, block })
    }

    pub(crate) fn buffer(&self) -> Vec<f64> {
        vec![0.; self.block[0] * self.block[1]]
    }

    // R passes one intercept followed by original-scale coefficients per column.
    pub(crate) fn predict(&self, coefficients: &[f64]) -> Result<Vec<f64>> {
        let stride = self.reader.ncols() + 1;
        if coefficients.is_empty() || coefficients.len() % stride != 0 {
            return Err(error("invalid coefficient dimensions"));
        }
        let matrix = BufferedMatrix::new(self.reader.as_ref(), self.block);
        let mut result = Vec::new();
        let mut prediction = vec![0.; matrix.nrows()];
        for point in coefficients.chunks_exact(stride) {
            prediction.fill(point[0]);
            let weights = faer::MatRef::from_column_major_slice(&point[1..], matrix.ncols(), 1);
            matrix
                .matmat_add_into(
                    &weights,
                    &mut faer::MatMut::from_column_major_slice_mut(
                        &mut prediction,
                        matrix.nrows(),
                        1,
                    ),
                )
                .map_err(error)?;
            for &value in &prediction {
                if !value.is_finite() {
                    return Err(error("nonfinite prediction"));
                }
                result.push(value);
            }
        }
        Ok(result)
    }
}
