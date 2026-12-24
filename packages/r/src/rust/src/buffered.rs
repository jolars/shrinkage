//! Packed file metadata from the R boundary.

use extendr_api::{Result, prelude::*};
use shrinkage_core::lazymatrix::{
    BinaryLayout, BinaryMatrix, BufferedMatrix, ByteOrder, MatVecInto, MatrixShape,
};

use crate::{error, field, penalty::string};

pub(crate) struct FileDesign {
    pub(crate) reader: BinaryMatrix<f64>,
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
        let reader =
            BinaryMatrix::open_with_options(path, [rows, cols], layout, endian, offset as u64)
                .map_err(error)?;

        // Fit complete storage lanes into 256 KiB when possible. Longer lanes
        // are split into consecutive segments without increasing the budget.
        const ELEMENTS: usize = 256 * 1024 / size_of::<f64>();
        let block = match layout {
            BinaryLayout::ColumnMajor => {
                let height = rows.clamp(1, ELEMENTS);
                [height, cols.clamp(1, ELEMENTS / height)]
            }
            BinaryLayout::RowMajor => {
                let width = cols.clamp(1, ELEMENTS);
                [rows.clamp(1, ELEMENTS / width), width]
            }
        };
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
        let matrix = BufferedMatrix::new(&self.reader, self.block);
        let mut result = Vec::new();
        let mut prediction = vec![0.; matrix.nrows()];
        for point in coefficients.chunks_exact(stride) {
            let weights = faer::ColRef::from_slice(&point[1..]);
            matrix
                .matvec_into(&weights, &mut prediction)
                .map_err(error)?;
            for &value in &prediction {
                let value = value + point[0];
                if !value.is_finite() {
                    return Err(error("nonfinite prediction"));
                }
                result.push(value);
            }
        }
        Ok(result)
    }
}
