use extendr_api::Result;
use extendr_api::prelude::*;

use faer::MatRef;
use faer::sparse::{SparseColMatRef, SymbolicSparseColMatRef};

mod buffered;
mod model;
mod penalty;
mod result;

fn optional(value: Option<impl Into<Robj>>) -> Robj {
    value.map(Into::into).unwrap_or_else(|| ().into())
}

fn error(message: impl ToString) -> Error {
    Error::Other(message.to_string())
}

fn field(list: &List, name: &str) -> Result<Robj> {
    list.iter()
        .find(|(key, _)| *key == name)
        .map(|(_, value)| value)
        .ok_or_else(|| error(format!("missing native argument '{name}'")))
}

#[extendr]
fn shrinkage_thread_budget_native(requested: Robj, checking: bool) -> Result<i32> {
    use std::num::NonZeroUsize;

    let requested = if requested.is_null() {
        None
    } else {
        Some(
            NonZeroUsize::new(requested.try_into()?)
                .ok_or_else(|| error("n_threads must be positive"))?,
        )
    };
    let limit = if checking { NonZeroUsize::new(2) } else { None };
    let budget = shrinkage_core::parallel::thread_budget(requested, limit).map_err(error)?;
    i32::try_from(budget.get()).map_err(error)
}

#[extendr]
fn shrinkage_fit_native(
    design: List,
    y: &[f64],
    loss: List,
    penalty: List,
    options: List,
    cv: Robj,
) -> Result<List> {
    let request = model::Request::new(y, &loss, &penalty, &options, cv)?;
    if design.iter().any(|(key, _)| key == "path") {
        return request.fit_buffered(&buffered::FileDesign::open(&design)?, y);
    }
    let dims = field(&design, "dim")?;
    let [rows, cols] = dims.as_integer_slice().unwrap_or_default() else {
        return Err(error("expected a two-dimensional design"));
    };
    let rows = usize::try_from(*rows).map_err(error)?;
    let cols = usize::try_from(*cols).map_err(error)?;
    let values = field(&design, "values")?;
    let values = values
        .as_real_slice()
        .ok_or_else(|| error("expected double matrix values"))?;
    let offsets = field(&design, "offsets")?;
    if offsets.is_null() {
        if rows.checked_mul(cols) != Some(values.len()) {
            return Err(error("invalid dense matrix dimensions"));
        }
        let x = MatRef::from_column_major_slice(values, rows, cols).as_dyn();
        return request.fit(&x, y, values.len());
    }

    let indices = field(&design, "indices")?;
    let csr: bool = field(&design, "csr")?.try_into()?;
    let offsets = offsets
        .as_integer_slice()
        .ok_or_else(|| error("invalid sparse pointers"))?;
    let indices = indices
        .as_integer_slice()
        .ok_or_else(|| error("invalid sparse indices"))?;
    let (outer, inner) = if csr { (rows, cols) } else { (cols, rows) };
    if offsets.len() != outer + 1
        || offsets.first() != Some(&0)
        || offsets.last().and_then(|&v| usize::try_from(v).ok()) != Some(values.len())
        || indices.len() != values.len()
        || offsets.windows(2).any(|pair| pair[0] > pair[1])
        || indices
            .iter()
            .any(|&index| index < 0 || index as usize >= inner)
        || offsets.windows(2).any(|pair| {
            indices[pair[0] as usize..pair[1] as usize]
                .windows(2)
                .any(|indices| indices[0] >= indices[1])
        })
    {
        return Err(error("invalid compressed sparse matrix storage"));
    }

    // LazyMatrix's faer adapter requires usize indices. Borrow CSC values
    // directly and widen only the validated pointers and row indices.
    let converted;
    let (offsets, indices, values) = if csr {
        let (p, i, data) = csr_to_csc(cols, offsets, indices, values);
        converted = data;
        (p, i, converted.as_slice())
    } else {
        let widen = |x: &[i32]| x.iter().map(|&v| v as usize).collect::<Vec<_>>();
        (widen(offsets), widen(indices), values)
    };
    let symbolic = SymbolicSparseColMatRef::new_checked(rows, cols, &offsets, None, &indices);
    let x = SparseColMatRef::new(symbolic, values);
    request.fit(&x, y, values.len())
}

/// Scatter validated R slots directly into CSC, visiting rows in sorted order.
fn csr_to_csc(
    cols: usize,
    pointers: &[i32],
    columns: &[i32],
    values: &[f64],
) -> (Vec<usize>, Vec<usize>, Vec<f64>) {
    let mut offsets = vec![0; cols + 1];
    for &col in columns {
        offsets[col as usize + 1] += 1;
    }
    for j in 0..cols {
        offsets[j + 1] += offsets[j];
    }
    let mut indices = vec![0; values.len()];
    let mut data = vec![0.0; values.len()];
    for (row, range) in pointers.windows(2).enumerate() {
        for k in range[0] as usize..range[1] as usize {
            let next = &mut offsets[columns[k] as usize];
            indices[*next] = row;
            data[*next] = values[k];
            *next += 1;
        }
    }
    // The insertion cursors now point to column ends. Restore starts.
    offsets.rotate_right(1);
    offsets[0] = 0;
    (offsets, indices, data)
}

#[extendr]
fn shrinkage_predict_file_native(design: List, coefficients: &[f64]) -> Result<Vec<f64>> {
    buffered::FileDesign::open(&design)?.predict(coefficients)
}

extendr_module! {
    mod shrinkage;
    fn shrinkage_thread_budget_native;
    fn shrinkage_fit_native;
    fn shrinkage_predict_file_native;
}
