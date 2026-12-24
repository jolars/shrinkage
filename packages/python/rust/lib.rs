//! Native support for the Shrinkage Python package.

mod common;
mod input;
mod lasso;
mod model;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use shrinkage::{L1, Penalty};

#[pyfunction]
fn _core_smoke_test() -> PyResult<f64> {
    L1::new(0.5)
        .value(&[2.0, -1.0])
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

#[pymodule]
fn _shrinkage(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(_core_smoke_test, module)?)?;
    module.add_class::<input::DenseInputs>()?;
    module.add_function(wrap_pyfunction!(input::_prepare_dense_inputs, module)?)?;
    module.add_function(wrap_pyfunction!(input::_predict_memmap, module)?)?;
    module.add_function(wrap_pyfunction!(input::_predict_sparse, module)?)?;
    module.add_class::<lasso::PyLasso>()?;
    module.add_class::<lasso::PyLassoFit>()?;
    module.add_class::<model::PySolver>()?;
    module.add_class::<model::PyModelFit>()?;
    module.add_class::<model::PyModelPath>()?;
    module.add_class::<model::PyModelCrossValidation>()?;
    Ok(())
}
