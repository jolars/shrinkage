#[cfg(not(feature = "zarrs_v0_23"))]
pub(crate) use ::zarrs;
#[cfg(feature = "zarrs_v0_23")]
pub(crate) use ::zarrs_0_23 as zarrs;

use zarrs::array::{Array, ArrayError, DataType};
use zarrs::storage::WritableStorageTraits;

pub(crate) fn float64() -> DataType {
    #[cfg(feature = "zarrs_v0_23")]
    {
        zarrs::array::data_type::float64()
    }
    #[cfg(not(feature = "zarrs_v0_23"))]
    {
        DataType::Float64
    }
}

pub(crate) fn store_chunk<S: WritableStorageTraits + ?Sized + 'static>(
    array: &Array<S>,
    indices: &[u64],
    values: &[f64],
) -> Result<(), ArrayError> {
    #[cfg(feature = "zarrs_v0_23")]
    {
        array.store_chunk(indices, values)
    }
    #[cfg(not(feature = "zarrs_v0_23"))]
    {
        array.store_chunk_elements(indices, values)
    }
}
