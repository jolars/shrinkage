//! Storage preferences for language bindings.

use super::{CoordinateDescent, HybridCoordinateDescent, Irls};
use crate::Lasso;

/// Storage preference for preparing input matrices.
/// Sparse fits require CSC for access to individual features.
pub trait DesignLayout {
    /// Whether to pack strided columns when preparing this dense design.
    fn prefers_column_major(&self, _nrows: usize, _ncols: usize) -> bool {
        true
    }
}

impl DesignLayout for CoordinateDescent {}
impl DesignLayout for Lasso {}
impl DesignLayout for Irls {}
impl<V> DesignLayout for HybridCoordinateDescent<V> {}
