//! Optional storage preparation before fitting.

use super::{CoordinateDescent, HybridCoordinateDescent, Irls};
use crate::Lasso;

/// Storage preference for explicit preparation and language bindings.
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

/// Prepare a design once for reuse across fits or path points.
///
/// Coordinate descent, hybrid coordinate descent, IRLS, and [`Lasso`] borrow
/// ndarray inputs with contiguous columns and copy other layouts into column
/// order. [`crate::ProximalGradient`] does the same unless rows outnumber features
/// and both screening and working sets are disabled. In that case it borrows
/// the original layout for full matrix products. All solvers
/// consume owned sprs matrices, reusing CSC storage and converting CSR to
/// checked CSC.
///
/// Fitting directly continues to borrow the supplied design. Use preparation
/// when repeated column access justifies a possible extra matrix allocation.
///
/// ```
/// # #[cfg(feature = "ndarray_v0_17")] {
/// use ndarray::array;
/// use shrinkage::{Lasso, PrepareDesign};
///
/// let x = array![[1., 0.], [2., 1.], [3., 0.]];
/// let model = Lasso::new(0.1);
/// let columns = model.prepare_design(&x);
/// let path = model.fit_path(&columns, &[1., 3., 4.], &[0.2, 0.1])?;
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub trait PrepareDesign<X> {
    /// Matrix or view to pass by reference to the fitting API.
    type Prepared;

    /// Arrange the design for this solver without changing its logical entries.
    fn prepare_design(&self, x: X) -> Self::Prepared;
}

#[cfg(feature = "ndarray_v0_17")]
mod dense {
    use super::*;
    use ndarray::{ArrayBase, CowArray, Data, Ix2};

    impl<'a, S: Data<Elem = f64>, T: DesignLayout> PrepareDesign<&'a ArrayBase<S, Ix2>> for T {
        type Prepared = CowArray<'a, f64, Ix2>;

        fn prepare_design(&self, x: &'a ArrayBase<S, Ix2>) -> Self::Prepared {
            if !self.prefers_column_major(x.nrows(), x.ncols())
                || x.is_empty()
                || x.nrows() == 1
                || x.strides()[0] == 1
            {
                return x.view().into();
            }
            // Standard order on the transpose makes the original columns contiguous.
            x.t()
                .as_standard_layout()
                .into_owned()
                .reversed_axes()
                .into()
        }
    }
}

#[cfg(feature = "sprs_v0_11")]
mod sparse {
    use super::*;
    use lazymatrix::SprsCsc;
    use sprs::{CsMatI, SpIndex};

    impl<I: SpIndex, P: SpIndex, T: DesignLayout> PrepareDesign<CsMatI<f64, I, P>> for T {
        type Prepared = SprsCsc<CsMatI<f64, I, P>>;

        fn prepare_design(&self, x: CsMatI<f64, I, P>) -> Self::Prepared {
            SprsCsc::try_new(x.into_csc()).expect("into_csc produces CSC storage")
        }
    }
}
