//! Optional storage preparation before fitting.

use super::{CoordinateDescent, HybridCoordinateDescent, Irls, ProximalGradient};
use crate::Lasso;

/// Prepare a design once for reuse across fits or path points.
///
/// Coordinate descent, hybrid coordinate descent, IRLS, and [`Lasso`] borrow
/// ndarray inputs with contiguous columns and copy other layouts into column
/// order. They consume owned sprs matrices, reusing CSC storage and converting
/// CSR to checked CSC. [`ProximalGradient`] preserves the original layout.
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

trait ColumnSolver {}
impl ColumnSolver for CoordinateDescent {}
impl ColumnSolver for Irls {}
impl<V> ColumnSolver for HybridCoordinateDescent<V> {}
impl ColumnSolver for Lasso {}

#[cfg(feature = "ndarray_v0_17")]
mod dense {
    use super::*;
    use ndarray::{ArrayBase, CowArray, Data, Ix2};

    impl<'a, S: Data<Elem = f64>, T: ColumnSolver> PrepareDesign<&'a ArrayBase<S, Ix2>> for T {
        type Prepared = CowArray<'a, f64, Ix2>;

        fn prepare_design(&self, x: &'a ArrayBase<S, Ix2>) -> Self::Prepared {
            if x.is_empty() || x.nrows() == 1 || x.strides()[0] == 1 {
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

    impl<'a, S: Data<Elem = f64>, V> PrepareDesign<&'a ArrayBase<S, Ix2>> for ProximalGradient<V> {
        type Prepared = CowArray<'a, f64, Ix2>;

        fn prepare_design(&self, x: &'a ArrayBase<S, Ix2>) -> Self::Prepared {
            x.view().into()
        }
    }
}

#[cfg(feature = "sprs_v0_11")]
mod sparse {
    use super::*;
    use lazymatrix::SprsCsc;
    use sprs::{CsMatI, SpIndex};

    impl<I: SpIndex, P: SpIndex, T: ColumnSolver> PrepareDesign<CsMatI<f64, I, P>> for T {
        type Prepared = SprsCsc<CsMatI<f64, I, P>>;

        fn prepare_design(&self, x: CsMatI<f64, I, P>) -> Self::Prepared {
            SprsCsc::try_new(x.into_csc()).expect("into_csc produces CSC storage")
        }
    }

    impl<I: SpIndex, P: SpIndex, V> PrepareDesign<CsMatI<f64, I, P>> for ProximalGradient<V> {
        type Prepared = CsMatI<f64, I, P>;

        fn prepare_design(&self, x: CsMatI<f64, I, P>) -> Self::Prepared {
            x
        }
    }
}
