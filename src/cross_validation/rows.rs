use lazymatrix::{ColumnNormalizationParams, ColumnStats, MatrixWrite, RawColumns};

use crate::FitError;

// On narrow designs, packing panels costs more than the native multiply saves.
pub(crate) const MIN_GRAM_COLUMNS: usize = 32;

/// Select raw observations before fitting training-fold preprocessing.
///
/// Selected designs retain column order and use the same backend error type.
/// Implementations must neither estimate nor apply normalization. The built-in
/// dense and CSC integrations copy only selected entries into owned storage,
/// then delegate statistics and products to LazyMatrix's backend integrations.
/// Custom backends can supply their own raw selection implementation.
pub trait RowSubset: RawColumns<f64> + ColumnStats<f64> {
    /// Selected raw design used by the fold's ordinary path solver.
    type Subset: RawColumns<f64> + ColumnStats<f64, Error = Self::Error>;

    /// Select strictly increasing original row indices without changing columns.
    ///
    /// # Errors
    /// Reject repeated, unsorted, or out-of-bounds indices and backend failures.
    fn select_rows(&self, rows: &[usize]) -> Result<Self::Subset, FitError<Self::Error>>;

    /// Optionally write the normalized training cross-products divided by
    /// the training row count. Return false to use column products instead.
    /// Fold kernels run serially so the outer CV loop owns the worker budget.
    #[doc(hidden)]
    fn fold_gram(
        _training: &Self::Subset,
        _normalization: &ColumnNormalizationParams,
        _output: &mut impl MatrixWrite<f64>,
    ) -> bool {
        false
    }

    /// Optional counterpart of `fold_gram` for the original design, which
    /// may be a borrowed view even when its training subsets are owned.
    #[doc(hidden)]
    fn refit_gram(
        &self,
        _normalization: &ColumnNormalizationParams,
        _output: &mut impl MatrixWrite<f64>,
    ) -> bool {
        false
    }
}

impl<M: RowSubset + ?Sized> RowSubset for &M {
    type Subset = M::Subset;
    fn select_rows(&self, rows: &[usize]) -> Result<Self::Subset, FitError<Self::Error>> {
        (**self).select_rows(rows)
    }

    fn fold_gram(
        training: &Self::Subset,
        normalization: &ColumnNormalizationParams,
        output: &mut impl MatrixWrite<f64>,
    ) -> bool {
        M::fold_gram(training, normalization, output)
    }

    fn refit_gram(
        &self,
        normalization: &ColumnNormalizationParams,
        output: &mut impl MatrixWrite<f64>,
    ) -> bool {
        (**self).refit_gram(normalization, output)
    }
}

#[cfg(feature = "faer_v0_24")]
fn validate(rows: &[usize], nrows: usize) -> Result<(), FitError> {
    if rows.last().is_some_and(|&row| row >= nrows)
        || rows.windows(2).any(|pair| pair[0] >= pair[1])
    {
        return Err(crate::error::invalid(
            "selected rows must be strictly increasing and in bounds",
        ));
    }
    Ok(())
}

#[cfg(feature = "faer_v0_24")]
macro_rules! dense_cv_gram {
    () => {
        fn fold_gram(
            training: &Self::Subset,
            normalization: &ColumnNormalizationParams,
            output: &mut impl MatrixWrite<f64>,
        ) -> bool {
            training.refit_gram(normalization, output)
        }

        fn refit_gram(
            &self,
            normalization: &ColumnNormalizationParams,
            output: &mut impl MatrixWrite<f64>,
        ) -> bool {
            crate::solver::gram::native_gram(
                &normalization.view().apply(self),
                output,
                &lazymatrix::Execution::serial(),
            )
        }
    };
}

#[cfg(feature = "faer_v0_24")]
impl RowSubset for faer::Mat<f64> {
    type Subset = Self;
    fn select_rows(&self, rows: &[usize]) -> Result<Self, FitError> {
        self.as_ref().select_rows(rows)
    }

    dense_cv_gram!();
}

#[cfg(feature = "faer_v0_24")]
impl RowSubset for faer::MatRef<'_, f64> {
    type Subset = faer::Mat<f64>;
    fn select_rows(&self, rows: &[usize]) -> Result<Self::Subset, FitError> {
        validate(rows, self.nrows())?;
        Ok(faer::Mat::from_fn(rows.len(), self.ncols(), |i, j| {
            self[(rows[i], j)]
        }))
    }

    dense_cv_gram!();
}

#[cfg(feature = "faer_v0_24")]
impl RowSubset for faer::sparse::SparseColMat<usize, f64> {
    type Subset = Self;
    fn select_rows(&self, rows: &[usize]) -> Result<Self, FitError> {
        self.as_ref().select_rows(rows)
    }
}

#[cfg(feature = "faer_v0_24")]
impl RowSubset for faer::sparse::SparseColMatRef<'_, usize, f64> {
    type Subset = faer::sparse::SparseColMat<usize, f64>;
    fn select_rows(&self, rows: &[usize]) -> Result<Self::Subset, FitError> {
        use faer::sparse::{SparseColMat, Triplet};
        use lazymatrix::RawColumn;

        validate(rows, self.nrows())?;
        let selected = lazymatrix::IndexedRows::new(self, rows);
        let mut triplets = Vec::new();
        for j in 0..self.ncols() {
            selected.raw_column(j).for_each_stored(|row, value| {
                triplets.push(Triplet::new(row, j, value));
            });
        }
        SparseColMat::try_new_from_triplets(rows.len(), self.ncols(), &triplets).map_err(|error| {
            crate::error::invalid(format!("selecting sparse rows failed: {error:?}"))
        })
    }
}
