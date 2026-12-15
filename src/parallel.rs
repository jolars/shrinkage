//! Scoped Rayon execution and parallel column statistics for supported designs.

use std::num::NonZeroUsize;

use lazymatrix::{
    ColumnNormalization, ColumnNormalizationStats, ColumnStats, DotSlice, ElemDivAssign,
    MatTransposeVecInto, MatVecInto, MatrixErrorType, MatrixShape, ParallelColumnStats,
    QuantileRange, RawColumns, Scalar, ScaledSubSlice, SubScalarAssign, SumEntries,
};
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

use crate::{FitError, RowSubset};

/// Worker pool shared by the phases of one fit.
pub struct Execution<'a>(Option<&'a ThreadPool>);

impl Execution<'_> {
    /// Set up a pool for the design and operation. A single worker runs inline.
    ///
    /// The automatic budget uses up to eight available CPUs. CV limits the
    /// worker count to the number of folds. For a fit or path, count every
    /// value in dense storage and only stored values in sparse storage.
    /// Small designs run inline and larger ones use at most one worker per feature.
    ///
    /// # Errors
    /// Returns an error if Rayon cannot start the requested workers.
    pub fn with_pool<T>(
        requested: Option<NonZeroUsize>,
        stored_values: usize,
        columns: usize,
        folds: Option<usize>,
        fit: impl FnOnce(&Execution<'_>) -> T,
    ) -> Result<T, ThreadPoolBuildError> {
        let threads = requested.map_or_else(
            || {
                std::thread::available_parallelism()
                    .map_or(1, NonZeroUsize::get)
                    .min(8)
            },
            NonZeroUsize::get,
        );
        let tasks = folds.unwrap_or_else(|| {
            if stored_values < 256 * 1024 {
                1
            } else {
                columns
            }
        });
        let threads = threads.min(tasks);
        if threads <= 1 {
            return Ok(fit(&Execution(None)));
        }
        ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_scoped(|worker| worker.run(), |pool| fit(&Execution(Some(pool))))
    }

    /// Whether there are workers available for parallel fitting.
    pub fn is_parallel(&self) -> bool {
        self.0.is_some()
    }

    /// Run native work inside this fit's Rayon pool or inline for serial work.
    pub fn install<T: Send>(&self, work: impl FnOnce() -> T + Send) -> T {
        match &self.0 {
            Some(pool) => pool.install(work),
            None => work(),
        }
    }

    /// Enable parallel normalization on a design while retaining its native
    /// products and column access.
    pub fn matrix<M>(&self, matrix: M) -> ParallelMatrix<'_, M> {
        ParallelMatrix {
            matrix,
            pool: self.0,
        }
    }
}

/// A matrix whose normalization statistics use an associated execution pool.
/// Training subsets use serial statistics so fold jobs take priority.
pub struct ParallelMatrix<'a, M> {
    matrix: M,
    pool: Option<&'a ThreadPool>,
}

impl<M: MatrixShape> MatrixShape for ParallelMatrix<'_, M> {
    fn nrows(&self) -> usize {
        self.matrix.nrows()
    }
    fn ncols(&self) -> usize {
        self.matrix.ncols()
    }
}

impl<M: MatrixErrorType> MatrixErrorType for ParallelMatrix<'_, M> {
    type Error = M::Error;
}

impl<M: RawColumns<f64>> RawColumns<f64> for ParallelMatrix<'_, M> {
    type Column<'a>
        = M::Column<'a>
    where
        Self: 'a;

    fn raw_column(&self, j: usize) -> Self::Column<'_> {
        self.matrix.raw_column(j)
    }
}

macro_rules! column_stats {
    ($($method:ident($($arg:ident: $arg_type:ty),*)),* $(,)?) => {
        $(fn $method(&self, $($arg: $arg_type),*) -> Result<Vec<f64>, Self::Error> {
            self.matrix.$method($($arg),*)
        })*
    };
}

impl<M: ParallelColumnStats<f64> + Sync> ColumnStats<f64> for ParallelMatrix<'_, M>
where
    M::Error: Send,
{
    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<ColumnNormalizationStats<f64>, Self::Error> {
        match self.pool {
            Some(pool) => pool.install(|| self.matrix.normalization_stats_parallel(spec)),
            _ => self.matrix.normalization_stats(spec),
        }
    }

    column_stats!(
        col_medians(),
        col_quantile_ranges(range: QuantileRange),
        col_means(),
        col_sds(df: usize),
        col_mins(),
        col_ranges(),
        col_maxabs(),
        col_l1(),
        col_l2(),
        col_l2_centered(centers: &[f64]),
        col_l1_centered(centers: &[f64]),
        col_maxabs_centered(centers: &[f64]),
    );
}

impl<'a, M: RowSubset + ParallelColumnStats<f64> + Sync> RowSubset for ParallelMatrix<'a, M>
where
    M::Subset: ParallelColumnStats<f64> + Sync,
    M::Error: Send,
{
    type Subset = ParallelMatrix<'a, M::Subset>;

    fn select_rows(&self, rows: &[usize]) -> Result<Self::Subset, FitError<Self::Error>> {
        Ok(ParallelMatrix {
            matrix: self.matrix.select_rows(rows)?,
            pool: None,
        })
    }
}

impl<M: MatVecInto<X, Y>, X, Y> MatVecInto<X, Y> for ParallelMatrix<'_, M> {
    fn matvec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.matrix.matvec_into(x, out)
    }

    fn matvec_normalized_into<F: Scalar>(
        &self,
        x: &X,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut Y,
    ) -> Result<(), Self::Error>
    where
        X: Clone + ElemDivAssign<F> + DotSlice<F>,
        Y: SubScalarAssign<F>,
    {
        self.matrix.matvec_normalized_into(x, centers, scales, out)
    }
}

impl<M: MatTransposeVecInto<X, Y>, X, Y> MatTransposeVecInto<X, Y> for ParallelMatrix<'_, M> {
    fn mat_transpose_vec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.matrix.mat_transpose_vec_into(x, out)
    }

    fn mat_transpose_vec_normalized_into<F: Scalar>(
        &self,
        x: &X,
        centers: Option<&[F]>,
        scales: Option<&[F]>,
        out: &mut Y,
    ) -> Result<(), Self::Error>
    where
        X: SumEntries<F>,
        Y: ScaledSubSlice<F> + ElemDivAssign<F>,
    {
        self.matrix
            .mat_transpose_vec_normalized_into(x, centers, scales, out)
    }
}
