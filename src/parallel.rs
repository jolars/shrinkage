//! Scoped and reusable Rayon pools for matrix operations and cross-validation.

mod budget;
mod cache;

pub use budget::thread_budget;
pub use cache::clear_thread_pool;

use std::num::NonZeroUsize;

use lazymatrix::{
    ColumnNormalization, ColumnNormalizationStats, ColumnStats, DotSlice, ElemDivAssign,
    Execution as MatrixExecution, MatTransposeVecInto, MatVecInto, MatrixErrorType, MatrixShape,
    MatrixWrite, QuantileRange, RawColumns, Scalar, ScaledSubSlice, SubScalarAssign, SumEntries,
    VectorView, WeightedGramKernel, WithExecution,
};
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

use crate::{FitError, ParallelPathOptions, RowSubset};

/// Worker pool shared by the phases of one fit.
pub struct Execution<'a> {
    pool: Option<&'a ThreadPool>,
    parallel_products: bool,
    path_options: Option<ParallelPathOptions>,
}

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
        Self::with_path_pool(requested, stored_values, columns, folds, 0, fit)
    }

    /// Set up a worker pool for a Gaussian lasso path, optionally within CV.
    ///
    /// Pass the number of requested path points. A zero count selects the
    /// ordinary fit or fold budget. Eligible long paths can use workers beyond
    /// the feature or fold count.
    ///
    /// # Errors
    /// Returns an error if Rayon cannot start the requested workers.
    pub fn with_path_pool<T>(
        requested: Option<NonZeroUsize>,
        stored_values: usize,
        columns: usize,
        folds: Option<usize>,
        points: usize,
        fit: impl FnOnce(&Execution<'_>) -> T,
    ) -> Result<T, ThreadPoolBuildError> {
        Self::run(requested, stored_values, columns, folds, points, false, fit)
    }

    /// Like [Self::with_path_pool], but reuse one pool per calling thread.
    /// A different effective worker count replaces the idle pool. Inline
    /// calls leave it untouched. Use [clear_thread_pool] to release it.
    ///
    /// # Errors
    /// Returns an error if Rayon cannot start the requested workers.
    pub fn with_reused_path_pool<T>(
        requested: Option<NonZeroUsize>,
        stored_values: usize,
        columns: usize,
        folds: Option<usize>,
        points: usize,
        fit: impl FnOnce(&Execution<'_>) -> T,
    ) -> Result<T, ThreadPoolBuildError> {
        Self::run(requested, stored_values, columns, folds, points, true, fit)
    }

    fn run<T>(
        requested: Option<NonZeroUsize>,
        stored_values: usize,
        columns: usize,
        folds: Option<usize>,
        points: usize,
        reuse: bool,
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
        let tasks = folds.unwrap_or(if stored_values < 256 * 1024 {
            1
        } else {
            columns
        });
        // The interval benchmark confirms a gain below the matrix-only cutoff
        // for longer paths. Keep sequential warm starts for smaller workloads.
        let path_options = (points >= 64 && stored_values >= 128 * 1024 && threads > 1)
            .then(ParallelPathOptions::new);
        let tasks = if path_options.is_some() {
            folds.unwrap_or(1).saturating_add(points.div_ceil(8))
        } else {
            tasks
        };
        let threads = threads.min(tasks);
        if threads <= 1 {
            return Ok(fit(&Execution {
                pool: None,
                parallel_products: false,
                path_options: None,
            }));
        }
        let run = |pool: &ThreadPool| {
            fit(&Execution {
                pool: Some(pool),
                parallel_products: folds.is_none() && path_options.is_none(),
                path_options,
            })
        };
        if reuse {
            cache::with_pool(threads, run)
        } else {
            ThreadPoolBuilder::new()
                .num_threads(threads)
                .build_scoped(|worker| worker.run(), run)
        }
    }

    /// Whether there are workers available for parallel fitting.
    pub fn is_parallel(&self) -> bool {
        self.pool.is_some()
    }

    /// Interval options when the path qualifies for parallel scheduling.
    pub fn path_options(&self) -> Option<&ParallelPathOptions> {
        self.path_options.as_ref()
    }

    /// Run native work inside this fit's Rayon pool or inline for serial work.
    pub fn install<T: Send>(&self, work: impl FnOnce() -> T + Send) -> T {
        match self.pool {
            Some(pool) => pool.install(work),
            None => work(),
        }
    }

    /// Run combined normalization statistics in this pool. Eligible matrix-vector
    /// products also use the pool within [Self::install] for fits and paths
    /// outside cross-validation.
    pub fn matrix<M>(&self, matrix: M) -> ParallelMatrix<'_, M> {
        ParallelMatrix {
            matrix: WithExecution::new(matrix, MatrixExecution::serial()),
            pool: self.pool,
            product_pool: self.pool.filter(|_| self.parallel_products),
        }
    }
}

/// A matrix with scoped normalization statistics and matrix-vector products.
/// Fold subsets run matrix operations serially.
pub struct ParallelMatrix<'a, M> {
    matrix: WithExecution<M>,
    pool: Option<&'a ThreadPool>,
    product_pool: Option<&'a ThreadPool>,
}

impl<M> ParallelMatrix<'_, M> {
    fn parallel_products(&self) -> bool {
        self.product_pool
            .is_some_and(|pool| pool.current_thread_index().is_some())
    }

    fn product_matrix(&self) -> WithExecution<&M> {
        let execution = if self.parallel_products() {
            MatrixExecution::default()
        } else {
            MatrixExecution::serial()
        };
        WithExecution::new(self.matrix.as_inner(), execution)
    }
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

    fn shared_columns<'a>(&'a self) -> Option<impl RawColumns<f64> + Sync + 'a>
    where
        f64: Send + Sync + 'a,
    {
        if self.parallel_products() {
            self.matrix.as_inner().shared_columns()
        } else {
            None
        }
    }
}

macro_rules! column_stats {
    ($($method:ident($($arg:ident: $arg_type:ty),*)),* $(,)?) => {
        $(fn $method(&self, $($arg: $arg_type),*) -> Result<Vec<f64>, Self::Error> {
            self.matrix.$method($($arg),*)
        })*
    };
}

impl<M: ColumnStats<f64> + Sync> ColumnStats<f64> for ParallelMatrix<'_, M>
where
    M::Error: Send,
{
    fn normalization_stats(
        &self,
        spec: ColumnNormalization,
    ) -> Result<ColumnNormalizationStats<f64>, Self::Error> {
        self.normalization_stats_with_execution(spec, &MatrixExecution::default())
    }

    fn normalization_stats_with_execution(
        &self,
        spec: ColumnNormalization,
        execution: &MatrixExecution,
    ) -> Result<ColumnNormalizationStats<f64>, Self::Error> {
        match self.pool {
            Some(pool) if !execution.is_serial() => pool.install(|| {
                self.matrix
                    .as_inner()
                    .normalization_stats_with_execution(spec, execution)
            }),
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

impl<'a, M: RowSubset + Sync> RowSubset for ParallelMatrix<'a, M>
where
    M::Subset: Sync,
    M::Error: Send,
{
    type Subset = ParallelMatrix<'a, M::Subset>;

    fn select_rows(&self, rows: &[usize]) -> Result<Self::Subset, FitError<Self::Error>> {
        Ok(ParallelMatrix {
            matrix: WithExecution::new(
                self.matrix.as_inner().select_rows(rows)?,
                MatrixExecution::serial(),
            ),
            pool: None,
            product_pool: None,
        })
    }
}

impl<M: MatVecInto<X, Y>, X, Y> MatVecInto<X, Y> for ParallelMatrix<'_, M> {
    fn matvec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.product_matrix().matvec_into(x, out)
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
        self.product_matrix()
            .matvec_normalized_into(x, centers, scales, out)
    }
}

impl<M: MatTransposeVecInto<X, Y>, X, Y> MatTransposeVecInto<X, Y> for ParallelMatrix<'_, M> {
    fn mat_transpose_vec_into(&self, x: &X, out: &mut Y) -> Result<(), Self::Error> {
        self.product_matrix().mat_transpose_vec_into(x, out)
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
        self.product_matrix()
            .mat_transpose_vec_normalized_into(x, centers, scales, out)
    }
}

impl<M: WeightedGramKernel<f64>> WeightedGramKernel<f64> for ParallelMatrix<'_, M> {
    fn weighted_gram_normalized_into<W, O>(
        &self,
        weights: &W,
        centers: Option<&[f64]>,
        scales: Option<&[f64]>,
        out: &mut O,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<f64> + ?Sized,
        O: MatrixWrite<f64> + ?Sized,
    {
        self.product_matrix()
            .weighted_gram_normalized_into(weights, centers, scales, out)
    }

    fn weighted_gram_normalized_with_execution<W, O>(
        &self,
        weights: &W,
        centers: Option<&[f64]>,
        scales: Option<&[f64]>,
        out: &mut O,
        execution: &MatrixExecution,
    ) -> Result<(), Self::Error>
    where
        W: VectorView<f64> + ?Sized,
        O: MatrixWrite<f64> + ?Sized,
    {
        self.product_matrix()
            .weighted_gram_normalized_with_execution(weights, centers, scales, out, execution)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_fits_leave_the_outer_pool_available() {
        let outer = cache::with_pool(2, |pool| {
            let ids = pool.broadcast(|_| std::thread::current().id());
            cache::with_pool(2, |nested| {
                assert!(
                    nested
                        .broadcast(|_| std::thread::current().id())
                        .iter()
                        .all(|id| !ids.contains(id))
                );
            })
            .unwrap();
            ids
        })
        .unwrap();
        cache::with_pool(2, |pool| {
            assert_eq!(outer, pool.broadcast(|_| std::thread::current().id()));
        })
        .unwrap();
        clear_thread_pool();
    }

    #[test]
    fn repeated_fits_reuse_workers_by_effective_budget() {
        let workers = |threads, folds| {
            Execution::with_reused_path_pool(
                NonZeroUsize::new(threads),
                256 * 1024,
                8,
                folds,
                0,
                |execution| {
                    execution
                        .pool
                        .map(|pool| pool.broadcast(|_| std::thread::current().id()))
                        .unwrap_or_default()
                },
            )
            .unwrap()
        };
        let first = workers(2, None);
        assert_eq!(first.len(), 2);
        assert!(workers(1, None).is_empty());
        assert_eq!(first, workers(4, Some(2)));
        assert_eq!(workers(3, None).len(), 3);
        let second = workers(2, None);
        assert_ne!(first, second);
        clear_thread_pool();
        assert_ne!(second, workers(2, None));
    }

    #[cfg(feature = "faer_v0_24")]
    #[test]
    fn shared_columns_follow_the_matrix_product_policy() {
        let x = faer::Mat::<f64>::zeros(2048, 128);
        for (points, folds, parallel) in [
            (0, None, true),
            (8, None, true),
            (64, None, false),
            (0, Some(2), false),
        ] {
            Execution::with_path_pool(
                NonZeroUsize::new(2),
                x.nrows() * x.ncols(),
                x.ncols(),
                folds,
                points,
                |execution| {
                    let matrix = execution.matrix(&x);
                    assert!(matrix.shared_columns().is_none());
                    execution.install(|| {
                        assert_eq!(matrix.shared_columns().is_some(), parallel);
                        let serial =
                            execution.matrix(WithExecution::new(&x, MatrixExecution::serial()));
                        assert!(serial.shared_columns().is_none());
                        let subset = matrix.select_rows(&[0, 1]).unwrap();
                        assert!(subset.shared_columns().is_none());
                    });
                },
            )
            .unwrap();
        }
    }

    #[test]
    fn long_paths_budget_workers_independently_of_matrix_kernels() {
        for (points, entries, folds, workers, intervals) in [
            (64, 128 * 1024, None, 4, true),
            (64, 128 * 1024, Some(2), 4, true),
            (63, 128 * 1024, Some(2), 2, false),
            (64, 128 * 1024 - 1, None, 1, false),
        ] {
            Execution::with_path_pool(
                NonZeroUsize::new(4),
                entries,
                256,
                folds,
                points,
                |execution| {
                    assert_eq!(
                        execution.pool.map_or(1, ThreadPool::current_num_threads),
                        workers
                    );
                    assert_eq!(execution.path_options().is_some(), intervals);
                    assert!(!execution.parallel_products);
                },
            )
            .unwrap();
        }
    }

    #[test]
    fn matrix_products_use_the_fit_pool_only_for_large_non_cv_designs() {
        for (threads, entries, folds, parallel) in [
            (2, 256 * 1024, None, true),
            (1, 256 * 1024, None, false),
            (2, 256 * 1024 - 1, None, false),
            (2, 256 * 1024, Some(3), false),
        ] {
            Execution::with_pool(NonZeroUsize::new(threads), entries, 8, folds, |execution| {
                let matrix = execution.matrix(());
                assert!(matrix.product_matrix().execution().is_serial());
                execution.install(|| {
                    assert_eq!(matrix.product_matrix().execution().is_serial(), !parallel);
                });
            })
            .unwrap();
        }
    }
}
