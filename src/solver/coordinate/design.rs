//! Coordinate sweeps load one column. Full checks can use a native matrix product.
use super::*;

#[cfg(not(feature = "experimental-block-reader"))]
#[derive(Default)]
pub(crate) struct ColumnCache {}

pub(crate) trait Design {
    // Only serial buffered paths guarantee that a converged predecessor
    // left its exact residual and both correlation vectors in this workspace.
    const BUFFERED_PATH: bool = false;
    type Error: From<NumericalFailure>;
    type Raw<'a>: RawColumn<f64>
    where
        Self: 'a;
    type Kernel: Copy;
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn centered(&self) -> bool;
    // Sweeps pass the sorted working set containing j. Checks pass an empty
    // slice to reuse resident features without admitting new columns.
    fn load<'a>(
        &'a self,
        j: usize,
        active: &[usize],
        cache: &'a mut ColumnCache,
    ) -> Result<LazyColumn<Self::Raw<'a>, f64>, Self::Error>;
    // LazyMatrix implements normalized transpose products for Vec. Keep
    // both workspace vectors intact to avoid copies during full checks.
    #[allow(clippy::ptr_arg)]
    fn dots(&self, x: &Vec<f64>, sum: f64, out: &mut Vec<f64>) -> Result<(), Self::Error>;
    fn paired_dots(
        &self,
        _cache: &ColumnCache,
        inputs: [(&Vec<f64>, f64); 2],
        outputs: [&mut Vec<f64>; 2],
    ) -> Result<(), Self::Error> {
        for ((x, sum), out) in inputs.into_iter().zip(outputs) {
            self.dots(x, sum, out)?;
        }
        Ok(())
    }
    fn build_gram(&self, work: &mut Workspace, intercept: bool, kernel: Option<Self::Kernel>);
}

impl<M: RawColumns<f64>> Design for LazyMatrix<M> {
    type Error = NumericalFailure;
    type Raw<'a>
        = M::Column<'a>
    where
        Self: 'a;
    type Kernel = GramKernel<M>;
    fn nrows(&self) -> usize {
        self.nrows()
    }
    fn ncols(&self) -> usize {
        self.ncols()
    }
    fn centered(&self) -> bool {
        self.normalization().centers().is_some()
    }
    fn load<'a>(
        &'a self,
        j: usize,
        _: &[usize],
        _: &'a mut ColumnCache,
    ) -> Result<LazyColumn<Self::Raw<'a>, f64>, Self::Error> {
        Ok(self.column(j))
    }
    fn dots(&self, x: &Vec<f64>, sum: f64, out: &mut Vec<f64>) -> Result<(), Self::Error> {
        column_dots(self, x, sum, out);
        Ok(())
    }
    fn build_gram(&self, work: &mut Workspace, intercept: bool, kernel: Option<Self::Kernel>) {
        work.gram = Gram::new(
            work.pending_gram.as_ref().unwrap(),
            self,
            &work.summaries,
            intercept,
            kernel,
        );
    }
}

#[cfg(feature = "experimental-block-reader")]
mod buffered {
    use super::*;
    use crate::FitError;
    use lazymatrix::{BlockColumn, BufferedMatrix, MatTransposeVecInto, MatrixShape, ReadBlock};

    // Repeated sweeps visit the same ordered working set. Cache its prefix
    // so a sweep larger than the budget cannot evict every previous entry.
    #[derive(Default)]
    pub(crate) struct ColumnCache {
        limit: usize,
        scratch: Vec<f64>,
        // A feature can move within the working set between sweeps. Index
        // by feature so it stays resident, in order for paired scans.
        columns: std::collections::BTreeMap<usize, Vec<f64>>,
        replaceable: Vec<usize>,
    }

    impl ColumnCache {
        pub(crate) fn new(bytes: usize, rows: usize, columns: usize) -> Self {
            let capacity = bytes / size_of::<f64>() / rows.max(1);
            Self {
                limit: capacity.min(columns.saturating_sub(1)),
                ..Self::default()
            }
        }

        // Grow only as far as the largest sweep prefix. Recycle a column
        // outside this prefix on a miss, keeping other columns for checks.
        fn buffer_for(&mut self, prefix: &[usize], rows: usize) -> Vec<f64> {
            if self.columns.len() < prefix.len() {
                // Growing an empty Vec with resize can reserve four doubles
                // even when the budget only accounts for one or two.
                return Vec::with_capacity(rows);
            }
            if self.replaceable.is_empty() {
                self.replaceable.extend(
                    self.columns
                        .keys()
                        .copied()
                        .filter(|j| prefix.binary_search(j).is_err()),
                );
            }
            // One prefix member is missing, so at least one key is outside.
            let victim = self.replaceable.pop().unwrap();
            self.columns.remove(&victim).unwrap()
        }

        pub(crate) fn begin_sweep(&mut self) {
            self.replaceable.clear();
        }
    }

    impl<M: ReadBlock<f64> + ?Sized> FileColumns<'_, '_, M> {
        fn read_column(&self, j: usize, scratch: &mut Vec<f64>) -> Result<(), FitError<M::Error>> {
            let matrix = self.0.data();
            scratch.resize(self.nrows(), 0.);
            let [height, width] = matrix.block_shape();
            // The column is contiguous in either layout. Keep individual reads
            // within the block budget even for columns longer than the buffer.
            for (k, chunk) in scratch.chunks_mut(height * width).enumerate() {
                let first = k * height * width;
                let len = chunk.len();
                let block = matrix
                    .reader()
                    .read_block(first..first + len, j..j + 1, chunk)
                    .map_err(|source| FitError::Backend {
                        operation: "reading a coordinate column",
                        source,
                    })?;
                assert_eq!(
                    (block.nrows(), block.ncols()),
                    (len, 1),
                    "invalid block shape"
                );
            }
            Ok(())
        }
    }

    #[test]
    fn short_cached_columns_respect_the_payload_budget() {
        let mut cache = ColumnCache::new(16, 2, 3);
        let mut column = cache.buffer_for(&[0], 2);
        column.resize(2, 0.);
        assert_eq!(column.capacity(), 2);
    }

    // Amortize scheduling and block allocation over at least 512 KiB of doubles per worker.
    const MIN_PAIR_ENTRIES: usize = 65_536;

    // Only the parallel CV entry point requires a Sync reader and Send errors.
    pub(crate) type PairScan<M> = fn(
        &FileColumns<'_, '_, M>,
        &ColumnCache,
        [&[f64]; 2],
        [&mut [f64]; 2],
    ) -> Result<(), <M as lazymatrix::MatrixErrorType>::Error>;

    pub(crate) struct FileColumns<'a, 'b, M: ReadBlock<f64> + ?Sized>(
        pub(crate) &'a LazyMatrix<&'a BufferedMatrix<&'a M, f64, &'b mut [f64]>>,
        pub(crate) Option<PairScan<M>>,
    );

    #[cfg(feature = "parallel")]
    impl<M: ReadBlock<f64> + Sync + ?Sized> FileColumns<'_, '_, M>
    where
        M::Error: Send,
    {
        pub(crate) fn parallel_pairs(
            &self,
            cache: &ColumnCache,
            inputs: [&[f64]; 2],
            [u, v]: [&mut [f64]; 2],
        ) -> Result<(), M::Error> {
            use rayon::prelude::*;
            let reader = *self.0.data().reader();
            let shape = self.0.data().block_shape();
            let params = self.0.normalization();
            let workers = rayon::current_num_threads()
                .min(self.nrows().saturating_mul(u.len()) / MIN_PAIR_ENTRIES);
            let width = u.len().div_ceil(workers);
            // Each worker owns a block. Keep row order and report failures
            // in column order even if a later range finishes first.
            let results = u
                .par_chunks_mut(width)
                .zip(v.par_chunks_mut(width))
                .enumerate()
                .map(|(k, (a, b))| {
                    let start = k * width;
                    let range = start..start + a.len();
                    let matrix = BufferedMatrix::new(reader, shape);
                    if cache.columns.is_empty() {
                        let columns = range
                            .clone()
                            .map_while(|j| reader.borrow_column(j).map(|c| (j, c)));
                        matrix.mat_transpose_vec_pair_range(params, range, inputs, [a, b], columns)
                    } else {
                        let columns = cache
                            .columns
                            .range(range.clone())
                            .map(|(&j, values)| (j, BlockColumn::new(values)));
                        matrix.mat_transpose_vec_pair_range(params, range, inputs, [a, b], columns)
                    }
                })
                .collect::<Vec<_>>();
            results.into_iter().collect()
        }
    }

    impl<M: ReadBlock<f64> + ?Sized> Design for FileColumns<'_, '_, M> {
        const BUFFERED_PATH: bool = true;
        type Error = FitError<M::Error>;
        type Raw<'a>
            = BlockColumn<'a, f64>
        where
            Self: 'a;
        type Kernel = ();
        fn nrows(&self) -> usize {
            self.0.nrows()
        }
        fn ncols(&self) -> usize {
            self.0.ncols()
        }
        fn centered(&self) -> bool {
            self.0.normalization().centers().is_some()
        }
        fn load<'a>(
            &'a self,
            j: usize,
            active: &[usize],
            cache: &'a mut ColumnCache,
        ) -> Result<LazyColumn<Self::Raw<'a>, f64>, Self::Error> {
            if let Some(column) = self.0.data().reader().borrow_column(j) {
                return Ok(self.0.normalize_column(j, column));
            }
            let prefix = &active[..cache.limit.min(active.len())];
            if prefix.last().is_some_and(|&last| j <= last) && !cache.columns.contains_key(&j) {
                let mut values = cache.buffer_for(prefix, self.nrows());
                self.read_column(j, &mut values)?;
                cache.columns.insert(j, values);
            }
            let values = if let Some(values) = cache.columns.get(&j) {
                values
            } else {
                self.read_column(j, &mut cache.scratch)?;
                &cache.scratch
            };
            let mut column = BlockColumn::new(values);
            // Fetch only resident data. For small working sets the hints
            // cost more than they save on the following residual dot.
            if cfg!(target_arch = "x86_64")
                && active
                    .len()
                    .min(cache.columns.len())
                    .saturating_mul(std::mem::size_of_val(values.as_slice()))
                    >= 16 * 1024 * 1024
            {
                if let Some(next) = active
                    .binary_search(&j)
                    .ok()
                    .and_then(|i| active.get(i + 1))
                    .and_then(|k| cache.columns.get(k))
                {
                    column = column.with_update_prefetch(next);
                }
            }
            Ok(self.0.normalize_column(j, column))
        }
        fn dots(&self, x: &Vec<f64>, _: f64, out: &mut Vec<f64>) -> Result<(), Self::Error> {
            self.0
                .mat_transpose_vec_into(x, out)
                .map_err(|source| FitError::Backend {
                    operation: "computing buffered column correlations",
                    source,
                })
        }
        fn paired_dots(
            &self,
            cache: &ColumnCache,
            [(x, _), (y, _)]: [(&Vec<f64>, f64); 2],
            [u, v]: [&mut Vec<f64>; 2],
        ) -> Result<(), Self::Error> {
            let matrix = self.0.data();
            let params = self.0.normalization();
            // Splitting wide row-major or chunked blocks could multiply reads.
            let column_access = matrix.block_shape()[1] == 1
                || matches!(
                    matrix.reader().block_access(),
                    Some(lazymatrix::BlockAccess::Packed(
                        lazymatrix::BlockLayout::ColumnMajor
                    ))
                );
            let result = if let Some(scan) = self.1.filter(|_| {
                column_access
                    && self.ncols() > 1
                    && self.nrows().saturating_mul(self.ncols()) >= 2 * MIN_PAIR_ENTRIES
            }) {
                scan(self, cache, [x, y], [u, v])
            } else if column_access && !cache.columns.is_empty() {
                let columns = cache
                    .columns
                    .iter()
                    .map(|(&j, values)| (j, BlockColumn::new(values)));
                matrix.mat_transpose_vec_pair_with_columns(params, [x, y], [u, v], columns)
            } else {
                matrix.mat_transpose_vec_pair_into(params, [x, y], [u, v])
            };
            result.map_err(|source| FitError::Backend {
                operation: "computing buffered column correlations",
                source,
            })
        }
        fn build_gram(&self, _: &mut Workspace, _: bool, _: Option<()>) {
            unreachable!("buffered fits always use residual updates")
        }
    }
}
#[cfg(feature = "experimental-block-reader")]
pub(crate) use buffered::{ColumnCache, FileColumns, PairScan};
