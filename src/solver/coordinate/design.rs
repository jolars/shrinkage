//! Coordinate sweeps load one column. Full checks can use a native matrix product.
use super::*;

#[cfg(not(feature = "experimental-block-reader"))]
pub(crate) type ColumnCache = ();

pub(crate) trait Design {
    // Only serial buffered paths guarantee that a converged predecessor
    // left its exact residual and both correlation vectors in this workspace.
    const REUSE_PATH_CORRELATIONS: bool = false;
    type Error: From<NumericalFailure>;
    type Raw<'a>: RawColumn<f64>
    where
        Self: 'a;
    type Kernel: Copy;
    fn nrows(&self) -> usize;
    fn ncols(&self) -> usize;
    fn centered(&self) -> bool;
    fn load<'a>(
        &'a self,
        j: usize,
        scratch: &'a mut Vec<f64>,
    ) -> Result<LazyColumn<Self::Raw<'a>, f64>, Self::Error>;
    #[cfg(feature = "experimental-block-reader")]
    fn load_active<'a>(
        &'a self,
        j: usize,
        _index: usize,
        scratch: &'a mut Vec<f64>,
        _cache: &'a mut ColumnCache,
    ) -> Result<LazyColumn<Self::Raw<'a>, f64>, Self::Error> {
        self.load(j, scratch)
    }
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
        _: &'a mut Vec<f64>,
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
        slots: Vec<(Option<usize>, Vec<f64>)>,
    }

    impl ColumnCache {
        pub(crate) fn new(bytes: usize, rows: usize, columns: usize) -> Self {
            let capacity = bytes / size_of::<f64>() / rows.max(1);
            Self {
                limit: capacity.min(columns.saturating_sub(1)),
                slots: Vec::new(),
            }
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

    pub(crate) struct FileColumns<'a, 'b, M: ?Sized>(
        pub(crate) &'a LazyMatrix<&'a BufferedMatrix<&'a M, f64, &'b mut [f64]>>,
    );

    impl<M: ReadBlock<f64> + ?Sized> Design for FileColumns<'_, '_, M> {
        const REUSE_PATH_CORRELATIONS: bool = true;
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
            scratch: &'a mut Vec<f64>,
        ) -> Result<LazyColumn<Self::Raw<'a>, f64>, Self::Error> {
            let matrix = self.0.data();
            if let Some(column) = matrix.reader().borrow_column(j) {
                return Ok(self.0.normalize_column(j, column));
            }
            self.read_column(j, scratch)?;
            Ok(self.0.normalize_column(j, BlockColumn::new(scratch)))
        }
        fn load_active<'a>(
            &'a self,
            j: usize,
            index: usize,
            scratch: &'a mut Vec<f64>,
            cache: &'a mut ColumnCache,
        ) -> Result<LazyColumn<Self::Raw<'a>, f64>, Self::Error> {
            if index >= cache.limit {
                return self.load(j, scratch);
            }
            if let Some(column) = self.0.data().reader().borrow_column(j) {
                return Ok(self.0.normalize_column(j, column));
            }
            if index >= cache.slots.len() {
                cache.slots.resize_with(index + 1, Default::default);
            }
            let (key, values) = &mut cache.slots[index];
            if *key != Some(j) {
                *key = None;
                self.read_column(j, values)?;
                *key = Some(j);
            }
            Ok(self.0.normalize_column(j, BlockColumn::new(values)))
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
            let use_cache = !cache.slots.is_empty()
                && (matrix.block_shape()[1] == 1
                    || matches!(
                        matrix.reader().block_access(),
                        Some(lazymatrix::BlockAccess::Packed(
                            lazymatrix::BlockLayout::ColumnMajor
                        ))
                    ));
            let result = if use_cache {
                // Slots follow sweep order. A smaller or reordered working set
                // can leave multiple valid copies of the same raw column.
                let mut columns: Vec<_> = cache
                    .slots
                    .iter()
                    .filter_map(|(j, values)| j.map(|index| (index, BlockColumn::new(values))))
                    .collect();
                columns.sort_unstable_by_key(|&(j, _)| j);
                columns.dedup_by_key(|(j, _)| *j);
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
pub(crate) use buffered::{ColumnCache, FileColumns};
