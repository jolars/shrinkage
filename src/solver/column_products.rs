use lazymatrix::{LazyMatrix, RawColumns};

/// Compute independent normalized dots with the same reduction on every worker.
/// The caller checks arithmetic and reduces the results in feature order.
pub(super) fn column_dots<M: RawColumns<f64>>(
    matrix: &LazyMatrix<M>,
    input: &[f64],
    input_sum: f64,
    output: &mut [f64],
) {
    debug_assert_eq!(output.len(), matrix.ncols());
    #[cfg(feature = "parallel")]
    {
        const MIN_ENTRIES: usize = 256 * 1024;
        let large = output.len() > 1 && input.len().saturating_mul(output.len()) >= MIN_ENTRIES;
        if let Some(data) = large.then(|| matrix.data().shared_columns()).flatten() {
            use lazymatrix::{MatrixShape, RawColumn};
            use rayon::prelude::*;

            let workers = rayon::current_num_threads().min(output.len());
            if workers > 1
                && (0..output.len())
                    .map(|j| data.raw_column(j).stored_len())
                    .fold(0usize, usize::saturating_add)
                    >= MIN_ENTRIES
            {
                // Shared views can omit the input matrix's execution wrapper.
                let data = data.with_execution(matrix.execution_policy());
                let shared = matrix.normalization().view().apply(data);
                let chunk = output.len().div_ceil(workers.saturating_mul(4));
                output
                    .par_iter_mut()
                    .with_min_len(chunk)
                    .enumerate()
                    .for_each(|(j, value)| {
                        *value = shared.column(j).dot_with_sum(input, input_sum);
                    });
                return;
            }
        }
    }

    for (j, value) in output.iter_mut().enumerate() {
        *value = matrix.column(j).dot_with_sum(input, input_sum);
    }
}

#[cfg(all(test, feature = "parallel", feature = "faer_v0_24"))]
mod tests {
    #[test]
    fn full_column_dots_match_the_serial_column_reductions() {
        use lazymatrix::LazyMatrix;

        let x = faer::Mat::from_fn(4096, 128, |i, j| ((i * (j + 1)) % 19) as f64);
        let matrix = LazyMatrix::from_column_parts(&x, Some(vec![2.0; 128]), Some(vec![3.0; 128]));
        let input: Vec<f64> = (0..4096).map(|i| (i % 7) as f64 - 2.0).collect();
        let sum = input.iter().sum();
        let reference: Vec<_> = (0..128)
            .map(|j| matrix.column(j).dot_with_sum(&input, sum))
            .collect();
        let mut output = vec![f64::NAN; 128];
        rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap()
            .install(|| super::column_dots(&matrix, &input, sum, &mut output));
        assert_eq!(output, reference);
    }
}
