//! Contiguous residual correlations and updates.

use lazymatrix::{LazyColumn, RawColumn};
use pulp::{Arch, Simd, WithSimd};
use std::sync::LazyLock;

static ARCH: LazyLock<Arch> = LazyLock::new(Arch::new);

pub(super) fn column_dot<C: RawColumn<f64>>(
    column: &LazyColumn<C, f64>,
    input: &[f64],
    sum: f64,
) -> f64 {
    if column.center() == 0.0 && input.len() >= 32 {
        if let Some(values) = column.raw().dense_values() {
            let result = dot(values, input) / column.scale();
            if result.is_finite() {
                return result;
            }
        }
    }
    column.dot_with_sum(input, sum)
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    debug_assert_eq!(left.len(), right.len());
    ARCH.dispatch(Dot { left, right })
}

struct Dot<'a> {
    left: &'a [f64],
    right: &'a [f64],
}

impl WithSimd for Dot<'_> {
    type Output = f64;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> f64 {
        let (left, left_tail) = S::as_simd_f64s(self.left);
        let (right, right_tail) = S::as_simd_f64s(self.right);
        let mut sums = [simd.splat_f64s(0.0); 4];
        let mut left = left.chunks_exact(sums.len());
        let mut right = right.chunks_exact(sums.len());
        for (left, right) in left.by_ref().zip(right.by_ref()) {
            for ((sum, &x), &y) in sums.iter_mut().zip(left).zip(right) {
                *sum = simd.mul_add_e_f64s(x, y, *sum);
            }
        }
        for (&x, &y) in left.remainder().iter().zip(right.remainder()) {
            sums[0] = simd.mul_add_e_f64s(x, y, sums[0]);
        }
        let sum = simd.reduce_sum_f64s(simd.add_f64s(
            simd.add_f64s(sums[0], sums[1]),
            simd.add_f64s(sums[2], sums[3]),
        ));
        left_tail
            .iter()
            .zip(right_tail)
            .fold(sum, |sum, (&x, &y)| sum + x * y)
    }
}

pub(super) fn subtract_scaled(residual: &mut [f64], column: &[f64], multiplier: f64) -> bool {
    debug_assert_eq!(residual.len(), column.len());
    if residual.len() < 32 {
        return subtract_scalar(residual, column, multiplier);
    }
    ARCH.dispatch(SubtractScaled {
        residual,
        column,
        multiplier,
    })
}

fn subtract_scalar(residual: &mut [f64], column: &[f64], multiplier: f64) -> bool {
    let mut finite = true;
    for (residual, &value) in residual.iter_mut().zip(column) {
        *residual -= multiplier * value;
        finite &= residual.is_finite();
    }
    finite
}

struct SubtractScaled<'a> {
    residual: &'a mut [f64],
    column: &'a [f64],
    multiplier: f64,
}

impl WithSimd for SubtractScaled<'_> {
    type Output = bool;

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> bool {
        let (residual, tail) = S::as_mut_simd_f64s(self.residual);
        let (column, column_tail) = S::as_simd_f64s(self.column);
        let multiplier = simd.splat_f64s(self.multiplier);
        let infinity = simd.splat_f64s(f64::INFINITY);
        let zero = simd.splat_f64s(0.0);
        let mut finite = simd.less_than_f64s(zero, infinity);
        for (residual, &value) in residual.iter_mut().zip(column) {
            *residual = simd.sub_f64s(*residual, simd.mul_f64s(multiplier, value));
            finite = simd.and_m64s(
                finite,
                simd.less_than_f64s(simd.abs_f64s(*residual), infinity),
            );
        }
        let all_lanes = simd.reduce_min_f64s(simd.select_f64s(finite, simd.splat_f64s(1.0), zero));
        subtract_scalar(tail, column_tail, self.multiplier) && all_lanes == 1.0
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn dense_dot_includes_the_vector_and_scalar_tails() {
        let left = std::array::from_fn::<_, 69, _>(|i| (i as f64 - 17.0) / 8.0);
        let right = std::array::from_fn::<_, 69, _>(|i| (i % 5) as f64 - 2.0);
        for len in [17, 64, 69] {
            let left = &left[..len];
            let right = &right[..len];
            let expected: f64 = left.iter().zip(right).map(|(x, y)| x * y).sum();
            assert_eq!(super::dot(left, right), expected);
        }
    }

    #[test]
    fn dense_update_matches_scalar_and_detects_overflow() {
        let column = std::array::from_fn::<_, 69, _>(|j| j as f64 / 8.0);
        let mut expected = [10.0; 69];
        let mut actual = expected;
        assert!(super::subtract_scalar(&mut expected, &column, 0.125));
        assert!(super::subtract_scaled(&mut actual, &column, 0.125));
        assert_eq!(actual, expected);

        for j in [0, 68] {
            let mut column = column;
            column[j] = f64::MAX;
            assert!(!super::subtract_scaled(&mut actual, &column, 2.0));
            actual = expected;
        }
    }
}
