//! Contiguous residual updates with the finite check fused into the update.

use pulp::{Arch, Simd, WithSimd};
use std::sync::LazyLock;

static ARCH: LazyLock<Arch> = LazyLock::new(Arch::new);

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
    use super::*;

    #[test]
    fn dense_update_matches_scalar_and_detects_overflow() {
        let column = std::array::from_fn::<_, 69, _>(|j| j as f64 / 8.0);
        let mut expected = [10.0; 69];
        let mut actual = expected;
        assert!(subtract_scalar(&mut expected, &column, 0.125));
        assert!(subtract_scaled(&mut actual, &column, 0.125));
        assert_eq!(actual, expected);

        for j in [0, 68] {
            let mut column = column;
            column[j] = f64::MAX;
            assert!(!subtract_scaled(&mut actual, &column, 2.0));
            actual = expected;
        }
    }
}
