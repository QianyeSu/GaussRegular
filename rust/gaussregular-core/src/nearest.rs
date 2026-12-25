//! Row-wise nearest-neighbour interpolation kernel.

use crate::linear::{convert_direct, copy_or_cast_row, is_missing, row_has_any_valid};
use crate::Scalar;

/// Nearest-neighbour interpolate a single reduced row `src` onto regular row `dst`.
#[inline]
pub(crate) fn regularize_row_nearest<In: Scalar, Out: Scalar>(
    src: &[In],
    dst: &mut [Out],
    has_missing: bool,
    missval: f64,
    missval_is_nan: bool,
) {
    let src_n = src.len();
    let dst_n = dst.len();
    if src_n == 0 || dst_n == 0 {
        return;
    }

    if src_n == dst_n {
        copy_or_cast_row(src, dst);
        return;
    }

    let scale = (src_n as f64) / (dst_n as f64);
    let max_idx_raw = ((((dst_n - 1) as f64) * scale) + 0.5) as usize;
    let in_bounds = max_idx_raw < 2 * src_n;

    if !has_missing {
        if in_bounds {
            for (i, out) in dst.iter_mut().enumerate() {
                let x = (i as f64) * scale;
                let mut idx = (x + 0.5) as usize;
                if idx >= src_n {
                    idx -= src_n;
                }
                // SAFETY: `in_bounds` guarantees `(x + 0.5) as usize < 2 * src_n`,
                // so subtracting `src_n` once yields `idx < src_n`.
                let s = unsafe { *src.get_unchecked(idx) };
                *out = convert_direct(s);
            }
        } else {
            for (i, out) in dst.iter_mut().enumerate() {
                let x = (i as f64) * scale;
                let idx = ((x + 0.5) as usize) % src_n;
                *out = convert_direct(src[idx]);
            }
        }
        return;
    }

    let miss_out = Out::from_f64(missval);
    if !row_has_any_valid(src, missval, missval_is_nan) {
        dst.fill(miss_out);
        return;
    }

    let half_n = src_n / 2;
    for (i, out) in dst.iter_mut().enumerate() {
        let x = (i as f64) * scale;
        let mut idx = (x + 0.5) as usize;
        if idx >= src_n {
            idx %= src_n;
        }
        // SAFETY: `idx < src_n` is guaranteed above.
        let s = unsafe { *src.get_unchecked(idx) };
        if !is_missing(s.to_f64(), missval, missval_is_nan) {
            *out = convert_direct(s);
            continue;
        }

        let mut chosen = miss_out;
        for d in 1..=half_n {
            let p = if idx + d >= src_n {
                idx + d - src_n
            } else {
                idx + d
            };
            // SAFETY: `d <= half_n < src_n` and `idx < src_n`, so `p < src_n`.
            let sp = unsafe { *src.get_unchecked(p) };
            if !is_missing(sp.to_f64(), missval, missval_is_nan) {
                chosen = convert_direct(sp);
                break;
            }
            let m = if idx < d { idx + src_n - d } else { idx - d };
            // SAFETY: `d <= half_n < src_n` and `idx < src_n`, so `m < src_n`.
            let sm = unsafe { *src.get_unchecked(m) };
            if !is_missing(sm.to_f64(), missval, missval_is_nan) {
                chosen = convert_direct(sm);
                break;
            }
        }
        *out = chosen;
    }
}
