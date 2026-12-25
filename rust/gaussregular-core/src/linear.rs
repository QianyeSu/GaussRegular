//! Row-wise linear interpolation and scalar conversion helpers.

use std::any::TypeId;

use crate::Scalar;

#[inline(always)]
pub(crate) fn is_missing(v: f64, missval: f64, missval_is_nan: bool) -> bool {
    if missval_is_nan {
        v.is_nan()
    } else {
        v == missval
    }
}

#[inline(always)]
pub(crate) fn row_has_missing<T: Scalar>(src: &[T], missval: f64, missval_is_nan: bool) -> bool {
    if missval_is_nan {
        src.iter().any(|&v| v.to_f64().is_nan())
    } else {
        src.iter().any(|&v| v.to_f64() == missval)
    }
}

#[inline(always)]
pub(crate) fn row_has_any_valid<T: Scalar>(src: &[T], missval: f64, missval_is_nan: bool) -> bool {
    if missval_is_nan {
        src.iter().any(|&v| !v.to_f64().is_nan())
    } else {
        src.iter().any(|&v| v.to_f64() != missval)
    }
}

#[inline]
pub(crate) fn copy_or_cast_row<In: Scalar, Out: Scalar>(src: &[In], dst: &mut [Out]) {
    if TypeId::of::<In>() == TypeId::of::<Out>() {
        // SAFETY: TypeId equality guarantees In and Out have identical size, alignment,
        // and representation, and src.len() == dst.len().
        let src_bytes =
            unsafe { std::slice::from_raw_parts(src.as_ptr() as *const Out, src.len()) };
        dst.copy_from_slice(src_bytes);
    } else {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = Out::from_f64(s.to_f64());
        }
    }
}

#[inline(always)]
pub(crate) fn convert_direct<In: Scalar, Out: Scalar>(v: In) -> Out {
    if TypeId::of::<In>() == TypeId::of::<Out>() {
        // SAFETY: TypeId equality guarantees identical layout of In and Out.
        unsafe { std::mem::transmute_copy(&v) }
    } else {
        Out::from_f64(v.to_f64())
    }
}

/// Linearly interpolate a single reduced row `src` onto regular row `dst`.
///
/// All scale/weight math and linear blending execute strictly in `f64`
/// registers; `Out` conversion happens only on write.
#[inline]
pub(crate) fn regularize_row_linear<In: Scalar, Out: Scalar>(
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
    let max_i0 = (((dst_n - 1) as f64) * scale) as usize;
    let in_bounds = max_i0 < src_n;

    if !has_missing {
        if in_bounds {
            for (i, out) in dst.iter_mut().enumerate() {
                let x = (i as f64) * scale;
                let i0 = x as usize;
                let t = x - (i0 as f64);
                let i1 = if i0 + 1 < src_n { i0 + 1 } else { 0 };
                // SAFETY: `in_bounds` proves `i0 <= max_i0 < src_n`, and `i1` is either
                // `i0 + 1 < src_n` or `0 < src_n` (since `src_n > 0`).
                let (v0, v1) = unsafe {
                    (
                        src.get_unchecked(i0).to_f64(),
                        src.get_unchecked(i1).to_f64(),
                    )
                };
                *out = Out::from_f64(v0 * (1.0 - t) + v1 * t);
            }
        } else {
            for (i, out) in dst.iter_mut().enumerate() {
                let x = (i as f64) * scale;
                let i0 = (x as usize) % src_n;
                let t = x - ((x as usize) as f64);
                let i1 = if i0 + 1 < src_n { i0 + 1 } else { 0 };
                let v0 = src[i0].to_f64();
                let v1 = src[i1].to_f64();
                *out = Out::from_f64(v0 * (1.0 - t) + v1 * t);
            }
        }
        return;
    }

    let miss_out = Out::from_f64(missval);
    if in_bounds {
        for (i, out) in dst.iter_mut().enumerate() {
            let x = (i as f64) * scale;
            let i0 = x as usize;
            let t = x - (i0 as f64);
            let i1 = if i0 + 1 < src_n { i0 + 1 } else { 0 };
            // SAFETY: `in_bounds` proves `i0 < src_n`, and `i1` is either
            // `i0 + 1 < src_n` or `0 < src_n` (since `src_n > 0`).
            let (s0, s1) = unsafe { (*src.get_unchecked(i0), *src.get_unchecked(i1)) };
            let v0 = s0.to_f64();
            let v1 = s1.to_f64();
            let m0 = is_missing(v0, missval, missval_is_nan);
            let m1 = is_missing(v1, missval, missval_is_nan);
            *out = if m0 && m1 {
                miss_out
            } else if m0 {
                convert_direct(s1)
            } else if m1 {
                convert_direct(s0)
            } else {
                Out::from_f64(v0 * (1.0 - t) + v1 * t)
            };
        }
    } else {
        for (i, out) in dst.iter_mut().enumerate() {
            let x = (i as f64) * scale;
            let i0 = (x as usize) % src_n;
            let t = x - ((x as usize) as f64);
            let i1 = if i0 + 1 < src_n { i0 + 1 } else { 0 };
            let s0 = src[i0];
            let s1 = src[i1];
            let v0 = s0.to_f64();
            let v1 = s1.to_f64();
            let m0 = is_missing(v0, missval, missval_is_nan);
            let m1 = is_missing(v1, missval, missval_is_nan);
            *out = if m0 && m1 {
                miss_out
            } else if m0 {
                convert_direct(s1)
            } else if m1 {
                convert_direct(s0)
            } else {
                Out::from_f64(v0 * (1.0 - t) + v1 * t)
            };
        }
    }
}
