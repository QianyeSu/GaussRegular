//! Pure-Rust double-precision core for converting ECMWF reduced Gaussian grids
//! (classical N-grids and octahedral O-grids) to regular Gaussian grids.
//!
//! All interpolation weights, coordinate scaling, missing-value checks, and
//! linear blending are evaluated strictly in `f64` registers even when the
//! public input or output buffers use `f32`. Working memory is strictly
//! `O(nlat)` (only row offsets are materialized; no per-pixel index or weight
//! tables are allocated).

use rayon::prelude::*;
use std::any::TypeId;

/// Minimum output element count before dispatching across Rayon worker threads
/// and detaching the Python GIL.
pub const PAR_WORK_THRESHOLD: usize = 16_384;

/// Supported scalar storage types for public input and output buffers.
///
/// Regardless of `In` and `Out`, all arithmetic is carried out in `f64`.
pub trait Scalar: Copy + Send + Sync + 'static {
    /// Widen this scalar value to `f64` for computation.
    fn to_f64(self) -> f64;
    /// Convert a computed `f64` result to the output scalar type.
    fn from_f64(v: f64) -> Self;
}

impl Scalar for f32 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl Scalar for f64 {
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
}

/// Compact `O(nlat)` layout describing row byte/element offsets in a packed
/// reduced Gaussian field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GridOffsets {
    offsets: Vec<usize>,
    sum_pl: usize,
}

impl GridOffsets {
    /// Validate `pl` (every entry must be strictly positive) and compute
    /// cumulative row offsets.
    pub fn from_pl(pl: &[i32]) -> Result<Self, String> {
        let mut offsets = Vec::with_capacity(pl.len());
        let mut sum_pl = 0usize;
        for &p in pl {
            if p <= 0 {
                return Err("pl contains non-positive values".to_string());
            }
            offsets.push(sum_pl);
            sum_pl = sum_pl
                .checked_add(p as usize)
                .ok_or_else(|| "sum(pl) overflows usize".to_string())?;
        }
        Ok(Self { offsets, sum_pl })
    }

    /// Total number of packed grid points across all latitude rows.
    #[inline]
    pub fn sum_pl(&self) -> usize {
        self.sum_pl
    }

    /// Number of latitude rows (`nlat`).
    #[inline]
    pub fn nlat(&self) -> usize {
        self.offsets.len()
    }

    /// Slice of cumulative row start offsets (`O(nlat)`).
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.offsets
    }
}

#[inline(always)]
fn is_missing(v: f64, missval: f64, missval_is_nan: bool) -> bool {
    if missval_is_nan {
        v.is_nan()
    } else {
        v == missval
    }
}

#[inline(always)]
fn row_has_missing<T: Scalar>(src: &[T], missval: f64, missval_is_nan: bool) -> bool {
    if missval_is_nan {
        src.iter().any(|&v| v.to_f64().is_nan())
    } else {
        src.iter().any(|&v| v.to_f64() == missval)
    }
}

#[inline(always)]
fn row_has_any_valid<T: Scalar>(src: &[T], missval: f64, missval_is_nan: bool) -> bool {
    if missval_is_nan {
        src.iter().any(|&v| !v.to_f64().is_nan())
    } else {
        src.iter().any(|&v| v.to_f64() != missval)
    }
}

#[inline]
fn copy_or_cast_row<In: Scalar, Out: Scalar>(src: &[In], dst: &mut [Out]) {
    if TypeId::of::<In>() == TypeId::of::<Out>() {
        // SAFETY: TypeId equality guarantees In and Out have identical size, alignment,
        // and representation, and src.len() == dst.len().
        let src_bytes = unsafe {
            std::slice::from_raw_parts(src.as_ptr() as *const Out, src.len())
        };
        dst.copy_from_slice(src_bytes);
    } else {
        for (d, &s) in dst.iter_mut().zip(src.iter()) {
            *d = Out::from_f64(s.to_f64());
        }
    }
}

#[inline(always)]
fn convert_direct<In: Scalar, Out: Scalar>(v: In) -> Out {
    if TypeId::of::<In>() == TypeId::of::<Out>() {
        // SAFETY: TypeId equality guarantees identical layout of In and Out.
        unsafe { std::mem::transmute_copy(&v) }
    } else {
        Out::from_f64(v.to_f64())
    }
}

/// Compute the longitudinal subset `(npoints, ilon_first, ilon_last)` for a
/// reduced Gaussian row with `pl` points covering `[0, 360)`.
///
/// Mirrors ECMWF `grib_get_reduced_row` semantics.
pub fn reduced_row(pl: i64, xfirst: f64, xlast: f64) -> Result<(i64, i64, i64), String> {
    if pl <= 0 {
        return Err("pl must be positive".to_string());
    }

    let mut lon_first = xfirst;
    let lon_last = xlast;
    let mut range = lon_last - lon_first;
    if range < 0.0 {
        range += 360.0;
        lon_first -= 360.0;
    }

    let pl_f = pl as f64;
    let mut npoints = ((range * pl_f) / 360.0) as i64 + 1;
    let mut ilon_first = ((lon_first * pl_f) / 360.0) as i64;
    let mut ilon_last = ((lon_last * pl_f) / 360.0) as i64;

    let mut irange = ilon_last - ilon_first + 1;

    if irange != npoints {
        if irange > npoints {
            let dlon_first = ((ilon_first as f64) * 360.0) / pl_f;
            if dlon_first < lon_first {
                ilon_first += 1;
                irange -= 1;
            }

            let dlon_last = ((ilon_last as f64) * 360.0) / pl_f;
            if dlon_last > lon_last {
                ilon_last -= 1;
                let _ = irange - 1;
            }
        } else {
            let mut ok = false;
            let dlon_first = (((ilon_first - 1) as f64) * 360.0) / pl_f;
            if dlon_first > lon_first {
                ilon_first -= 1;
                irange += 1;
                ok = true;
            }

            let dlon_last = (((ilon_last + 1) as f64) * 360.0) / pl_f;
            if dlon_last < lon_last {
                ilon_last += 1;
                let _ = irange + 1;
                ok = true;
            }

            if !ok {
                npoints -= 1;
            }
        }
    } else {
        let dlon_first = ((ilon_first as f64) * 360.0) / pl_f;
        if dlon_first < lon_first {
            ilon_first += 1;
            ilon_last += 1;
        }
    }

    if ilon_first < 0 {
        ilon_first += pl;
    }

    Ok((npoints, ilon_first, ilon_last))
}

#[inline]
fn reduced_grid_is_global_raw(np: i32, nxmax: i32, xfirst: f64, xlast: f64) -> bool {
    let dx_global = if np > 0 { 90.0 / (np as f64) } else { 999.0 };
    let mut dx_data = 360.0 - (xlast - xfirst);
    if (dx_data > dx_global) && (dx_data * (nxmax as f64) > 360.0) {
        dx_data = 360.0 / (nxmax as f64);
    }
    !(dx_data > dx_global)
}

/// Determine whether a reduced Gaussian grid covers the full globe or a
/// regional sub-area.
pub fn is_global(np: i32, pl: &[i32], xfirst: f64, xlast: f64) -> Result<bool, String> {
    if pl.is_empty() {
        return Err("pl must be a 1D non-empty int32 array".to_string());
    }
    let mut nxmax = 0i32;
    for &p in pl {
        if p > nxmax {
            nxmax = p;
        }
    }
    Ok(reduced_grid_is_global_raw(np, nxmax, xfirst, xlast))
}

/// Infer the regular-grid output longitude count `nlon` from `pl`, truncation
/// number `np`, and longitudinal window `[xfirst, xlast]`.
pub fn infer_nlon(pl: &[i32], np: i32, xfirst: f64, xlast: f64) -> Result<i32, String> {
    if pl.is_empty() {
        return Err("pl must be a 1D non-empty int32 array".to_string());
    }
    let nlat = pl.len();
    if np > 0 {
        let mut nxmax = 0i32;
        for &p in pl {
            if p > nxmax {
                nxmax = p;
            }
        }
        if reduced_grid_is_global_raw(np, nxmax, xfirst, xlast) {
            Ok(pl[nlat / 2])
        } else {
            let np4 = (np as i64) * 4;
            let (row_count, _, _) = reduced_row(np4, xfirst, xlast)?;
            Ok(row_count as i32)
        }
    } else {
        Ok(pl[nlat / 2])
    }
}

/// Linearly interpolate a single reduced row `src` onto regular row `dst`.
///
/// All scale/weight math and linear blending execute strictly in `f64`
/// registers; `Out` conversion happens only on write.
#[inline]
fn regularize_row_linear<In: Scalar, Out: Scalar>(
    src: &[In],
    dst: &mut [Out],
    has_missing: bool,
    missval: f64,
    missval_is_nan: bool,
) {
    let src_n = src.len();
    let dst_n = dst.len();
    debug_assert!(src_n > 0 && dst_n > 0);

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
                // SAFETY: `in_bounds` proves `i0 <= max_i0 < src_n`, and `i1` is either `i0 + 1 < src_n` or `0 < src_n`.
                let v0 = unsafe { src.get_unchecked(i0) }.to_f64();
                let v1 = unsafe { src.get_unchecked(i1) }.to_f64();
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
            // SAFETY: `in_bounds` proves `i0 < src_n`, and `i1 < src_n`.
            let s0 = unsafe { *src.get_unchecked(i0) };
            let s1 = unsafe { *src.get_unchecked(i1) };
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

/// Nearest-neighbour interpolate a single reduced row `src` onto regular row `dst`.
#[inline]
fn regularize_row_nearest<In: Scalar, Out: Scalar>(
    src: &[In],
    dst: &mut [Out],
    has_missing: bool,
    missval: f64,
    missval_is_nan: bool,
) {
    let src_n = src.len();
    let dst_n = dst.len();
    debug_assert!(src_n > 0 && dst_n > 0);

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

#[inline]
fn process_row<In: Scalar, Out: Scalar>(
    src: &[In],
    dst: &mut [Out],
    missval: f64,
    missval_is_nan: bool,
    nearest: bool,
    fast: bool,
) {
    let has_missing = if fast {
        false
    } else {
        row_has_missing(src, missval, missval_is_nan)
    };
    if nearest {
        regularize_row_nearest(src, dst, has_missing, missval, missval_is_nan);
    } else {
        regularize_row_linear(src, dst, has_missing, missval, missval_is_nan);
    }
}

/// Regularize a batch of packed reduced Gaussian fields into a pre-allocated
/// `(batch, nlat, nlon)` row-major output slice.
///
/// Uses `O(nlat)` offset storage and dispatches row work across Rayon when
/// `batch * nlat * nlon >= PAR_WORK_THRESHOLD`.
#[allow(clippy::too_many_arguments)]
pub fn regularize_batch_into<In: Scalar, Out: Scalar>(
    values: &[In],
    batch: usize,
    pl: &[i32],
    missval: f64,
    nearest: bool,
    nlon: usize,
    fast: bool,
    out: &mut [Out],
) -> Result<(), String> {
    if nlon == 0 {
        return Err("nlon must be positive".to_string());
    }

    let grid = GridOffsets::from_pl(pl)?;
    let sum_pl = grid.sum_pl();
    let nlat = grid.nlat();

    let expected_in = batch
        .checked_mul(sum_pl)
        .ok_or_else(|| "input size overflow".to_string())?;
    if values.len() != expected_in {
        return Err(if batch == 1 {
            "values length must equal sum(pl)".to_string()
        } else {
            "second dimension of values must equal sum(pl)".to_string()
        });
    }

    let expected_out = batch
        .checked_mul(nlat)
        .and_then(|v| v.checked_mul(nlon))
        .ok_or_else(|| "output size overflow".to_string())?;
    if out.len() != expected_out {
        return Err("output buffer length mismatch".to_string());
    }

    if batch == 0 || nlat == 0 {
        return Ok(());
    }

    let offsets = grid.as_slice();
    let missval_is_nan = missval.is_nan();
    let total_rows = batch * nlat;

    if expected_out >= PAR_WORK_THRESHOLD && total_rows > 1 {
        let min_rows = (4096 / nlon).max(1);
        out.par_chunks_exact_mut(nlon)
            .with_min_len(min_rows)
            .enumerate()
            .for_each(|(global_row, dst_row)| {
                let b = global_row / nlat;
                let j = global_row % nlat;
                let src_n = pl[j] as usize;
                let start = b * sum_pl + offsets[j];
                let src_row = &values[start..start + src_n];
                process_row(src_row, dst_row, missval, missval_is_nan, nearest, fast);
            });
    } else {
        for (global_row, dst_row) in out.chunks_exact_mut(nlon).enumerate() {
            let b = global_row / nlat;
            let j = global_row % nlat;
            let src_n = pl[j] as usize;
            let start = b * sum_pl + offsets[j];
            let src_row = &values[start..start + src_n];
            process_row(src_row, dst_row, missval, missval_is_nan, nearest, fast);
        }
    }

    Ok(())
}

/// Regularize a single packed reduced Gaussian field into a pre-allocated
/// `(nlat, nlon)` row-major output slice.
pub fn regularize_values_into<In: Scalar, Out: Scalar>(
    values: &[In],
    pl: &[i32],
    missval: f64,
    nearest: bool,
    nlon: usize,
    fast: bool,
    out: &mut [Out],
) -> Result<(), String> {
    regularize_batch_into(values, 1, pl, missval, nearest, nlon, fast, out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_pl(n: usize) -> Vec<i32> {
        let mut pl = Vec::with_capacity(2 * n);
        for j in 0..n {
            let frac = (j + 1) as f64 / (n as f64);
            let pts = ((20.0 + (4 * n - 20) as f64 * frac.sin()).round() as i32).max(4);
            pl.push(pts);
        }
        for j in (0..n).rev() {
            pl.push(pl[j]);
        }
        pl
    }

    #[test]
    fn test_reduced_row_global_and_regional() {
        assert_eq!(reduced_row(8, 0.0, 45.0).unwrap(), (2, 0, 1));
        assert_eq!(reduced_row(1280, 0.0, 359.9999).unwrap(), (1280, 0, 1279));
        assert_eq!(reduced_row(1280, -10.0, 40.0).unwrap(), (178, 1245, 142));
        assert_eq!(reduced_row(1280, 350.0, 40.0).unwrap(), (178, 1245, 142));
        assert!(reduced_row(0, 0.0, 10.0).is_err());
        assert!(reduced_row(-5, 0.0, 10.0).is_err());
    }

    #[test]
    fn test_is_global_and_infer_nlon() {
        let pl = make_synthetic_pl(32);
        assert!(is_global(32, &pl, 0.0, 359.9999).unwrap());
        assert!(!is_global(32, &pl, 0.0, 40.0).unwrap());
        assert_eq!(infer_nlon(&pl, 32, 0.0, 359.9999).unwrap(), pl[32]);
        assert_eq!(infer_nlon(&pl, 0, 0.0, 40.0).unwrap(), pl[32]);

        let expected_reg = reduced_row(128, 0.0, 40.0).unwrap().0 as i32;
        assert_eq!(infer_nlon(&pl, 32, 0.0, 40.0).unwrap(), expected_reg);
        assert!(is_global(32, &[], 0.0, 359.9999).is_err());
        assert!(infer_nlon(&[], 32, 0.0, 359.9999).is_err());
    }

    #[test]
    fn test_linear_exact_copy_and_interpolation_f64() {
        let pl = vec![4, 8, 4];
        let vals: Vec<f64> = (0..16).map(|x| x as f64).collect();
        let mut out = vec![0.0_f64; 3 * 8];
        regularize_values_into(&vals, &pl, f64::NAN, false, 8, true, &mut out).unwrap();

        // Row 0: [0, 1, 2, 3] -> 8 points, scale = 0.5, cyclic wrap at i=7 -> 0.5*3 + 0.5*0 = 1.5
        let expected_r0 = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 1.5];
        for (a, b) in out[0..8].iter().zip(expected_r0.iter()) {
            assert!((a - b).abs() < 1e-12);
        }
        // Row 1: src_n == nlon == 8 -> exact copy [4..12]
        assert_eq!(&out[8..16], &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0]);
    }

    #[test]
    fn test_f32_uses_strict_f64_math_and_matches_f64() {
        let pl = vec![7, 13, 7];
        let sum_pl: usize = pl.iter().map(|&x| x as usize).sum();
        let vals_f32: Vec<f32> = (0..sum_pl).map(|i| (i as f32) * 0.375 - 3.25).collect();
        let vals_f64: Vec<f64> = vals_f32.iter().map(|&v| v as f64).collect();

        let nlon = 19;
        let mut out_f32 = vec![0.0_f32; 3 * nlon];
        let mut out_f32_to_f64 = vec![0.0_f64; 3 * nlon];
        let mut out_f64 = vec![0.0_f64; 3 * nlon];

        regularize_values_into(&vals_f32, &pl, f64::NAN, false, nlon, true, &mut out_f32).unwrap();
        regularize_values_into(&vals_f32, &pl, f64::NAN, false, nlon, true, &mut out_f32_to_f64)
            .unwrap();
        regularize_values_into(&vals_f64, &pl, f64::NAN, false, nlon, true, &mut out_f64).unwrap();

        // f32 -> f64 direct output must match f64 -> f64 bit-for-bit!
        assert_eq!(out_f32_to_f64, out_f64);
        // f32 -> f32 output must equal (out_f64[i] as f32) bit-for-bit!
        for (&a, &b) in out_f32.iter().zip(out_f64.iter()) {
            assert_eq!(a.to_bits(), (b as f32).to_bits());
        }
    }

    #[test]
    fn test_missing_values_linear_and_nearest_nan_and_sentinel() {
        let pl = vec![4, 4];
        // Row 0: one missing at index 1; Row 1: all missing
        let vals_nan = vec![1.0, f64::NAN, 3.0, 4.0, f64::NAN, f64::NAN, f64::NAN, f64::NAN];
        let mut out_lin = vec![0.0_f64; 2 * 8];
        regularize_values_into(&vals_nan, &pl, f64::NAN, false, 8, false, &mut out_lin).unwrap();
        // Row 0: i=0 -> 1.0; i=1 (between 0,1) -> 1.0; i=2 (idx 1,2) -> 3.0; i=3 (idx 1,2) -> 3.0
        assert_eq!(out_lin[0], 1.0);
        assert_eq!(out_lin[1], 1.0);
        assert_eq!(out_lin[2], 3.0);
        assert_eq!(out_lin[3], 3.0);
        assert!(out_lin[8..16].iter().all(|v| v.is_nan()));

        // Nearest with sentinel 9.999e20
        let miss = 9.999e20;
        let vals_sent = vec![10.0, miss, 30.0, 40.0, miss, miss, miss, miss];
        let mut out_nn = vec![0.0_f64; 2 * 8];
        regularize_values_into(&vals_sent, &pl, miss, true, 8, false, &mut out_nn).unwrap();
        // i=2 -> x=1.0 -> idx=1 (miss) -> d=1 forward p=2 (30.0)
        assert_eq!(out_nn[2], 30.0);
        assert!(out_nn[8..16].iter().all(|&v| v == miss));
    }

    #[test]
    fn test_parallel_batch_matches_single() {
        let pl = make_synthetic_pl(32); // 64 rows, triggers Rayon when batch >= 8
        let sum_pl: usize = pl.iter().map(|&x| x as usize).sum();
        let nlon = pl[32] as usize;
        let batch = 12;
        let vals: Vec<f64> = (0..batch * sum_pl)
            .map(|i| ((i % 97) as f64) * 0.25)
            .collect();

        let mut out_batch = vec![0.0_f64; batch * pl.len() * nlon];
        regularize_batch_into(&vals, batch, &pl, f64::NAN, false, nlon, true, &mut out_batch)
            .unwrap();

        for b in 0..batch {
            let mut single = vec![0.0_f64; pl.len() * nlon];
            regularize_values_into(
                &vals[b * sum_pl..(b + 1) * sum_pl],
                &pl,
                f64::NAN,
                false,
                nlon,
                true,
                &mut single,
            )
            .unwrap();
            let slice = &out_batch[b * pl.len() * nlon..(b + 1) * pl.len() * nlon];
            assert_eq!(slice, single.as_slice());
        }
    }

    #[test]
    fn test_validation_errors() {
        let pl = vec![4, 0];
        let mut out = vec![0.0_f64; 16];
        assert!(regularize_values_into(&[1.0; 4], &pl, f64::NAN, false, 8, true, &mut out).is_err());
        assert!(
            regularize_values_into::<f64, f64>(&[1.0; 4], &[4], f64::NAN, false, 0, true, &mut [])
                .is_err()
        );
        assert!(
            regularize_values_into(&[1.0; 3], &[4], f64::NAN, false, 8, true, &mut out[..8])
                .is_err()
        );
    }
}
