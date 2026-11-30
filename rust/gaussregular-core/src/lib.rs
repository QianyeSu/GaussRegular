//! Pure-Rust double-precision core for converting ECMWF reduced Gaussian grids
//! (classical N-grids and octahedral O-grids) to regular Gaussian grids.
//!
//! All interpolation weights, coordinate scaling, missing-value checks, and
//! linear blending are evaluated strictly in `f64` registers even when the
//! public input or output buffers use `f32`. Working memory is strictly
//! `O(nlat)` (only row offsets are materialized; no per-pixel index or weight
//! tables are allocated).

mod linear;
mod nearest;
mod offsets;

#[cfg(test)]
mod tests;

use rayon::prelude::*;

pub use offsets::{infer_nlon, is_global, reduced_row, GridOffsets};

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
        linear::row_has_missing(src, missval, missval_is_nan)
    };
    if nearest {
        nearest::regularize_row_nearest(src, dst, has_missing, missval, missval_is_nan);
    } else {
        linear::regularize_row_linear(src, dst, has_missing, missval, missval_is_nan);
    }
}

/// Regularize a batch of packed reduced Gaussian fields into a pre-allocated
/// `(batch, nlat, nlon)` row-major output slice using precomputed `GridOffsets`.
///
/// Uses `O(nlat)` offset storage and dispatches row work across Rayon when
/// `batch * nlat * nlon >= PAR_WORK_THRESHOLD`.
#[allow(clippy::too_many_arguments)]
pub fn regularize_batch_with_offsets_into<In: Scalar, Out: Scalar>(
    grid: &GridOffsets,
    values: &[In],
    batch: usize,
    missval: f64,
    nearest: bool,
    nlon: usize,
    fast: bool,
    out: &mut [Out],
) -> Result<(), String> {
    if nlon == 0 {
        return Err("nlon must be positive".to_string());
    }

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
                let src_n = grid.row_len(j);
                let start = b * sum_pl + offsets[j];
                let src_row = &values[start..start + src_n];
                process_row(src_row, dst_row, missval, missval_is_nan, nearest, fast);
            });
    } else {
        for (global_row, dst_row) in out.chunks_exact_mut(nlon).enumerate() {
            let b = global_row / nlat;
            let j = global_row % nlat;
            let src_n = grid.row_len(j);
            let start = b * sum_pl + offsets[j];
            let src_row = &values[start..start + src_n];
            process_row(src_row, dst_row, missval, missval_is_nan, nearest, fast);
        }
    }

    Ok(())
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
    regularize_batch_with_offsets_into(&grid, values, batch, missval, nearest, nlon, fast, out)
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
