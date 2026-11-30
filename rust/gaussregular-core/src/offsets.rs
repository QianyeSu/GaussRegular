//! Reduced Gaussian grid offset layout and regional geometry helpers.

/// Compact `O(nlat)` layout describing row element offsets in a packed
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

    /// Number of packed points in latitude row `row`.
    #[inline]
    pub fn row_len(&self, row: usize) -> usize {
        let start = self.offsets[row];
        let end = if row + 1 < self.offsets.len() {
            self.offsets[row + 1]
        } else {
            self.sum_pl
        };
        end - start
    }

    /// Slice of cumulative row start offsets (`O(nlat)`).
    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.offsets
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
#[allow(clippy::neg_cmp_op_on_partial_ord)]
pub(crate) fn reduced_grid_is_global_raw(
    np: i32,
    nxmax: i32,
    xfirst: f64,
    xlast: f64,
) -> bool {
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
