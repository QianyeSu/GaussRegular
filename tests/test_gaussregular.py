from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

import gaussregular as gr
from gaussregular import _core

try:
    import xarray as xr
except ImportError:  # pragma: no cover - optional dependency in CI
    xr = None


def _load_c_oracle():
    oracle_env = os.environ.get("GAUSSREGULAR_C_ORACLE", "").strip()
    if not oracle_env:
        return None
    oracle_path = Path(oracle_env)
    if not oracle_path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_core", str(oracle_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_n_grid_pl(n: int) -> np.ndarray:
    """Construct a realistic symmetric N-grid pl array (2*n rows, equator = 4*n)."""
    j = np.arange(1, n + 1, dtype=np.float64)
    north = np.maximum(4, np.rint(18.0 + (4 * n - 18.0) * np.sin((np.pi / 2.0) * j / n))).astype(np.int32)
    north[-1] = 4 * n
    return np.concatenate([north, north[::-1]])


def _make_o_grid_pl(n: int) -> np.ndarray:
    """Construct an exact ECMWF octahedral O-grid pl array (2*n rows, equator = 4*n + 16)."""
    north = 20 + 4 * np.arange(n, dtype=np.int32)
    return np.concatenate([north, north[::-1]])


def test_reduced_row_and_validation():
    assert _core.reduced_row(8, 0.0, 45.0) == (2, 0, 1)
    assert _core.reduced_row(1280, 0.0, 359.9999) == (1280, 0, 1279)
    assert _core.reduced_row(1280, -10.0, 40.0) == (178, 1245, 142)
    assert _core.reduced_row(1280, 350.0, 40.0) == (178, 1245, 142)
    with pytest.raises(ValueError):
        _core.reduced_row(0, 0.0, 45.0)


def test_is_global_and_infer_nlon():
    pl_n320 = _make_n_grid_pl(320)
    pl_o320 = _make_o_grid_pl(320)
    pl_o640 = _make_o_grid_pl(640)

    pl_n320_reg = np.array([_core.reduced_row(int(p), -10.0, 40.0)[0] for p in pl_n320], dtype=np.int32)

    assert _core.is_global(320, pl_n320, 0.0, 359.9999) is True
    assert _core.is_global(320, pl_n320_reg, -10.0, 40.0) is False
    assert _core.infer_nlon(pl_n320, 320, 0.0, 359.9999) == 1280
    assert _core.infer_nlon(pl_o320, 320, 0.0, 359.9999) == 1296
    assert _core.infer_nlon(pl_o640, 640, 0.0, 359.9999) == 2576
    assert _core.infer_nlon(pl_o320, 0, 0.0, 40.0) == 1296

    expected_reg = _core.reduced_row(1280, -10.0, 40.0)[0]
    assert _core.infer_nlon(pl_n320_reg, 320, -10.0, 40.0) == expected_reg

    with pytest.raises(ValueError):
        _core.is_global(320, np.array([], dtype=np.int32), 0.0, 359.9999)


@pytest.mark.parametrize("grid_fn,n", [(_make_n_grid_pl, 320), (_make_o_grid_pl, 320), (_make_o_grid_pl, 640)])
@pytest.mark.parametrize("method", ["linear", "nearest"])
@pytest.mark.parametrize("fast", [True, False])
def test_n_and_o_grids_f64_f32(grid_fn, n, method, fast):
    pl = grid_fn(n)
    rng = np.random.default_rng(42 + n)
    vals64 = rng.standard_normal(int(pl.sum()))
    vals32 = vals64.astype(np.float32)

    reg = gr.GaussRegularizer(method=method)
    out64, lon = reg.regularize_values(vals64, pl=pl, missval=np.nan, fast=fast, precision="auto")
    out32_auto, _ = reg.regularize_values(vals32, pl=pl, missval=np.nan, fast=fast, precision="auto")
    out32_single, _ = reg.regularize_values(vals64, pl=pl, missval=np.nan, fast=fast, precision="single")
    out32_double, _ = reg.regularize_values(vals32, pl=pl, missval=np.nan, fast=fast, precision="double")

    nlon = int(pl[len(pl) // 2])
    assert out64.shape == (2 * n, nlon)
    assert out64.dtype == np.float64
    assert out32_auto.dtype == np.float32
    assert out32_single.dtype == np.float32
    assert out32_double.dtype == np.float64
    assert lon.shape == (nlon,)

    # Strict f64 math inside core: f64->f32 must equal (f64->f64).astype(f32)
    np.testing.assert_array_equal(out32_single, out64.astype(np.float32))
    # f32->f64 must match f64(vals32.astype(f64)) bit-for-bit
    out_ref32, _ = reg.regularize_values(vals32.astype(np.float64), pl=pl, missval=np.nan, fast=fast, precision="double")
    np.testing.assert_array_equal(out32_double, out_ref32)
    np.testing.assert_array_equal(out32_auto, out_ref32.astype(np.float32))


@pytest.mark.parametrize("missval", [np.nan, 9.999e20])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_missing_values_and_all_missing_row(missval, dtype):
    pl = np.array([4, 8, 4], dtype=np.int32)
    miss_cast = dtype(missval)
    vals = np.array(
        [
            1.0, miss_cast, 3.0, 4.0,  # row 0: single missing
            miss_cast, miss_cast, miss_cast, miss_cast,
            miss_cast, miss_cast, miss_cast, miss_cast,  # row 1: all missing (src_n == nlon == 8)
            miss_cast, miss_cast, miss_cast, miss_cast,  # row 2: all missing (src_n != nlon)
        ],
        dtype=dtype,
    )
    eff_miss = float(miss_cast) if not np.isnan(missval) else np.nan

    out_lin, _ = gr.regularize_values(vals, pl=pl, missval=eff_miss, method="linear", nlon=8, fast=False)
    assert out_lin[0, 0] == pytest.approx(1.0)
    assert out_lin[0, 1] == pytest.approx(1.0)
    assert out_lin[0, 2] == pytest.approx(3.0)
    assert out_lin[0, 3] == pytest.approx(3.0)
    if np.isnan(missval):
        assert np.all(np.isnan(out_lin[1]))
        assert np.all(np.isnan(out_lin[2]))
    else:
        assert np.all(out_lin[1] == miss_cast)
        assert np.all(out_lin[2] == miss_cast)

    out_nn, _ = gr.regularize_values(vals, pl=pl, missval=eff_miss, method="nearest", nlon=8, fast=False)
    assert out_nn[0, 2] == pytest.approx(3.0)
    if np.isnan(missval):
        assert np.all(np.isnan(out_nn[1]))
        assert np.all(np.isnan(out_nn[2]))
    else:
        assert np.all(out_nn[1] == miss_cast)
        assert np.all(out_nn[2] == miss_cast)


def test_batch_and_non_contiguous_and_int_dtype():
    pl = _make_o_grid_pl(32)
    rng = np.random.default_rng(7)
    batch = 8
    vals_wide = rng.standard_normal((batch, int(pl.sum()) * 2))
    # Create genuinely non-contiguous view
    vals_nc = vals_wide[:, ::2]
    vals = np.ascontiguousarray(vals_nc)
    assert not vals_nc.flags["C_CONTIGUOUS"]

    nlon = int(pl[len(pl) // 2])
    out_batch = _core.regularize_values_batch(vals_nc, pl, np.nan, False, nlon, True)
    assert out_batch.shape == (batch, len(pl), nlon)
    for b in range(batch):
        single = _core.regularize_values(vals[b], pl, np.nan, False, nlon, True)
        np.testing.assert_array_equal(out_batch[b], single)

    # Non-float numeric input preserves dtype under precision="auto"
    int_vals = np.arange(int(pl.sum()), dtype=np.int32)
    out_int, _ = gr.regularize_values(int_vals, pl=pl, missval=-9999.0, precision="auto")
    assert out_int.dtype == np.int32


def test_regional_subarea():
    pl_full = _make_n_grid_pl(32)
    # Regional cut from -10 to 40 degrees -> subset points per row
    pl_reg = np.array([_core.reduced_row(int(p), -10.0, 40.0)[0] for p in pl_full], dtype=np.int32)
    vals = np.linspace(0.0, 1.0, int(pl_reg.sum()), dtype=np.float64)
    out, lon = gr.regularize_values(
        vals,
        pl=pl_reg,
        missval=np.nan,
        grid_number=32,
        xfirst=-10.0,
        xlast=40.0,
    )
    expected_nlon, ilon_first, _ = _core.reduced_row(128, -10.0, 40.0)
    assert out.shape == (64, expected_nlon)
    assert lon.shape == (expected_nlon,)
    assert lon[0] == pytest.approx(ilon_first * 360.0 / 128.0)

    # Crossing prime meridian with xfirst > xlast wraps longitudes < 0
    out_wrap, lon_wrap = gr.regularize_values(
        vals,
        pl=pl_reg,
        missval=np.nan,
        grid_number=32,
        xfirst=350.0,
        xlast=40.0,
    )
    assert out_wrap.shape == (64, expected_nlon)
    assert lon_wrap[0] < 0.0


@pytest.mark.skipif(xr is None, reason="xarray not installed")
def test_xarray_dataarray_and_dataset():
    pl = _make_o_grid_pl(32)
    nlat = len(pl)
    sum_pl = int(pl.sum())
    lat = np.linspace(89.0, -89.0, nlat)
    rng = np.random.default_rng(123)
    data = rng.standard_normal((3, sum_pl)).astype(np.float32)

    da = xr.DataArray(
        data,
        dims=("time", "values"),
        coords={"time": [0, 1, 2], "latitude": ("values", np.repeat(lat[0], sum_pl))},
        attrs={
            "GRIB_gridType": "octahedral_gg",
            "GRIB_pl": pl,
            "GRIB_N": 32,
            "GRIB_missingValue": 9.999e20,
        },
        name="t2m",
    )
    # Give valid 1D lat coord of size nlat for _extract_lat_1d fallback or explicit
    da = da.assign_coords(latitude=np.linspace(89.0, -89.0, nlat)) if False else da

    reg = gr.GaussRegularizer(method="linear", cache=True)
    out_da = reg.regularize(da)
    assert out_da.shape == (3, nlat, int(pl[nlat // 2]))
    assert out_da.dtype == np.float32
    assert out_da.dims == ("time", "latitude", "longitude")
    assert out_da.attrs["gaussregular_converted"] == "reduced_to_regular"

    # Second cached call hits plan cache cleanly
    out_da2 = reg.regularize_xarray(da, precision="double")
    assert out_da2.dtype == np.float64
    np.testing.assert_allclose(out_da.values, out_da2.values, rtol=1e-6, atol=1e-6)

    # Dataset dispatch keeps non-reduced variables untouched
    ds = xr.Dataset(
        {
            "t2m": da,
            "scalar": xr.DataArray(np.array([1.0, 2.0, 3.0]), dims=("time",)),
        }
    )
    out_ds = reg.regularize(ds)
    assert isinstance(out_ds, xr.Dataset)
    assert out_ds["t2m"].dims == ("time", "latitude", "longitude")
    np.testing.assert_array_equal(out_ds["scalar"].values, ds["scalar"].values)


def test_c_oracle_parity():
    oracle = _load_c_oracle()
    if oracle is None:
        pytest.skip("C oracle _core_c.so not present")

    for pl_args in [(8, 0.0, 45.0), (1280, 0.0, 359.9999), (1280, -10.0, 40.0), (1280, 350.0, 40.0)]:
        assert _core.reduced_row(*pl_args) == oracle.reduced_row(*pl_args)

    for grid_fn, n in [(_make_n_grid_pl, 320), (_make_o_grid_pl, 320), (_make_o_grid_pl, 640)]:
        pl = grid_fn(n)
        assert _core.is_global(n, pl, 0.0, 359.9999) == oracle.is_global(n, pl, 0.0, 359.9999)
        assert _core.is_global(n, pl, -10.0, 40.0) == oracle.is_global(n, pl, -10.0, 40.0)
        assert _core.infer_nlon(pl, n, 0.0, 359.9999) == oracle.infer_nlon(pl, n, 0.0, 359.9999)
        assert _core.infer_nlon(pl, n, -10.0, 40.0) == oracle.infer_nlon(pl, n, -10.0, 40.0)

        rng = np.random.default_rng(999 + n)
        vals = rng.standard_normal(int(pl.sum()))
        nlon = int(pl[len(pl) // 2])

        for nearest in (False, True):
            for fast in (True, False):
                rs_out = _core.regularize_values(vals, pl, np.nan, nearest, nlon, fast)
                c_out = oracle.regularize_values(vals, pl, np.nan, nearest, nlon, fast)
                np.testing.assert_allclose(rs_out, c_out, rtol=1e-14, atol=1e-14)

    # Missing value parity (NaN & 9.999e20) on O320
    pl_o320 = _make_o_grid_pl(320)
    rng = np.random.default_rng(2026)
    vals_nan = rng.standard_normal(int(pl_o320.sum()))
    vals_nan[::17] = np.nan
    vals_nan[: pl_o320[0]] = np.nan  # full polar row missing

    vals_sent = vals_nan.copy()
    miss = 9.999e20
    vals_sent[np.isnan(vals_sent)] = miss

    nlon_o320 = int(pl_o320[len(pl_o320) // 2])
    for nearest in (False, True):
        rs_nan = _core.regularize_values(vals_nan, pl_o320, np.nan, nearest, nlon_o320, False)
        c_nan = oracle.regularize_values(vals_nan, pl_o320, np.nan, nearest, nlon_o320, False)
        np.testing.assert_array_equal(np.isnan(rs_nan), np.isnan(c_nan))
        valid = ~np.isnan(c_nan)
        np.testing.assert_allclose(rs_nan[valid], c_nan[valid], rtol=1e-14, atol=1e-14)

        rs_sent = _core.regularize_values(vals_sent, pl_o320, miss, nearest, nlon_o320, False)
        c_sent = oracle.regularize_values(vals_sent, pl_o320, miss, nearest, nlon_o320, False)
        np.testing.assert_allclose(rs_sent, c_sent, rtol=1e-14, atol=1e-14)

    # Batch parity on O320
    vals_batch = rng.standard_normal((8, int(pl_o320.sum())))
    for nearest in (False, True):
        rs_b = _core.regularize_values_batch(vals_batch, pl_o320, np.nan, nearest, nlon_o320, True)
        c_b = oracle.regularize_values_batch(vals_batch, pl_o320, np.nan, nearest, nlon_o320, True)
        np.testing.assert_allclose(rs_b, c_b, rtol=1e-14, atol=1e-14)


def test_gaussian_regridder_properties_and_1d_3d_precisions():
    pl = _make_o_grid_pl(32)
    nlat = len(pl)
    nlon = int(pl[nlat // 2])
    total_pts = int(pl.sum())

    reg = gr.GaussianRegridder(pl, np=32)
    assert reg.nlat == nlat
    assert reg.nlon == nlon
    assert reg.total_points == total_pts
    assert reg.method == "linear"
    assert np.isnan(reg.missval)
    assert reg.is_global is True
    assert "GaussianRegridder(" in repr(reg)

    # Read-only properties cannot be mutated
    with pytest.raises(AttributeError):
        reg.nlon = 10  # type: ignore[misc]

    rng = np.random.default_rng(101)
    vals64 = rng.standard_normal(total_pts)
    vals32 = vals64.astype(np.float32)

    # 1D exact 0.0 match with GaussRegularizer.regularize_values across methods and precisions
    for method in ("linear", "nearest"):
        r_method = gr.GaussianRegridder(pl, method=method)
        assert r_method.method == method
        for arr_in, prec, expected_dtype in [
            (vals64, "auto", np.float64),
            (vals32, "auto", np.float32),
            (vals64, "single", np.float32),
            (vals32, "double", np.float64),
        ]:
            out = r_method.convert(arr_in, precision=prec)
            ref, _ = gr.regularize_values(
                arr_in, pl=pl, missval=np.nan, method=method, precision=prec, fast=False
            )
            assert out.shape == (nlat, nlon)
            assert out.dtype == expected_dtype
            np.testing.assert_array_equal(out, ref)
            assert np.max(np.abs(out.astype(np.float64) - ref.astype(np.float64))) == 0.0

    # __call__ alias and per-call method override
    out_call = reg(vals64, method="nearest")
    ref_nn, _ = gr.regularize_values(vals64, pl=pl, missval=np.nan, method="nearest", fast=False)
    np.testing.assert_array_equal(out_call, ref_nn)

    # 3D batch (2, 3, total_points) and non-contiguous input
    batch3d = rng.standard_normal((2, 3, total_pts)).astype(np.float32)
    out3d_auto = reg.convert(batch3d)
    assert out3d_auto.shape == (2, 3, nlat, nlon)
    assert out3d_auto.dtype == np.float32

    out3d_double = reg.convert(batch3d, precision="double")
    assert out3d_double.shape == (2, 3, nlat, nlon)
    assert out3d_double.dtype == np.float64
    for i in range(2):
        for j in range(3):
            ref_slice, _ = gr.regularize_values(
                batch3d[i, j], pl=pl, missval=np.nan, method="linear", precision="double", fast=False
            )
            np.testing.assert_array_equal(out3d_double[i, j], ref_slice)
            np.testing.assert_array_equal(out3d_auto[i, j], ref_slice.astype(np.float32))

    # Non-contiguous 3D slice
    nc_wide = rng.standard_normal((2, 3, total_pts * 2))
    nc_view = nc_wide[:, :, ::2]
    assert not nc_view.flags["C_CONTIGUOUS"]
    out_nc = reg.convert(nc_view)
    out_c = reg.convert(np.ascontiguousarray(nc_view))
    np.testing.assert_array_equal(out_nc, out_c)

    # Zero-size leading dimension
    empty_batch = np.empty((0, total_pts), dtype=np.float64)
    out_empty = reg.convert(empty_batch)
    assert out_empty.shape == (0, nlat, nlon)
    assert out_empty.dtype == np.float64


@pytest.mark.parametrize("missval", [np.nan, 9.999e20])
def test_gaussian_regridder_missing_values_and_regional(missval):
    pl = np.array([4, 8, 4], dtype=np.int32)
    vals = np.array(
        [
            1.0, missval, 3.0, 4.0,
            missval, missval, missval, missval,
            missval, missval, missval, missval,
            missval, missval, missval, missval,
        ],
        dtype=np.float64,
    )
    reg = gr.GaussianRegridder(pl, nlon=8, missval=missval)
    out_lin = reg.convert(vals)
    ref_lin, _ = gr.regularize_values(vals, pl=pl, missval=missval, nlon=8, method="linear", fast=False)
    if np.isnan(missval):
        np.testing.assert_array_equal(np.isnan(out_lin), np.isnan(ref_lin))
        valid = ~np.isnan(ref_lin)
        np.testing.assert_array_equal(out_lin[valid], ref_lin[valid])
    else:
        np.testing.assert_array_equal(out_lin, ref_lin)

    # Per-call missval + method override
    out_nn = reg.convert(vals, missval=missval, method="nearest")
    ref_nn, _ = gr.regularize_values(vals, pl=pl, missval=missval, nlon=8, method="nearest", fast=False)
    if np.isnan(missval):
        np.testing.assert_array_equal(np.isnan(out_nn), np.isnan(ref_nn))
        valid = ~np.isnan(ref_nn)
        np.testing.assert_array_equal(out_nn[valid], ref_nn[valid])
    else:
        np.testing.assert_array_equal(out_nn, ref_nn)

    # Regional grid metadata
    pl_full = _make_n_grid_pl(32)
    pl_reg = np.array([_core.reduced_row(int(p), -10.0, 40.0)[0] for p in pl_full], dtype=np.int32)
    reg_sub = gr.GaussianRegridder(pl_reg, np=32, xfirst=-10.0, xlast=40.0)
    assert reg_sub.is_global is False
    assert reg_sub.nlon == _core.reduced_row(128, -10.0, 40.0)[0]


def test_gaussian_regridder_errors():
    pl = _make_o_grid_pl(16)
    reg = gr.GaussianRegridder(pl)

    # Constructor validation errors
    with pytest.raises(ValueError):
        gr.GaussianRegridder([])
    with pytest.raises(ValueError):
        gr.GaussianRegridder([4, 0, 4])
    with pytest.raises(ValueError):
        gr.GaussianRegridder([[4, 4]])
    with pytest.raises(ValueError):
        gr.GaussianRegridder(pl, nlon=0)
    with pytest.raises(ValueError):
        gr.GaussianRegridder(pl, method="cubic")

    # Convert validation errors
    with pytest.raises(ValueError):
        reg.convert(np.array(1.0))  # 0D
    with pytest.raises(ValueError):
        reg.convert(np.zeros(reg.total_points - 1))  # wrong last dim
    with pytest.raises(ValueError):
        reg.convert(np.zeros((2, reg.total_points + 1)))  # wrong last dim in batch
    with pytest.raises(ValueError):
        reg.convert(np.zeros(reg.total_points), precision="half")
    with pytest.raises(ValueError):
        reg.convert(np.zeros(reg.total_points), method="cubic")
