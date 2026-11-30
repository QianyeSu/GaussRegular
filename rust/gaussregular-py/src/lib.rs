//! PyO3 bindings exposing `gaussregular._core` backed by `gaussregular-core`.

use gaussregular_core::{
    infer_nlon as rs_infer_nlon, is_global as rs_is_global, reduced_row as rs_reduced_row,
    regularize_batch_into, regularize_values_into, Scalar, PAR_WORK_THRESHOLD,
};
use numpy::{
    Element, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

#[inline]
fn maybe_detach<F, R>(py: Python<'_>, work_elems: usize, f: F) -> R
where
    F: FnOnce() -> R + Send,
    R: Send,
{
    if work_elems >= PAR_WORK_THRESHOLD {
        py.detach(f)
    } else {
        f()
    }
}

enum ContigSeq<'py, T: Element> {
    Borrowed(PyReadonlyArrayDyn<'py, T>),
    Owned(Vec<T>),
}

impl<'py, T: Element + Copy> ContigSeq<'py, T> {
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Borrowed(arr) => arr.as_slice().expect("validated contiguous array"),
            Self::Owned(vec) => vec.as_slice(),
        }
    }
}

enum NumericInput<'py> {
    F32(ContigSeq<'py, f32>),
    F64(ContigSeq<'py, f64>),
}

fn extract_pl<'py>(
    py: Python<'py>,
    pl_obj: &Bound<'py, PyAny>,
    non_empty_msg: Option<&str>,
) -> PyResult<ContigSeq<'py, i32>> {
    if let Ok(arr) = pl_obj.extract::<PyReadonlyArrayDyn<'py, i32>>() {
        if arr.ndim() != 1 {
            return Err(PyValueError::new_err("pl must be 1D int32 array"));
        }
        if let Some(msg) = non_empty_msg {
            if arr.len() == 0 {
                return Err(PyValueError::new_err(msg.to_string()));
            }
        }
        if arr.as_slice().is_ok() {
            return Ok(ContigSeq::Borrowed(arr));
        }
        return Ok(ContigSeq::Owned(arr.as_array().iter().copied().collect()));
    }

    if let Ok(untyped) = pl_obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != 1 {
            return Err(PyValueError::new_err("pl must be 1D int32 array"));
        }
    }

    let np = py.import("numpy")?;
    let int32_dtype = np.getattr("int32")?;
    let arr_obj = np.call_method1("ascontiguousarray", (pl_obj, int32_dtype))?;
    let arr: PyReadonlyArrayDyn<'py, i32> = arr_obj.extract()?;
    if arr.ndim() != 1 {
        return Err(PyValueError::new_err(
            non_empty_msg
                .unwrap_or("pl must be 1D int32 array")
                .to_string(),
        ));
    }
    if let Some(msg) = non_empty_msg {
        if arr.len() == 0 {
            return Err(PyValueError::new_err(msg.to_string()));
        }
    }
    Ok(ContigSeq::Owned(arr.as_array().iter().copied().collect()))
}

fn extract_values<'py>(
    py: Python<'py>,
    values_obj: &Bound<'py, PyAny>,
    expected_ndim: usize,
    ndim_err: &str,
) -> PyResult<(NumericInput<'py>, Vec<usize>, bool)> {
    if let Ok(arr32) = values_obj.extract::<PyReadonlyArrayDyn<'py, f32>>() {
        if arr32.ndim() != expected_ndim {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        let shape = arr32.shape().to_vec();
        let seq = if arr32.as_slice().is_ok() {
            ContigSeq::Borrowed(arr32)
        } else {
            ContigSeq::Owned(arr32.as_array().iter().copied().collect())
        };
        return Ok((NumericInput::F32(seq), shape, true));
    }

    if let Ok(arr64) = values_obj.extract::<PyReadonlyArrayDyn<'py, f64>>() {
        if arr64.ndim() != expected_ndim {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
        let shape = arr64.shape().to_vec();
        let seq = if arr64.as_slice().is_ok() {
            ContigSeq::Borrowed(arr64)
        } else {
            ContigSeq::Owned(arr64.as_array().iter().copied().collect())
        };
        return Ok((NumericInput::F64(seq), shape, false));
    }

    if let Ok(untyped) = values_obj.cast::<PyUntypedArray>() {
        if untyped.ndim() != expected_ndim {
            return Err(PyValueError::new_err(ndim_err.to_string()));
        }
    }

    let np = py.import("numpy")?;
    let float64_dtype = np.getattr("float64")?;
    let arr_obj = np.call_method1("ascontiguousarray", (values_obj, float64_dtype))?;
    let arr64: PyReadonlyArrayDyn<'py, f64> = arr_obj.extract()?;
    if arr64.ndim() != expected_ndim {
        return Err(PyValueError::new_err(ndim_err.to_string()));
    }
    let shape = arr64.shape().to_vec();
    let owned = if let Ok(s) = arr64.as_slice() {
        s.to_vec()
    } else {
        arr64.as_array().iter().copied().collect()
    };
    Ok((NumericInput::F64(ContigSeq::Owned(owned)), shape, false))
}

fn dispatch_single<'py, In: Scalar, Out: Scalar + Element>(
    py: Python<'py>,
    values: &[In],
    pl: &[i32],
    missval: f64,
    nearest: bool,
    nlon: usize,
    fast: bool,
) -> PyResult<Py<PyAny>> {
    let nlat = pl.len();
    let total_out = nlat
        .checked_mul(nlon)
        .ok_or_else(|| PyValueError::new_err("output shape overflows"))?;
    let out_arr = unsafe { PyArray2::<Out>::new(py, [nlat, nlon], false) };
    let out_slice = unsafe {
        out_arr
            .as_slice_mut()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    };
    maybe_detach(py, total_out, || {
        regularize_values_into(values, pl, missval, nearest, nlon, fast, out_slice)
    })
    .map_err(PyValueError::new_err)?;
    Ok(out_arr.into_any().unbind())
}

fn dispatch_batch<'py, In: Scalar, Out: Scalar + Element>(
    py: Python<'py>,
    values: &[In],
    batch: usize,
    pl: &[i32],
    missval: f64,
    nearest: bool,
    nlon: usize,
    fast: bool,
) -> PyResult<Py<PyAny>> {
    let nlat = pl.len();
    let total_out = batch
        .checked_mul(nlat)
        .and_then(|v| v.checked_mul(nlon))
        .ok_or_else(|| PyValueError::new_err("output shape overflows"))?;
    let out_arr = unsafe { PyArray3::<Out>::new(py, [batch, nlat, nlon], false) };
    let out_slice = unsafe {
        out_arr
            .as_slice_mut()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?
    };
    maybe_detach(py, total_out, || {
        regularize_batch_into(values, batch, pl, missval, nearest, nlon, fast, out_slice)
    })
    .map_err(PyValueError::new_err)?;
    Ok(out_arr.into_any().unbind())
}

#[pyfunction]
#[pyo3(signature = (pl, xfirst, xlast))]
fn reduced_row(pl: i64, xfirst: f64, xlast: f64) -> PyResult<(i64, i64, i64)> {
    rs_reduced_row(pl, xfirst, xlast).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (np, pl, xfirst, xlast))]
fn is_global<'py>(
    py: Python<'py>,
    np: i32,
    pl: &Bound<'py, PyAny>,
    xfirst: f64,
    xlast: f64,
) -> PyResult<bool> {
    let pl_seq = extract_pl(py, pl, Some("pl must be a 1D non-empty int32 array"))?;
    rs_is_global(np, pl_seq.as_slice(), xfirst, xlast).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (pl, np, xfirst, xlast))]
fn infer_nlon<'py>(
    py: Python<'py>,
    pl: &Bound<'py, PyAny>,
    np: i32,
    xfirst: f64,
    xlast: f64,
) -> PyResult<i32> {
    let pl_seq = extract_pl(py, pl, Some("pl must be a 1D non-empty int32 array"))?;
    rs_infer_nlon(pl_seq.as_slice(), np, xfirst, xlast).map_err(PyValueError::new_err)
}

#[pyfunction]
#[pyo3(signature = (values, pl, missval, nearest, nlon, fast=None, output_double=None))]
fn regularize_values<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    missval: f64,
    nearest: &Bound<'py, PyAny>,
    nlon: isize,
    fast: Option<&Bound<'py, PyAny>>,
    output_double: Option<bool>,
) -> PyResult<Py<PyAny>> {
    let nearest_flag = nearest.is_truthy()?;
    let fast_flag = match fast {
        Some(obj) => obj.is_truthy()?,
        None => false,
    };

    let (vals, _shape, is_f32_input) =
        extract_values(py, values, 1, "values must be 1D numeric array")?;
    let pl_seq = extract_pl(py, pl, None)?;
    if nlon <= 0 {
        return Err(PyValueError::new_err("nlon must be positive"));
    }
    let nlon_usize = nlon as usize;
    let out_f64 = output_double.unwrap_or(!is_f32_input);

    match (&vals, out_f64) {
        (NumericInput::F32(seq), false) => dispatch_single::<f32, f32>(
            py,
            seq.as_slice(),
            pl_seq.as_slice(),
            missval,
            nearest_flag,
            nlon_usize,
            fast_flag,
        ),
        (NumericInput::F32(seq), true) => dispatch_single::<f32, f64>(
            py,
            seq.as_slice(),
            pl_seq.as_slice(),
            missval,
            nearest_flag,
            nlon_usize,
            fast_flag,
        ),
        (NumericInput::F64(seq), false) => dispatch_single::<f64, f32>(
            py,
            seq.as_slice(),
            pl_seq.as_slice(),
            missval,
            nearest_flag,
            nlon_usize,
            fast_flag,
        ),
        (NumericInput::F64(seq), true) => dispatch_single::<f64, f64>(
            py,
            seq.as_slice(),
            pl_seq.as_slice(),
            missval,
            nearest_flag,
            nlon_usize,
            fast_flag,
        ),
    }
}

#[pyfunction]
#[pyo3(signature = (values, pl, missval, nearest, nlon, fast=None, output_double=None))]
fn regularize_values_batch<'py>(
    py: Python<'py>,
    values: &Bound<'py, PyAny>,
    pl: &Bound<'py, PyAny>,
    missval: f64,
    nearest: &Bound<'py, PyAny>,
    nlon: isize,
    fast: Option<&Bound<'py, PyAny>>,
    output_double: Option<bool>,
) -> PyResult<Py<PyAny>> {
    let nearest_flag = nearest.is_truthy()?;
    let fast_flag = match fast {
        Some(obj) => obj.is_truthy()?,
        None => false,
    };

    let (vals, shape, is_f32_input) =
        extract_values(py, values, 2, "values must be 2D numeric array")?;
    let pl_seq = extract_pl(py, pl, None)?;
    if nlon <= 0 {
        return Err(PyValueError::new_err("nlon must be positive"));
    }
    let batch = shape[0];
    let nlon_usize = nlon as usize;
    let out_f64 = output_double.unwrap_or(!is_f32_input);

    match (&vals, out_f64) {
        (NumericInput::F32(seq), false) => dispatch_batch::<f32, f32>(
            py,
            seq.as_slice(),
            batch,
            pl_seq.as_slice(),
            missval,
            nearest_flag,
            nlon_usize,
            fast_flag,
        ),
        (NumericInput::F32(seq), true) => dispatch_batch::<f32, f64>(
            py,
            seq.as_slice(),
            batch,
            pl_seq.as_slice(),
            missval,
            nearest_flag,
            nlon_usize,
            fast_flag,
        ),
        (NumericInput::F64(seq), false) => dispatch_batch::<f64, f32>(
            py,
            seq.as_slice(),
            batch,
            pl_seq.as_slice(),
            missval,
            nearest_flag,
            nlon_usize,
            fast_flag,
        ),
        (NumericInput::F64(seq), true) => dispatch_batch::<f64, f64>(
            py,
            seq.as_slice(),
            batch,
            pl_seq.as_slice(),
            missval,
            nearest_flag,
            nlon_usize,
            fast_flag,
        ),
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_function(wrap_pyfunction!(regularize_values_batch, m)?)?;
    m.add_function(wrap_pyfunction!(regularize_values, m)?)?;
    m.add_function(wrap_pyfunction!(reduced_row, m)?)?;
    m.add_function(wrap_pyfunction!(is_global, m)?)?;
    m.add_function(wrap_pyfunction!(infer_nlon, m)?)?;
    Ok(())
}
