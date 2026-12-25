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
    regularize_values_into(
        &vals_f32,
        &pl,
        f64::NAN,
        false,
        nlon,
        true,
        &mut out_f32_to_f64,
    )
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
    let vals_nan = vec![
        1.0,
        f64::NAN,
        3.0,
        4.0,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
    ];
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
    regularize_batch_into(
        &vals,
        batch,
        &pl,
        f64::NAN,
        false,
        nlon,
        true,
        &mut out_batch,
    )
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
        regularize_values_into(&[1.0; 3], &[4], f64::NAN, false, 8, true, &mut out[..8]).is_err()
    );
}

#[test]
fn test_regularize_batch_with_offsets_into_matches_batch_and_validates() {
    let pl = make_synthetic_pl(32);
    let grid = GridOffsets::from_pl(&pl).unwrap();
    let sum_pl = grid.sum_pl();
    let nlat = grid.nlat();
    let nlon = pl[32] as usize;
    assert_eq!(nlat, pl.len());
    for (j, &p) in pl.iter().enumerate() {
        assert_eq!(grid.row_len(j), p as usize);
    }

    let batch = 10;
    let vals_f32: Vec<f32> = (0..batch * sum_pl)
        .map(|i| ((i % 73) as f32) * 0.125 - 2.5)
        .collect();

    for nearest in [false, true] {
        for fast in [true, false] {
            let mut out_offsets = vec![0.0_f64; batch * nlat * nlon];
            let mut out_ref = vec![0.0_f64; batch * nlat * nlon];
            regularize_batch_with_offsets_into(
                &grid,
                &vals_f32,
                batch,
                f64::NAN,
                nearest,
                nlon,
                fast,
                &mut out_offsets,
            )
            .unwrap();
            regularize_batch_into(
                &vals_f32,
                batch,
                &pl,
                f64::NAN,
                nearest,
                nlon,
                fast,
                &mut out_ref,
            )
            .unwrap();
            assert_eq!(out_offsets, out_ref);
        }
    }

    // Zero batch succeeds as a no-op
    let mut empty_out: Vec<f64> = Vec::new();
    regularize_batch_with_offsets_into(
        &grid,
        &Vec::<f64>::new(),
        0,
        f64::NAN,
        false,
        nlon,
        false,
        &mut empty_out,
    )
    .unwrap();

    // Validation failures
    assert!(regularize_batch_with_offsets_into(
        &grid,
        &vals_f32,
        batch,
        f64::NAN,
        false,
        0,
        false,
        &mut empty_out,
    )
    .is_err());
    let mut small_out = vec![0.0_f64; 4];
    assert!(regularize_batch_with_offsets_into(
        &grid,
        &vals_f32[..sum_pl - 1],
        1,
        f64::NAN,
        false,
        nlon,
        false,
        &mut small_out,
    )
    .is_err());
    assert!(regularize_batch_with_offsets_into(
        &grid,
        &vals_f32[..sum_pl],
        1,
        f64::NAN,
        false,
        nlon,
        false,
        &mut small_out,
    )
    .is_err());
}
