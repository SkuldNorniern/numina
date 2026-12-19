use super::scalar;
use crate::cpu::elementwise::{BinaryOp, UnaryOp};
use crate::cpu::matmul::Blocking;
use crate::cpu::num::{Num, Side};
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
fn zip(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    wide: impl Fn(__m256, __m256) -> __m256,
    tail: impl Fn(f32, f32) -> f32,
) {
    let n = out.len().min(a.len()).min(b.len());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps all three accesses inside their slices.
        unsafe {
            let x = _mm256_loadu_ps(a.as_ptr().add(i));
            let y = _mm256_loadu_ps(b.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), wide(x, y));
        }
        i += 8;
    }
    for j in i..n {
        out[j] = tail(a[j], b[j]);
    }
}

#[target_feature(enable = "avx2,fma")]
fn zip_splat(
    a: &[f32],
    s: f32,
    out: &mut [f32],
    wide: impl Fn(__m256, __m256) -> __m256,
    tail: impl Fn(f32, f32) -> f32,
) {
    let n = out.len().min(a.len());
    let y = _mm256_set1_ps(s);
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps both accesses inside their slices.
        unsafe {
            let x = _mm256_loadu_ps(a.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), wide(x, y));
        }
        i += 8;
    }
    for j in i..n {
        out[j] = tail(a[j], s);
    }
}

#[target_feature(enable = "avx2,fma")]
fn map(x: &[f32], out: &mut [f32], wide: impl Fn(__m256) -> __m256, tail: impl Fn(f32) -> f32) {
    let n = out.len().min(x.len());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps both accesses inside their slices.
        unsafe {
            let v = _mm256_loadu_ps(x.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), wide(v));
        }
        i += 8;
    }
    for j in i..n {
        out[j] = tail(x[j]);
    }
}

#[target_feature(enable = "avx2,fma")]
fn propagate_nan(a: __m256, b: __m256, picked: __m256) -> __m256 {
    let unordered = _mm256_cmp_ps::<_CMP_UNORD_Q>(a, b);
    _mm256_blendv_ps(picked, _mm256_add_ps(a, b), unordered)
}

#[target_feature(enable = "avx2,fma")]
fn vectors(op: BinaryOp, a: &[f32], b: &[f32], out: &mut [f32]) {
    let tail = |x, y| f32::binary(op, x, y);
    match op {
        BinaryOp::Add => zip(a, b, out, |x, y| _mm256_add_ps(x, y), tail),
        BinaryOp::Sub => zip(a, b, out, |x, y| _mm256_sub_ps(x, y), tail),
        BinaryOp::Mul => zip(a, b, out, |x, y| _mm256_mul_ps(x, y), tail),
        BinaryOp::Div => zip(a, b, out, |x, y| _mm256_div_ps(x, y), tail),
        BinaryOp::Maximum => zip(
            a,
            b,
            out,
            |x, y| propagate_nan(x, y, _mm256_max_ps(x, y)),
            tail,
        ),
        BinaryOp::Minimum => zip(
            a,
            b,
            out,
            |x, y| propagate_nan(x, y, _mm256_min_ps(x, y)),
            tail,
        ),
        BinaryOp::Pow => scalar::binary(op, Side::Slice(a), Side::Slice(b), out),
    }
}

#[target_feature(enable = "avx2,fma")]
fn by_scalar(op: BinaryOp, a: &[f32], s: f32, out: &mut [f32]) {
    let tail = |x, y| f32::binary(op, x, y);
    match op {
        BinaryOp::Add => zip_splat(a, s, out, |x, y| _mm256_add_ps(x, y), tail),
        BinaryOp::Sub => zip_splat(a, s, out, |x, y| _mm256_sub_ps(x, y), tail),
        BinaryOp::Mul => zip_splat(a, s, out, |x, y| _mm256_mul_ps(x, y), tail),
        BinaryOp::Div => zip_splat(a, s, out, |x, y| _mm256_div_ps(x, y), tail),
        BinaryOp::Maximum => {
            zip_splat(
                a,
                s,
                out,
                |x, y| propagate_nan(x, y, _mm256_max_ps(x, y)),
                tail,
            );
        }
        BinaryOp::Minimum => {
            zip_splat(
                a,
                s,
                out,
                |x, y| propagate_nan(x, y, _mm256_min_ps(x, y)),
                tail,
            );
        }
        BinaryOp::Pow => scalar::binary(op, Side::Slice(a), Side::Splat(s), out),
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn binary(op: BinaryOp, a: Side<'_, f32>, b: Side<'_, f32>, out: &mut [f32]) {
    match (a, b) {
        (Side::Slice(x), Side::Slice(y)) => vectors(op, x, y, out),
        (Side::Slice(x), Side::Splat(s)) => by_scalar(op, x, s, out),
        (Side::Splat(s), Side::Slice(y)) if matches!(op, BinaryOp::Add | BinaryOp::Mul) => {
            by_scalar(op, y, s, out);
        }
        _ => scalar::binary(op, a, b, out),
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn unary(op: UnaryOp, x: &[f32], out: &mut [f32]) {
    let tail = |v| f32::unary(op, v);
    match op {
        UnaryOp::Neg => map(x, out, |v| _mm256_xor_ps(v, _mm256_set1_ps(-0.0)), tail),
        UnaryOp::Abs => map(x, out, |v| _mm256_andnot_ps(_mm256_set1_ps(-0.0), v), tail),
        UnaryOp::Relu => map(
            x,
            out,
            |v| _mm256_andnot_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(v, _mm256_setzero_ps()), v),
            tail,
        ),
        UnaryOp::Sqrt => map(x, out, |v| _mm256_sqrt_ps(v), tail),
        _ => scalar::unary(op, x, out),
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn sum(x: &[f32]) -> f32 {
    let n = x.len();
    let (mut a0, mut a1, mut a2, mut a3) = (
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
        _mm256_setzero_ps(),
    );
    let mut i = 0;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n` keeps all four loads inside `x`.
        unsafe {
            let p = x.as_ptr().add(i);
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(p));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(p.add(8)));
            a2 = _mm256_add_ps(a2, _mm256_loadu_ps(p.add(16)));
            a3 = _mm256_add_ps(a3, _mm256_loadu_ps(p.add(24)));
        }
        i += 32;
    }
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps the load inside `x`.
        a0 = _mm256_add_ps(a0, unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) });
        i += 8;
    }
    let v = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let quad = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
    let pair = _mm_add_ps(quad, _mm_movehl_ps(quad, quad));
    let mut total = _mm_cvtss_f32(_mm_add_ss(pair, _mm_shuffle_ps::<1>(pair, pair)));
    for &v in &x[i..] {
        total += v;
    }
    total
}

#[target_feature(enable = "avx2,fma")]
fn extreme(
    x: &[f32],
    start: f32,
    wide: impl Fn(__m256, __m256) -> __m256,
    pick: impl Fn(f32, f32) -> f32,
) -> f32 {
    let n = x.len();
    let mut best = _mm256_set1_ps(start);
    let mut nan = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps the load inside `x`.
        let v = unsafe { _mm256_loadu_ps(x.as_ptr().add(i)) };
        nan = _mm256_or_ps(nan, _mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
        best = wide(best, v);
        i += 8;
    }
    if _mm256_movemask_ps(nan) != 0 {
        return f32::NAN;
    }
    let mut lanes = [0.0f32; 8];
    // SAFETY: `lanes` holds eight floats.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), best) };
    let mut result = start;
    for v in lanes.into_iter().chain(x[i..].iter().copied()) {
        if v.is_nan() {
            return f32::NAN;
        }
        result = pick(result, v);
    }
    result
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn max(x: &[f32]) -> f32 {
    extreme(
        x,
        f32::NEG_INFINITY,
        |a, b| _mm256_max_ps(a, b),
        |m, v| if v > m { v } else { m },
    )
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn min(x: &[f32]) -> f32 {
    extreme(
        x,
        f32::INFINITY,
        |a, b| _mm256_min_ps(a, b),
        |m, v| if v < m { v } else { m },
    )
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps the 16-byte load and 32-byte store inside the slices.
        unsafe {
            let h = _mm_loadu_si128(src.as_ptr().add(i).cast());
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtph_ps(h));
        }
        i += 8;
    }
    scalar::f16_to_f32(&src[i..n], &mut dst[i..n]);
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) fn f32_to_f16(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps the 32-byte load and 16-byte store inside the slices.
        unsafe {
            let v = _mm256_loadu_ps(src.as_ptr().add(i));
            let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
            _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), h);
        }
        i += 8;
    }
    scalar::f32_to_f16(&src[i..n], &mut dst[i..n]);
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn bf16_to_f32(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps the 16-byte load and 32-byte store inside the slices.
        unsafe {
            let h = _mm_loadu_si128(src.as_ptr().add(i).cast());
            let wide = _mm256_slli_epi32::<16>(_mm256_cvtepu16_epi32(h));
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_castsi256_ps(wide));
        }
        i += 8;
    }
    scalar::bf16_to_f32(&src[i..n], &mut dst[i..n]);
}

#[target_feature(enable = "avx2,fma")]
pub(super) fn f32_to_bf16(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` keeps the 32-byte load and 16-byte store inside the slices.
        unsafe {
            let v = _mm256_loadu_ps(src.as_ptr().add(i));
            let bits = _mm256_castps_si256(v);
            let odd = _mm256_and_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(1));
            let biased = _mm256_add_epi32(_mm256_add_epi32(bits, _mm256_set1_epi32(0x7fff)), odd);
            let rounded = _mm256_srli_epi32::<16>(biased);
            let quiet = _mm256_or_si256(_mm256_srli_epi32::<16>(bits), _mm256_set1_epi32(0x40));
            let nan = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_UNORD_Q>(v, v));
            let merged = _mm256_blendv_epi8(rounded, quiet, nan);
            let packed = _mm256_packus_epi32(merged, merged);
            let ordered = _mm256_permute4x64_epi64::<0b1000>(packed);
            _mm_storeu_si128(
                dst.as_mut_ptr().add(i).cast(),
                _mm256_castsi256_si128(ordered),
            );
        }
        i += 8;
    }
    scalar::f32_to_bf16(&src[i..n], &mut dst[i..n]);
}

/// # Safety
/// AVX2 and FMA must be available. `a` holds `kc * 6` values, `b` holds `kc * 16` values and
/// `c` addresses a `6 x 16` tile with row stride `ldc`.
#[target_feature(enable = "avx2,fma")]
unsafe fn micro_6x16(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize) {
    let mut acc = [_mm256_setzero_ps(); 12];
    for p in 0..kc {
        // SAFETY: `p < kc` keeps the reads inside the packed panels.
        let (b0, b1) = unsafe {
            let bp = b.add(p * 16);
            (_mm256_loadu_ps(bp), _mm256_loadu_ps(bp.add(8)))
        };
        for i in 0..6 {
            // SAFETY: `p * 6 + i < kc * 6`.
            let x = _mm256_set1_ps(unsafe { *a.add(p * 6 + i) });
            acc[2 * i] = _mm256_fmadd_ps(x, b0, acc[2 * i]);
            acc[2 * i + 1] = _mm256_fmadd_ps(x, b1, acc[2 * i + 1]);
        }
    }
    for i in 0..6 {
        // SAFETY: the tile rows and columns lie inside `c`.
        unsafe {
            let row = c.add(i * ldc);
            _mm256_storeu_ps(row, _mm256_add_ps(_mm256_loadu_ps(row), acc[2 * i]));
            _mm256_storeu_ps(
                row.add(8),
                _mm256_add_ps(_mm256_loadu_ps(row.add(8)), acc[2 * i + 1]),
            );
        }
    }
}

/// # Safety
/// AVX2 and FMA must be available.
pub(super) unsafe fn blocking() -> Blocking<f32> {
    Blocking {
        mr: 6,
        nr: 16,
        mc: 96,
        kc: 256,
        nc: 2048,
        micro: micro_6x16,
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Level, level};
    use super::*;
    use crate::cpu::matmul::gemm;

    pub(in crate::cpu::simd) fn avx2() -> bool {
        level() == Level::Avx2
    }

    pub(in crate::cpu::simd) fn samples(seed: u32, n: usize) -> Vec<f32> {
        let specials = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
            1e-45,
            3.4e38,
        ];
        let mut state = seed;
        (0..n)
            .map(|i| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                match i % 5 {
                    0 => specials[(state >> 8) as usize % specials.len()],
                    1 => f32::from_bits(state),
                    _ => ((state >> 8) % 2001) as f32 / 100.0 - 10.0,
                }
            })
            .collect()
    }

    pub(in crate::cpu::simd) fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
    }

    const BINARY: [BinaryOp; 7] = [
        BinaryOp::Add,
        BinaryOp::Sub,
        BinaryOp::Mul,
        BinaryOp::Div,
        BinaryOp::Maximum,
        BinaryOp::Minimum,
        BinaryOp::Pow,
    ];

    #[test]
    fn binary_matches_scalar_exactly() {
        if !avx2() {
            return;
        }
        for n in [0, 1, 7, 8, 9, 31, 64, 67] {
            let a = samples(1, n);
            let b = samples(2, n);
            for op in BINARY {
                let (mut got, mut want) = (vec![0.0; n], vec![0.0; n]);
                let sides = [
                    (Side::Slice(&a[..]), Side::Slice(&b[..])),
                    (
                        Side::Slice(&a[..]),
                        Side::Splat(b.first().copied().unwrap_or(2.5)),
                    ),
                    (
                        Side::Splat(a.first().copied().unwrap_or(-3.0)),
                        Side::Slice(&b[..]),
                    ),
                ];
                for (x, y) in sides {
                    // SAFETY: `avx2()` confirmed AVX2 and FMA.
                    unsafe { binary(op, x, y, &mut got) };
                    scalar::binary(op, x, y, &mut want);
                    assert!(same(&got, &want), "{op:?} n={n}");
                }
            }
        }
    }

    #[test]
    fn unary_matches_scalar_exactly() {
        if !avx2() {
            return;
        }
        for n in [0, 5, 8, 13, 70] {
            let x = samples(3, n);
            for op in [
                UnaryOp::Neg,
                UnaryOp::Abs,
                UnaryOp::Relu,
                UnaryOp::Sqrt,
                UnaryOp::Exp,
            ] {
                let (mut got, mut want) = (vec![0.0; n], vec![0.0; n]);
                // SAFETY: `avx2()` confirmed AVX2 and FMA.
                unsafe { unary(op, &x, &mut got) };
                scalar::unary(op, &x, &mut want);
                assert!(same(&got, &want), "{op:?} n={n}");
            }
        }
    }

    #[test]
    fn reductions_match_scalar() {
        if !avx2() {
            return;
        }
        for n in [0, 1, 7, 8, 9, 31, 32, 33, 100, 257] {
            let finite: Vec<f32> = samples(7, n)
                .into_iter()
                .map(|v| {
                    if v.is_finite() && v.abs() < 1e6 {
                        v
                    } else {
                        0.5
                    }
                })
                .collect();
            // SAFETY: `avx2()` confirmed AVX2 and FMA.
            unsafe {
                assert_eq!(
                    sum(&finite).to_bits(),
                    scalar::sum_f32(&finite).to_bits(),
                    "n={n}"
                );
                assert_eq!(max(&finite), scalar::max_f32(&finite), "n={n}");
                assert_eq!(min(&finite), scalar::min_f32(&finite), "n={n}");
            }
            let mut dirty = finite.clone();
            if let Some(last) = dirty.last_mut() {
                *last = f32::NAN;
                // SAFETY: `avx2()` confirmed AVX2 and FMA.
                unsafe {
                    assert!(max(&dirty).is_nan() && min(&dirty).is_nan());
                }
            }
        }
    }

    #[test]
    fn gemm_matches_scalar_blocking() {
        if !avx2() {
            return;
        }
        for &(m, n, k) in &[
            (1, 1, 1),
            (7, 17, 5),
            (6, 16, 256),
            (33, 65, 129),
            (100, 40, 300),
        ] {
            let a: Vec<f32> = samples(11, m * k)
                .iter()
                .map(|v| (v % 4.0).abs() - 2.0)
                .map(|v| if v.is_nan() { 1.0 } else { v })
                .collect();
            let b: Vec<f32> = samples(12, k * n)
                .iter()
                .map(|v| (v % 4.0).abs() - 2.0)
                .map(|v| if v.is_nan() { 1.0 } else { v })
                .collect();
            let mut want = vec![0.0f32; m * n];
            gemm((m, n, k), &a, &b, &mut want, &Blocking::scalar());
            let mut got = vec![0.0f32; m * n];
            // SAFETY: `avx2()` confirmed AVX2 and FMA.
            gemm((m, n, k), &a, &b, &mut got, &unsafe { blocking() });
            for (g, w) in got.iter().zip(&want) {
                assert!(
                    (g - w).abs() <= 1e-3 * (1.0 + w.abs()),
                    "{m}x{n}x{k}: {g} vs {w}"
                );
            }
        }
    }

    fn f16c() -> bool {
        avx2() && is_x86_feature_detected!("f16c")
    }

    #[test]
    fn half_conversions_match_scalar() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        let mut wide_scalar = vec![0.0f32; all.len()];
        scalar::f16_to_f32(&all, &mut wide_scalar);
        if f16c() {
            let mut wide = vec![0.0f32; all.len()];
            // SAFETY: `f16c()` confirmed AVX2, FMA and F16C.
            unsafe { f16_to_f32(&all, &mut wide) };
            assert!(same(&wide, &wide_scalar));
            let mut back = vec![0u16; all.len()];
            let mut back_scalar = vec![0u16; all.len()];
            // SAFETY: `f16c()` confirmed AVX2, FMA and F16C.
            unsafe { f32_to_f16(&wide_scalar, &mut back) };
            scalar::f32_to_f16(&wide_scalar, &mut back_scalar);
            for ((&b, &s), &orig) in back.iter().zip(&back_scalar).zip(&all) {
                let nan = orig & 0x7fff > 0x7c00;
                assert!(b == s || nan, "{orig:#06x}: {b:#06x} vs {s:#06x}");
                assert_eq!(b == orig, s == orig);
            }
            let mut probe = samples(21, 40_000);
            probe.extend((0..20_000u32).map(|i| f32::from_bits(0x3880_0000 + i * 4099)));
            let mut got = vec![0u16; probe.len()];
            let mut want = vec![0u16; probe.len()];
            // SAFETY: `f16c()` confirmed AVX2, FMA and F16C.
            unsafe { f32_to_f16(&probe, &mut got) };
            scalar::f32_to_f16(&probe, &mut want);
            for ((g, w), v) in got.iter().zip(&want).zip(&probe) {
                assert!(g == w || v.is_nan(), "{v:e}: {g:#06x} vs {w:#06x}");
            }
        }
        if avx2() {
            let mut wide = vec![0.0f32; all.len()];
            let mut want = vec![0.0f32; all.len()];
            // SAFETY: `avx2()` confirmed AVX2 and FMA.
            unsafe { bf16_to_f32(&all, &mut wide) };
            scalar::bf16_to_f32(&all, &mut want);
            assert!(same(&wide, &want));
            let mut probe = samples(22, 50_001);
            probe.extend((0..all.len()).map(|i| f32::from_bits((i as u32) << 16 | 0x8000)));
            probe.extend((0..all.len()).map(|i| f32::from_bits((i as u32) << 16 | 0x7fff)));
            let mut got = vec![0u16; probe.len()];
            let mut want = vec![0u16; probe.len()];
            // SAFETY: `avx2()` confirmed AVX2 and FMA.
            unsafe { f32_to_bf16(&probe, &mut got) };
            scalar::f32_to_bf16(&probe, &mut want);
            for ((g, w), v) in got.iter().zip(&want).zip(&probe) {
                assert!(g == w || v.is_nan(), "{v:e}: {g:#06x} vs {w:#06x}");
            }
        }
    }
}
