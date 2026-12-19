use super::scalar;
use crate::cpu::elementwise::{BinaryOp, UnaryOp};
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

#[cfg(test)]
mod tests {
    use super::super::{Level, level};
    use super::*;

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
}
