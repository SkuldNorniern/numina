use super::scalar;
use crate::cpu::elementwise::{BinaryOp, UnaryOp};
use crate::cpu::matmul::Blocking;
use crate::cpu::num::{Num, Side};
use std::arch::aarch64::*;

#[target_feature(enable = "neon")]
fn zip(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    wide: impl Fn(float32x4_t, float32x4_t) -> float32x4_t,
    tail: impl Fn(f32, f32) -> f32,
) {
    let n = out.len().min(a.len()).min(b.len());
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` keeps all three accesses inside their slices.
        unsafe {
            let x = vld1q_f32(a.as_ptr().add(i));
            let y = vld1q_f32(b.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), wide(x, y));
        }
        i += 4;
    }
    for j in i..n {
        out[j] = tail(a[j], b[j]);
    }
}

#[target_feature(enable = "neon")]
fn zip_splat(
    a: &[f32],
    s: f32,
    out: &mut [f32],
    wide: impl Fn(float32x4_t, float32x4_t) -> float32x4_t,
    tail: impl Fn(f32, f32) -> f32,
) {
    let n = out.len().min(a.len());
    let y = vdupq_n_f32(s);
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` keeps both accesses inside their slices.
        unsafe {
            let x = vld1q_f32(a.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), wide(x, y));
        }
        i += 4;
    }
    for j in i..n {
        out[j] = tail(a[j], s);
    }
}

#[target_feature(enable = "neon")]
fn map(
    x: &[f32],
    out: &mut [f32],
    wide: impl Fn(float32x4_t) -> float32x4_t,
    tail: impl Fn(f32) -> f32,
) {
    let n = out.len().min(x.len());
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` keeps both accesses inside their slices.
        unsafe {
            let v = vld1q_f32(x.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), wide(v));
        }
        i += 4;
    }
    for j in i..n {
        out[j] = tail(x[j]);
    }
}

#[target_feature(enable = "neon")]
fn larger(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    let picked = vbslq_f32(vcgtq_f32(a, b), a, b);
    propagate_nan(a, b, picked)
}

#[target_feature(enable = "neon")]
fn smaller(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    let picked = vbslq_f32(vcltq_f32(a, b), a, b);
    propagate_nan(a, b, picked)
}

#[target_feature(enable = "neon")]
fn propagate_nan(a: float32x4_t, b: float32x4_t, picked: float32x4_t) -> float32x4_t {
    let ordered = vandq_u32(vceqq_f32(a, a), vceqq_f32(b, b));
    vbslq_f32(ordered, picked, vaddq_f32(a, b))
}

#[target_feature(enable = "neon")]
fn vectors(op: BinaryOp, a: &[f32], b: &[f32], out: &mut [f32]) {
    let tail = |x, y| f32::binary(op, x, y);
    match op {
        BinaryOp::Add => zip(a, b, out, |x, y| vaddq_f32(x, y), tail),
        BinaryOp::Sub => zip(a, b, out, |x, y| vsubq_f32(x, y), tail),
        BinaryOp::Mul => zip(a, b, out, |x, y| vmulq_f32(x, y), tail),
        BinaryOp::Div => zip(a, b, out, |x, y| vdivq_f32(x, y), tail),
        BinaryOp::Maximum => zip(a, b, out, |x, y| larger(x, y), tail),
        BinaryOp::Minimum => zip(a, b, out, |x, y| smaller(x, y), tail),
        BinaryOp::Pow => scalar::binary(op, Side::Slice(a), Side::Slice(b), out),
    }
}

#[target_feature(enable = "neon")]
fn by_scalar(op: BinaryOp, a: &[f32], s: f32, out: &mut [f32]) {
    let tail = |x, y| f32::binary(op, x, y);
    match op {
        BinaryOp::Add => zip_splat(a, s, out, |x, y| vaddq_f32(x, y), tail),
        BinaryOp::Sub => zip_splat(a, s, out, |x, y| vsubq_f32(x, y), tail),
        BinaryOp::Mul => zip_splat(a, s, out, |x, y| vmulq_f32(x, y), tail),
        BinaryOp::Div => zip_splat(a, s, out, |x, y| vdivq_f32(x, y), tail),
        BinaryOp::Maximum => zip_splat(a, s, out, |x, y| larger(x, y), tail),
        BinaryOp::Minimum => zip_splat(a, s, out, |x, y| smaller(x, y), tail),
        BinaryOp::Pow => scalar::binary(op, Side::Slice(a), Side::Splat(s), out),
    }
}

#[target_feature(enable = "neon")]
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

#[target_feature(enable = "neon")]
pub(super) fn unary(op: UnaryOp, x: &[f32], out: &mut [f32]) {
    let tail = |v| f32::unary(op, v);
    match op {
        UnaryOp::Neg => map(x, out, |v| vnegq_f32(v), tail),
        UnaryOp::Abs => map(x, out, |v| vabsq_f32(v), tail),
        UnaryOp::Relu => map(
            x,
            out,
            |v| {
                let negative = vcltq_f32(v, vdupq_n_f32(0.0));
                vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(v), negative))
            },
            tail,
        ),
        UnaryOp::Sqrt => map(x, out, |v| vsqrtq_f32(v), tail),
        _ => scalar::unary(op, x, out),
    }
}

#[target_feature(enable = "neon")]
pub(super) fn sum(x: &[f32]) -> f32 {
    let n = x.len();
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut i = 0;
    while i + 16 <= n {
        for (k, a) in acc.iter_mut().enumerate() {
            // SAFETY: `i + 16 <= n` keeps every load inside `x`.
            *a = vaddq_f32(*a, unsafe { vld1q_f32(x.as_ptr().add(i + 4 * k)) });
        }
        i += 16;
    }
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` keeps the load inside `x`.
        acc[0] = vaddq_f32(acc[0], unsafe { vld1q_f32(x.as_ptr().add(i)) });
        i += 4;
    }
    let v = vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3]));
    let mut total = vaddvq_f32(v);
    for &t in &x[i..] {
        total += t;
    }
    total
}

#[target_feature(enable = "neon")]
fn extreme(
    x: &[f32],
    start: f32,
    wide: impl Fn(float32x4_t, float32x4_t) -> float32x4_t,
    across: impl Fn(float32x4_t) -> f32,
    pick: impl Fn(f32, f32) -> f32,
) -> f32 {
    let n = x.len();
    let mut best = vdupq_n_f32(start);
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: `i + 4 <= n` keeps the load inside `x`.
        best = wide(best, unsafe { vld1q_f32(x.as_ptr().add(i)) });
        i += 4;
    }
    let mut result = across(best);
    for &v in &x[i..] {
        if v.is_nan() {
            return f32::NAN;
        }
        result = pick(result, v);
    }
    result
}

#[target_feature(enable = "neon")]
pub(super) fn max(x: &[f32]) -> f32 {
    extreme(
        x,
        f32::NEG_INFINITY,
        |a, b| vmaxq_f32(a, b),
        |v| vmaxvq_f32(v),
        |m, v| if v > m { v } else { m },
    )
}

#[target_feature(enable = "neon")]
pub(super) fn min(x: &[f32]) -> f32 {
    extreme(
        x,
        f32::INFINITY,
        |a, b| vminq_f32(a, b),
        |v| vminvq_f32(v),
        |m, v| if v < m { v } else { m },
    )
}

#[target_feature(enable = "neon")]
fn rank_one<const LANE: i32>(acc: &mut [float32x4_t; 3], a: float32x4_t, b: &[float32x4_t; 3]) {
    for (slot, &col) in acc.iter_mut().zip(b) {
        *slot = vfmaq_laneq_f32::<LANE>(*slot, col, a);
    }
}

/// # Safety
/// NEON must be available. `a` holds `kc * 8` values, `b` holds `kc * 12` values and `c`
/// addresses an `8 x 12` tile with row stride `ldc`.
#[target_feature(enable = "neon")]
unsafe fn micro_8x12(kc: usize, a: *const f32, b: *const f32, c: *mut f32, ldc: usize) {
    let mut acc = [[vdupq_n_f32(0.0); 3]; 8];
    for p in 0..kc {
        // SAFETY: `p < kc` keeps the reads inside the packed panels.
        let (cols, lo, hi) = unsafe {
            let bp = b.add(p * 12);
            let ap = a.add(p * 8);
            (
                [vld1q_f32(bp), vld1q_f32(bp.add(4)), vld1q_f32(bp.add(8))],
                vld1q_f32(ap),
                vld1q_f32(ap.add(4)),
            )
        };
        rank_one::<0>(&mut acc[0], lo, &cols);
        rank_one::<1>(&mut acc[1], lo, &cols);
        rank_one::<2>(&mut acc[2], lo, &cols);
        rank_one::<3>(&mut acc[3], lo, &cols);
        rank_one::<0>(&mut acc[4], hi, &cols);
        rank_one::<1>(&mut acc[5], hi, &cols);
        rank_one::<2>(&mut acc[6], hi, &cols);
        rank_one::<3>(&mut acc[7], hi, &cols);
    }
    for (i, row) in acc.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            // SAFETY: the tile rows and columns lie inside `c`.
            unsafe {
                let at = c.add(i * ldc + 4 * j);
                vst1q_f32(at, vaddq_f32(vld1q_f32(at), v));
            }
        }
    }
}

/// # Safety
/// NEON must be available.
pub(super) unsafe fn blocking() -> Blocking<f32> {
    Blocking {
        mr: 8,
        nr: 12,
        mc: 96,
        kc: 256,
        nc: 2016,
        micro: micro_8x12,
    }
}

#[cfg(test)]
mod tests {
    use super::super::testing::{same, samples};
    use super::*;
    use crate::cpu::matmul::gemm;

    #[test]
    fn kernels_match_scalar() {
        for n in [0, 1, 4, 9, 33] {
            let a = samples(1, n);
            let b = samples(2, n);
            for op in [
                BinaryOp::Add,
                BinaryOp::Div,
                BinaryOp::Maximum,
                BinaryOp::Minimum,
            ] {
                let (mut got, mut want) = (vec![0.0; n], vec![0.0; n]);
                let (x, y) = (Side::Slice(&a[..]), Side::Slice(&b[..]));
                // SAFETY: NEON is part of the aarch64 baseline.
                unsafe { binary(op, x, y, &mut got) };
                scalar::binary(op, x, y, &mut want);
                assert!(same(&got, &want), "{op:?} n={n}");
            }
            for op in [UnaryOp::Neg, UnaryOp::Abs, UnaryOp::Relu, UnaryOp::Sqrt] {
                let (mut got, mut want) = (vec![0.0; n], vec![0.0; n]);
                // SAFETY: NEON is part of the aarch64 baseline.
                unsafe { unary(op, &a, &mut got) };
                scalar::unary(op, &a, &mut want);
                assert!(same(&got, &want), "{op:?} n={n}");
            }
            let clean: Vec<f32> = a
                .iter()
                .map(|v| if v.is_finite() { v % 100.0 } else { 1.0 })
                .collect();
            // SAFETY: NEON is part of the aarch64 baseline.
            let (s, hi, lo) = unsafe { (sum(&clean), max(&clean), min(&clean)) };
            assert!((s - scalar::sum_f32(&clean)).abs() <= 1e-3 * (1.0 + s.abs()));
            assert_eq!(hi, scalar::max_f32(&clean));
            assert_eq!(lo, scalar::min_f32(&clean));
        }
    }

    #[test]
    fn gemm_matches_scalar_blocking() {
        for &(m, n, k) in &[(1, 1, 1), (9, 13, 5), (33, 65, 129)] {
            let a: Vec<f32> = (0..m * k)
                .map(|i| ((i * 7) % 13) as f32 / 4.0 - 1.5)
                .collect();
            let b: Vec<f32> = (0..k * n)
                .map(|i| ((i * 5) % 11) as f32 / 4.0 - 1.0)
                .collect();
            let mut want = vec![0.0f32; m * n];
            gemm((m, n, k), &a, &b, &mut want, &Blocking::scalar());
            let mut got = vec![0.0f32; m * n];
            // SAFETY: NEON is part of the aarch64 baseline.
            gemm((m, n, k), &a, &b, &mut got, &unsafe { blocking() });
            for (g, w) in got.iter().zip(&want) {
                assert!((g - w).abs() <= 1e-3 * (1.0 + w.abs()), "{m}x{n}x{k}");
            }
        }
    }
}
