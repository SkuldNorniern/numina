#[cfg(target_arch = "aarch64")]
mod neon;
mod scalar;
#[cfg(target_arch = "x86_64")]
mod x86;

use super::elementwise::{BinaryOp, UnaryOp};
use super::matmul::{Blocking, gemm};
use super::num::Side;
use std::sync::atomic::{AtomicU8, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Level {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
}

static LEVEL: AtomicU8 = AtomicU8::new(0);

pub(super) fn level() -> Level {
    match LEVEL.load(Ordering::Relaxed) {
        0 => {
            let found = detect();
            let code = match found {
                Level::Scalar => 1,
                #[cfg(target_arch = "x86_64")]
                Level::Avx2 => 2,
                #[cfg(target_arch = "aarch64")]
                Level::Neon => 3,
            };
            LEVEL.store(code, Ordering::Relaxed);
            found
        }
        #[cfg(target_arch = "x86_64")]
        2 => Level::Avx2,
        #[cfg(target_arch = "aarch64")]
        3 => Level::Neon,
        _ => Level::Scalar,
    }
}

fn detect() -> Level {
    if std::env::var_os("NUMINA_NO_SIMD").is_some_and(|v| v == "1") {
        return Level::Scalar;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return Level::Avx2;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("neon") {
        return Level::Neon;
    }
    Level::Scalar
}

pub(super) fn binary_f32(op: BinaryOp, a: Side<'_, f32>, b: Side<'_, f32>, out: &mut [f32]) {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::binary(op, a, b, out) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `level()` is `Neon` only after NEON was detected.
        Level::Neon => unsafe { neon::binary(op, a, b, out) },
        Level::Scalar => scalar::binary(op, a, b, out),
    }
}

pub(super) fn unary_f32(op: UnaryOp, x: &[f32], out: &mut [f32]) {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::unary(op, x, out) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `level()` is `Neon` only after NEON was detected.
        Level::Neon => unsafe { neon::unary(op, x, out) },
        Level::Scalar => scalar::unary(op, x, out),
    }
}

pub(super) fn sum_f32(x: &[f32]) -> f32 {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::sum(x) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `level()` is `Neon` only after NEON was detected.
        Level::Neon => unsafe { neon::sum(x) },
        Level::Scalar => scalar::sum_f32(x),
    }
}

pub(super) fn max_f32(x: &[f32]) -> f32 {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::max(x) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `level()` is `Neon` only after NEON was detected.
        Level::Neon => unsafe { neon::max(x) },
        Level::Scalar => scalar::max_f32(x),
    }
}

pub(super) fn min_f32(x: &[f32]) -> f32 {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::min(x) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `level()` is `Neon` only after NEON was detected.
        Level::Neon => unsafe { neon::min(x) },
        Level::Scalar => scalar::min_f32(x),
    }
}

pub(super) fn gemm_f32(dims: (usize, usize, usize), a: &[f32], b: &[f32], c: &mut [f32]) {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => gemm(dims, a, b, c, &unsafe { x86::blocking() }),
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `level()` is `Neon` only after NEON was detected.
        Level::Neon => gemm(dims, a, b, c, &unsafe { neon::blocking() }),
        Level::Scalar => gemm(dims, a, b, c, &Blocking::scalar()),
    }
}

pub(super) fn sum_f64(x: &[f64]) -> f64 {
    scalar::sum_f64(x)
}

#[cfg(target_arch = "x86_64")]
fn has_f16c() -> bool {
    level() == Level::Avx2 && is_x86_feature_detected!("f16c")
}

pub(super) fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_f16c() {
        // SAFETY: `has_f16c()` implies AVX2, FMA and F16C were detected.
        return unsafe { x86::f16_to_f32(src, dst) };
    }
    scalar::f16_to_f32(src, dst);
}

pub(super) fn f32_to_f16(src: &[f32], dst: &mut [u16]) {
    #[cfg(target_arch = "x86_64")]
    if has_f16c() {
        // SAFETY: `has_f16c()` implies AVX2, FMA and F16C were detected.
        return unsafe { x86::f32_to_f16(src, dst) };
    }
    scalar::f32_to_f16(src, dst);
}

pub(super) fn bf16_to_f32(src: &[u16], dst: &mut [f32]) {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::bf16_to_f32(src, dst) },
        _ => scalar::bf16_to_f32(src, dst),
    }
}

pub(super) fn f32_to_bf16(src: &[f32], dst: &mut [u16]) {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::f32_to_bf16(src, dst) },
        _ => scalar::f32_to_bf16(src, dst),
    }
}

#[cfg(test)]
pub(super) mod testing {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    pub fn samples(seed: u32, n: usize) -> Vec<f32> {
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

    pub fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()))
    }
}
