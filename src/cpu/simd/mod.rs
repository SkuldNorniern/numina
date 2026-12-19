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
            };
            LEVEL.store(code, Ordering::Relaxed);
            found
        }
        #[cfg(target_arch = "x86_64")]
        2 => Level::Avx2,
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
    Level::Scalar
}

pub(super) fn binary_f32(op: BinaryOp, a: Side<'_, f32>, b: Side<'_, f32>, out: &mut [f32]) {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::binary(op, a, b, out) },
        Level::Scalar => scalar::binary(op, a, b, out),
    }
}

pub(super) fn unary_f32(op: UnaryOp, x: &[f32], out: &mut [f32]) {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::unary(op, x, out) },
        Level::Scalar => scalar::unary(op, x, out),
    }
}

pub(super) fn sum_f32(x: &[f32]) -> f32 {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::sum(x) },
        Level::Scalar => scalar::sum_f32(x),
    }
}

pub(super) fn max_f32(x: &[f32]) -> f32 {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::max(x) },
        Level::Scalar => scalar::max_f32(x),
    }
}

pub(super) fn min_f32(x: &[f32]) -> f32 {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::min(x) },
        Level::Scalar => scalar::min_f32(x),
    }
}

pub(super) fn gemm_f32(dims: (usize, usize, usize), a: &[f32], b: &[f32], c: &mut [f32]) {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => gemm(dims, a, b, c, &unsafe { x86::blocking() }),
        Level::Scalar => gemm(dims, a, b, c, &Blocking::scalar()),
    }
}

pub(super) fn sum_f64(x: &[f64]) -> f64 {
    scalar::sum_f64(x)
}

fn has_f16c() -> bool {
    #[cfg(target_arch = "x86_64")]
    if level() == Level::Avx2 {
        return is_x86_feature_detected!("f16c");
    }
    false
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
        Level::Scalar => scalar::bf16_to_f32(src, dst),
    }
}

pub(super) fn f32_to_bf16(src: &[f32], dst: &mut [u16]) {
    match level() {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        Level::Avx2 => unsafe { x86::f32_to_bf16(src, dst) },
        Level::Scalar => scalar::f32_to_bf16(src, dst),
    }
}
