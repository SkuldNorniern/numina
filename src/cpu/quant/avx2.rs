//! AVX2 dequant. Products and differences are rounded one by one, never fused, so results are
//! bit-identical to the scalar blocks.

use super::half;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2")]
fn bytes_as_i8(b: &[u8], at: usize) -> __m256 {
    debug_assert!(at + 8 <= b.len());
    // SAFETY: callers keep `at + 8 <= b.len()`; the unaligned load reads 8 bytes.
    let v = unsafe { _mm_loadl_epi64(b.as_ptr().add(at).cast()) };
    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v))
}

#[target_feature(enable = "avx2")]
fn load_u8(b: &[u8], at: usize) -> __m256i {
    debug_assert!(at + 8 <= b.len());
    // SAFETY: callers keep `at + 8 <= b.len()`; the unaligned load reads 8 bytes.
    let v = unsafe { _mm_loadl_epi64(b.as_ptr().add(at).cast()) };
    _mm256_cvtepu8_epi32(v)
}

#[target_feature(enable = "avx2")]
fn store(y: &mut [f32], at: usize, v: __m256) {
    debug_assert!(at + 8 <= y.len());
    // SAFETY: callers keep `at + 8 <= y.len()`; the unaligned store writes 8 floats.
    unsafe { _mm256_storeu_ps(y.as_mut_ptr().add(at), v) }
}

#[target_feature(enable = "avx2")]
fn q8_0_block(b: &[u8; 34], y: &mut [f32; 32]) {
    let d = _mm256_set1_ps(half(b, 0));
    for k in 0..4 {
        store(y, 8 * k, _mm256_mul_ps(bytes_as_i8(b, 2 + 8 * k), d));
    }
}

#[target_feature(enable = "avx2")]
fn q4_0_block(b: &[u8; 18], y: &mut [f32; 32]) {
    let d = _mm256_set1_ps(half(b, 0));
    let mask = _mm256_set1_epi32(0x0F);
    let eight = _mm256_set1_epi32(8);
    for k in 0..2 {
        let q = load_u8(b, 2 + 8 * k);
        let lo = _mm256_sub_epi32(_mm256_and_si256(q, mask), eight);
        let hi = _mm256_sub_epi32(_mm256_srli_epi32::<4>(q), eight);
        store(y, 8 * k, _mm256_mul_ps(_mm256_cvtepi32_ps(lo), d));
        store(y, 16 + 8 * k, _mm256_mul_ps(_mm256_cvtepi32_ps(hi), d));
    }
}

#[target_feature(enable = "avx2")]
fn q4_k_block(b: &[u8; 144], y: &mut [f32; 256]) {
    let d = half(b, 0);
    let min = half(b, 2);
    let mut scales = [0u8; 12];
    scales.copy_from_slice(&b[4..16]);
    let mask = _mm256_set1_epi32(0x0F);
    for j in 0..4 {
        let (sc1, m1) = super::kquants::scale_min(2 * j, &scales);
        let (sc2, m2) = super::kquants::scale_min(2 * j + 1, &scales);
        let d1 = _mm256_set1_ps(d * f32::from(sc1));
        let m1 = _mm256_set1_ps(min * f32::from(m1));
        let d2 = _mm256_set1_ps(d * f32::from(sc2));
        let m2 = _mm256_set1_ps(min * f32::from(m2));
        for k in 0..4 {
            let q = load_u8(b, 16 + 32 * j + 8 * k);
            let lo = _mm256_cvtepi32_ps(_mm256_and_si256(q, mask));
            let hi = _mm256_cvtepi32_ps(_mm256_srli_epi32::<4>(q));
            store(y, 64 * j + 8 * k, _mm256_sub_ps(_mm256_mul_ps(d1, lo), m1));
            store(
                y,
                64 * j + 32 + 8 * k,
                _mm256_sub_ps(_mm256_mul_ps(d2, hi), m2),
            );
        }
    }
}

#[target_feature(enable = "avx2")]
fn hi2<const S: i32>(h: __m256i) -> __m256i {
    let bits = _mm256_and_si256(_mm256_srli_epi32::<S>(h), _mm256_set1_epi32(3));
    _mm256_slli_epi32::<4>(bits)
}

#[target_feature(enable = "avx2")]
fn q6_k_block(b: &[u8; 210], y: &mut [f32; 256]) {
    let d = half(b, 208);
    let low = _mm256_set1_epi32(0x0F);
    let bias = _mm256_set1_epi32(32);
    for n in 0..2 {
        let (ql, qh, sc) = (64 * n, 128 + 32 * n, 192 + 8 * n);
        for g in 0..4 {
            let l = 8 * g;
            let is = l / 16;
            let lo0 = load_u8(b, ql + l);
            let lo1 = load_u8(b, ql + l + 32);
            let h = load_u8(b, qh + l);
            let q1 = _mm256_or_si256(_mm256_and_si256(lo0, low), hi2::<0>(h));
            let q2 = _mm256_or_si256(_mm256_and_si256(lo1, low), hi2::<2>(h));
            let q3 = _mm256_or_si256(_mm256_srli_epi32::<4>(lo0), hi2::<4>(h));
            let q4 = _mm256_or_si256(_mm256_srli_epi32::<4>(lo1), hi2::<6>(h));
            for (k, q) in [q1, q2, q3, q4].into_iter().enumerate() {
                let s = f32::from(b[sc + is + 2 * k] as i8);
                let scale = _mm256_set1_ps(d * s);
                let v = _mm256_cvtepi32_ps(_mm256_sub_epi32(q, bias));
                store(y, 128 * n + 32 * k + l, _mm256_mul_ps(scale, v));
            }
        }
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn q8_0(bytes: &[u8], out: &mut [f32]) {
    let (src, _) = bytes.as_chunks::<34>();
    let (dst, _) = out.as_chunks_mut::<32>();
    for (b, y) in src.iter().zip(dst) {
        q8_0_block(b, y);
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn q4_0(bytes: &[u8], out: &mut [f32]) {
    let (src, _) = bytes.as_chunks::<18>();
    let (dst, _) = out.as_chunks_mut::<32>();
    for (b, y) in src.iter().zip(dst) {
        q4_0_block(b, y);
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn q4_k(bytes: &[u8], out: &mut [f32]) {
    let (src, _) = bytes.as_chunks::<144>();
    let (dst, _) = out.as_chunks_mut::<256>();
    for (b, y) in src.iter().zip(dst) {
        q4_k_block(b, y);
    }
}

#[target_feature(enable = "avx2")]
pub(super) fn q6_k(bytes: &[u8], out: &mut [f32]) {
    let (src, _) = bytes.as_chunks::<210>();
    let (dst, _) = out.as_chunks_mut::<256>();
    for (b, y) in src.iter().zip(dst) {
        q6_k_block(b, y);
    }
}
