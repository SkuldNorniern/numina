//! AVX2 int8 dot kernels. Rows run in groups of up to four inputs so each weight block is
//! decoded once per group.

use super::dot::{Q8Row, Strides, scale_min};
use super::{half, le32};
use crate::dtype::DType;
use std::arch::x86_64::*;

/// Runs `dtype` rows of `w` against `xs`, writing `y[strides.at(i, r)]`.
///
/// # Safety
/// The CPU must support AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub(super) fn rows(
    dtype: DType,
    w: &[u8],
    row_bytes: usize,
    xs: &[&Q8Row],
    y: &mut [f32],
    strides: Strides,
) {
    for (r, wr) in w.chunks_exact(row_bytes).enumerate() {
        for (g, group) in xs.chunks(4).enumerate() {
            let at = 4 * g;
            match group {
                [a] => put(y, strides, at, r, &row(dtype, wr, [*a])),
                [a, b] => put(y, strides, at, r, &row(dtype, wr, [*a, *b])),
                [a, b, c] => put(y, strides, at, r, &row(dtype, wr, [*a, *b, *c])),
                [a, b, c, d] => put(y, strides, at, r, &row(dtype, wr, [*a, *b, *c, *d])),
                _ => {}
            }
        }
    }
}

fn put(y: &mut [f32], strides: Strides, first: usize, r: usize, vals: &[f32]) {
    for (i, v) in vals.iter().enumerate() {
        y[strides.at(first + i, r)] = *v;
    }
}

#[target_feature(enable = "avx2,fma")]
fn row<const N: usize>(dtype: DType, w: &[u8], xs: [&Q8Row; N]) -> [f32; N] {
    match dtype {
        DType::Q8_0 => row_q8_0(w, xs),
        DType::Q5_0 => row_q5_0(w, xs),
        DType::Q4K => row_q4_k(w, xs),
        _ => row_q6_k(w, xs),
    }
}

#[target_feature(enable = "avx2,fma")]
fn hsum(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
}

#[target_feature(enable = "avx2,fma")]
fn load(v: &[u8]) -> __m256i {
    assert!(v.len() >= 32);
    // SAFETY: `v` holds at least 32 bytes and the load is unaligned.
    unsafe { _mm256_loadu_si256(v.as_ptr().cast()) }
}

#[target_feature(enable = "avx2,fma")]
fn load_x(x: &Q8Row, b: usize) -> __m256i {
    let q = &x.q[b * 32..b * 32 + 32];
    // SAFETY: `q` is 32 bytes of `i8` and the load is unaligned.
    unsafe { _mm256_loadu_si256(q.as_ptr().cast()) }
}

#[target_feature(enable = "avx2,fma")]
fn load128(v: &[u8]) -> __m128i {
    assert!(v.len() >= 16);
    // SAFETY: `v` holds at least 16 bytes and the load is unaligned.
    unsafe { _mm_loadu_si128(v.as_ptr().cast()) }
}

#[target_feature(enable = "avx2,fma")]
fn dot_u8_i8(a: __m256i, b: __m256i) -> __m256i {
    _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1))
}

#[target_feature(enable = "avx2,fma")]
fn bit_bytes(bits: u32) -> __m256i {
    let spread = _mm256_shuffle_epi8(
        _mm256_set1_epi32(bits as i32),
        _mm256_set_epi64x(
            0x0303_0303_0303_0303,
            0x0202_0202_0202_0202,
            0x0101_0101_0101_0101,
            0,
        ),
    );
    let others = _mm256_or_si256(spread, _mm256_set1_epi64x(0x7fbf_dfef_f7fb_fdfe));
    _mm256_cmpeq_epi8(others, _mm256_set1_epi64x(-1))
}

#[target_feature(enable = "avx2,fma")]
fn row_q8_0<const N: usize>(w: &[u8], xs: [&Q8Row; N]) -> [f32; N] {
    let mut acc = [_mm256_setzero_ps(); N];
    for (b, blk) in w.as_chunks::<34>().0.iter().enumerate() {
        let wq = load(&blk[2..]);
        let abs = _mm256_sign_epi8(wq, wq);
        let d = half(blk, 0);
        for (a, x) in acc.iter_mut().zip(xs) {
            let p = _mm256_cvtepi32_ps(dot_u8_i8(abs, _mm256_sign_epi8(load_x(x, b), wq)));
            *a = _mm256_fmadd_ps(_mm256_set1_ps(d * x.d[b]), p, *a);
        }
    }
    acc.map(|a| hsum(a))
}

#[target_feature(enable = "avx2,fma")]
fn row_q5_0<const N: usize>(w: &[u8], xs: [&Q8Row; N]) -> [f32; N] {
    let mut acc = [_mm256_setzero_ps(); N];
    let mut off = [0.0f32; N];
    let low = _mm_set1_epi8(0x0F);
    for (b, blk) in w.as_chunks::<22>().0.iter().enumerate() {
        let d = half(blk, 0);
        let qs = load128(&blk[6..]);
        let nib = _mm256_set_m128i(
            _mm_and_si128(_mm_srli_epi16(qs, 4), low),
            _mm_and_si128(qs, low),
        );
        let fifth = _mm256_and_si256(bit_bytes(le32(blk, 2)), _mm256_set1_epi8(0x10));
        let q = _mm256_or_si256(nib, fifth);
        for ((a, o), x) in acc.iter_mut().zip(&mut off).zip(xs) {
            let dx = d * x.d[b];
            let p = _mm256_cvtepi32_ps(dot_u8_i8(q, load_x(x, b)));
            *a = _mm256_fmadd_ps(_mm256_set1_ps(dx), p, *a);
            *o += dx * 16.0 * x.isum[b] as f32;
        }
    }
    let mut out = [0.0f32; N];
    for ((y, a), o) in out.iter_mut().zip(acc).zip(off) {
        *y = hsum(a) - o;
    }
    out
}

#[target_feature(enable = "avx2,fma")]
fn row_q4_k<const N: usize>(w: &[u8], xs: [&Q8Row; N]) -> [f32; N] {
    let mut acc = [_mm256_setzero_ps(); N];
    let mut mins = [0.0f32; N];
    let low = _mm256_set1_epi8(0x0F);
    for (sb, blk) in w.as_chunks::<144>().0.iter().enumerate() {
        let (d, dmin) = (half(blk, 0), half(blk, 2));
        let scales = &blk[4..16];
        for c in 0..4 {
            let v = load(&blk[16 + 32 * c..]);
            let halves = [
                _mm256_and_si256(v, low),
                _mm256_and_si256(_mm256_srli_epi16(v, 4), low),
            ];
            for (k, q) in halves.into_iter().enumerate() {
                let j = 2 * c + k;
                let b = sb * 8 + j;
                let (sc, m) = scale_min(j, scales);
                for ((a, mn), x) in acc.iter_mut().zip(&mut mins).zip(xs) {
                    let p = _mm256_cvtepi32_ps(dot_u8_i8(q, load_x(x, b)));
                    let scale = _mm256_set1_ps(d * f32::from(sc) * x.d[b]);
                    *a = _mm256_fmadd_ps(scale, p, *a);
                    *mn += dmin * f32::from(m) * x.sum[b];
                }
            }
        }
    }
    let mut out = [0.0f32; N];
    for ((y, a), m) in out.iter_mut().zip(acc).zip(mins) {
        *y = hsum(a) - m;
    }
    out
}

#[target_feature(enable = "avx2,fma")]
fn row_q6_k<const N: usize>(w: &[u8], xs: [&Q8Row; N]) -> [f32; N] {
    let mut acc = [_mm256_setzero_ps(); N];
    let low = _mm256_set1_epi8(0x0F);
    let two = _mm256_set1_epi8(3);
    let bias = _mm256_set1_epi8(32);
    for (sb, blk) in w.as_chunks::<210>().0.iter().enumerate() {
        let d = half(blk, 208);
        for h in 0..2 {
            let ql0 = load(&blk[64 * h..]);
            let ql1 = load(&blk[64 * h + 32..]);
            let qh = load(&blk[128 + 32 * h..]);
            let hi = |v: __m256i, s: i32| match s {
                0 => _mm256_slli_epi16(_mm256_and_si256(v, two), 4),
                2 => _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 2), two), 4),
                4 => _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 4), two), 4),
                _ => _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(v, 6), two), 4),
            };
            let qs = [
                _mm256_or_si256(_mm256_and_si256(ql0, low), hi(qh, 0)),
                _mm256_or_si256(_mm256_and_si256(ql1, low), hi(qh, 2)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), low), hi(qh, 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), low), hi(qh, 6)),
            ];
            let sc = &blk[192 + 8 * h..200 + 8 * h];
            for (k, q) in qs.into_iter().enumerate() {
                let b = sb * 8 + h * 4 + k;
                let signed = _mm256_sub_epi8(q, bias);
                let abs = _mm256_sign_epi8(signed, signed);
                let scales = _mm256_set_m128i(
                    _mm_set1_epi16(i16::from(sc[2 * k + 1] as i8)),
                    _mm_set1_epi16(i16::from(sc[2 * k] as i8)),
                );
                for (a, x) in acc.iter_mut().zip(xs) {
                    let pairs = _mm256_maddubs_epi16(abs, _mm256_sign_epi8(load_x(x, b), signed));
                    let p = _mm256_cvtepi32_ps(_mm256_madd_epi16(pairs, scales));
                    *a = _mm256_fmadd_ps(_mm256_set1_ps(d * x.d[b]), p, *a);
                }
            }
        }
    }
    acc.map(|a| hsum(a))
}
