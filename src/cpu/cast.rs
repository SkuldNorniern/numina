use super::simd;
use super::work::{host_view, load};
use crate::array::{Array, ArrayView, NdArray};
use crate::dtype::{BFloat16, DType, Element, Float, Float16};
use crate::error::{NuminaError, Result};

/// Contiguous copy of `a` converted to `dtype`.
///
/// Conversions between `f32` and `f16` or `bf16` run in bulk, other pairs follow
/// [`Array::to_dtype`]: floats round to nearest even, integers saturate.
pub fn cast<A: NdArray + ?Sized>(a: &A, dtype: DType) -> Result<Array> {
    cast_view(&host_view("cast", a)?, dtype)
}

/// # Safety
/// Implementors must be `repr(transparent)` over `u16`.
pub(super) unsafe trait Half: Float {
    fn bits(slice: &[Self]) -> &[u16] {
        // SAFETY: `Self` is transparent over `u16`, so size and alignment match.
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), slice.len()) }
    }

    fn bits_mut(slice: &mut [Self]) -> &mut [u16] {
        // SAFETY: `Self` is transparent over `u16`, so size and alignment match.
        unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast(), slice.len()) }
    }
}

// SAFETY: `Float16` is `repr(transparent)` over `u16`.
unsafe impl Half for Float16 {}
// SAFETY: `BFloat16` is `repr(transparent)` over `u16`.
unsafe impl Half for BFloat16 {}

pub(super) fn cast_view(view: &ArrayView<'_>, dtype: DType) -> Result<Array> {
    match (view.dtype(), dtype) {
        (DType::F16, DType::F32) => widen::<Float16>(view, simd::f16_to_f32),
        (DType::BF16, DType::F32) => widen::<BFloat16>(view, simd::bf16_to_f32),
        (DType::F32, DType::F16) => narrow::<Float16>(view, simd::f32_to_f16),
        (DType::F32, DType::BF16) => narrow::<BFloat16>(view, simd::f32_to_bf16),
        _ => view.to_dtype(dtype),
    }
}

fn widen<H: Half>(view: &ArrayView<'_>, convert: fn(&[u16], &mut [f32])) -> Result<Array> {
    let src = load::<H>(view)?;
    let mut out = Array::zeros(f32::DTYPE, view.shape().clone())?;
    convert(H::bits(&src), out.as_mut_slice::<f32>()?);
    Ok(out)
}

fn narrow<H: Half>(view: &ArrayView<'_>, convert: fn(&[f32], &mut [u16])) -> Result<Array> {
    let src = load::<f32>(view)?;
    let mut out = Array::zeros(H::DTYPE, view.shape().clone())?;
    convert(&src, H::bits_mut(out.as_mut_slice::<H>()?));
    Ok(out)
}

const TILE: usize = 2048;

fn check_bytes(elems: usize, bytes: usize) -> Result<()> {
    match elems.checked_mul(2) {
        Some(expected) if expected == bytes => Ok(()),
        expected => Err(NuminaError::ByteLength {
            expected: expected.unwrap_or(usize::MAX),
            got: bytes,
        }),
    }
}

fn widen_bytes(src: &[u8], dst: &mut [f32], convert: fn(&[u16], &mut [f32])) -> Result<()> {
    check_bytes(dst.len(), src.len())?;
    let mut bits = [0u16; TILE];
    for (src, dst) in src.chunks(2 * TILE).zip(dst.chunks_mut(TILE)) {
        let bits = &mut bits[..dst.len()];
        for (b, s) in bits.iter_mut().zip(src.as_chunks::<2>().0) {
            *b = u16::from_le_bytes(*s);
        }
        convert(bits, dst);
    }
    Ok(())
}

fn narrow_bytes(src: &[f32], dst: &mut [u8], convert: fn(&[f32], &mut [u16])) -> Result<()> {
    check_bytes(src.len(), dst.len())?;
    let mut bits = [0u16; TILE];
    for (src, dst) in src.chunks(TILE).zip(dst.chunks_mut(2 * TILE)) {
        let bits = &mut bits[..src.len()];
        convert(src, bits);
        for (d, b) in dst.as_chunks_mut::<2>().0.iter_mut().zip(bits.iter()) {
            *d = b.to_le_bytes();
        }
    }
    Ok(())
}

/// Widen little-endian `bf16` bytes to `f32`, the layout of GGUF and safetensors payloads.
///
/// `src` must hold exactly `2 * dst.len()` bytes, otherwise
/// [`NuminaError::ByteLength`]. `src` may have any alignment. The result is bit-identical to
/// [`BFloat16::to_f32`] on every element and uses SIMD where the CPU has it.
pub fn bf16_bytes_to_f32(src: &[u8], dst: &mut [f32]) -> Result<()> {
    widen_bytes(src, dst, simd::bf16_to_f32)
}

/// Narrow `f32` to little-endian `bf16` bytes.
///
/// `dst` must hold exactly `2 * src.len()` bytes, otherwise [`NuminaError::ByteLength`]. The
/// result is bit-identical to [`BFloat16::from_f32`]: round to nearest even, NaN stays a quiet
/// NaN, infinities are kept.
pub fn f32_to_bf16_bytes(src: &[f32], dst: &mut [u8]) -> Result<()> {
    narrow_bytes(src, dst, simd::f32_to_bf16)
}

/// Widen little-endian `f16` bytes to `f32`.
///
/// `src` must hold exactly `2 * dst.len()` bytes, otherwise [`NuminaError::ByteLength`]. `src`
/// may have any alignment. The result is bit-identical to [`Float16::to_f32`] on every element.
pub fn f16_bytes_to_f32(src: &[u8], dst: &mut [f32]) -> Result<()> {
    widen_bytes(src, dst, simd::f16_to_f32)
}

/// Narrow `f32` to little-endian `f16` bytes.
///
/// `dst` must hold exactly `2 * src.len()` bytes, otherwise [`NuminaError::ByteLength`]. The
/// result is bit-identical to [`Float16::from_f32`]: round to nearest even, overflow to
/// infinity, NaN stays a quiet NaN.
pub fn f32_to_f16_bytes(src: &[f32], dst: &mut [u8]) -> Result<()> {
    narrow_bytes(src, dst, simd::f32_to_f16)
}

fn decode_words<T>(src: &[u8], dst: &mut [T], from: fn([u8; 4]) -> T) -> Result<()> {
    match dst.len().checked_mul(4) {
        Some(expected) if expected == src.len() => {}
        expected => {
            return Err(NuminaError::ByteLength {
                expected: expected.unwrap_or(usize::MAX),
                got: src.len(),
            });
        }
    }
    for (d, s) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        *d = from(*s);
    }
    Ok(())
}

/// Copy little-endian `f32` bytes into `dst`, bit for bit.
///
/// `src` must hold exactly `4 * dst.len()` bytes, otherwise [`NuminaError::ByteLength`]. `src`
/// may have any alignment. NaN payloads are kept.
pub fn f32_bytes_to_f32(src: &[u8], dst: &mut [f32]) -> Result<()> {
    decode_words(src, dst, f32::from_le_bytes)
}

/// Copy little-endian `u32` bytes into `dst`.
///
/// `src` must hold exactly `4 * dst.len()` bytes, otherwise [`NuminaError::ByteLength`]. `src`
/// may have any alignment.
pub fn u32_bytes_to_u32(src: &[u8], dst: &mut [u32]) -> Result<()> {
    decode_words(src, dst, u32::from_le_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Shape;

    #[test]
    fn strided_input_converts_in_row_major_order() {
        let shape = Shape::new(vec![2, 3]).unwrap();
        let a = Array::from_slice(shape, &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = a.transpose(0, 1).unwrap();
        for dtype in [DType::F16, DType::BF16, DType::F64, DType::I32] {
            let c = cast(&t, dtype).unwrap();
            let back = cast(&c, DType::F32).unwrap();
            assert_eq!(
                back.to_vec::<f32>().unwrap(),
                [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
            );
            assert_eq!(c.shape().dims(), &[3, 2]);
        }
    }

    #[test]
    fn bulk_matches_element_conversion() {
        let n = 1000;
        let data: Vec<f32> = (0..n).map(|i| (i as f32 - 500.0) * 0.37).collect();
        let a = Array::from_vec(Shape::new(vec![n]).unwrap(), data).unwrap();
        for dtype in [DType::F16, DType::BF16] {
            let bulk = cast(&a, dtype).unwrap();
            let each = a.to_dtype(dtype).unwrap();
            assert_eq!(bulk.host_bytes(), each.host_bytes());
            let wide = cast(&bulk, DType::F32).unwrap();
            let wide_each = each.to_dtype(DType::F32).unwrap();
            assert_eq!(wide.host_bytes(), wide_each.host_bytes());
        }
    }

    fn le_bytes(bits: impl Iterator<Item = u16>) -> Vec<u8> {
        bits.flat_map(u16::to_le_bytes).collect()
    }

    fn f32_probes() -> Vec<f32> {
        let mut v = Vec::new();
        for hi in 0..=u16::MAX {
            for low in [0u32, 1, 0x7fff, 0x8000, 0x8001, 0xffff] {
                v.push(f32::from_bits((u32::from(hi) << 16) | low));
            }
        }
        v.extend([
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            65504.0,
            65520.0,
            1e-8,
            6e-8,
            5.9e-8,
        ]);
        v
    }

    #[test]
    fn widen_bytes_match_scalar_for_every_pattern() {
        let all = le_bytes(0..=u16::MAX);
        let mut got = vec![0.0f32; 65536];
        bf16_bytes_to_f32(&all, &mut got).unwrap();
        for (bits, g) in (0..=u16::MAX).zip(&got) {
            assert_eq!(g.to_bits(), BFloat16::from_bits(bits).to_f32().to_bits());
        }
        f16_bytes_to_f32(&all, &mut got).unwrap();
        for (bits, g) in (0..=u16::MAX).zip(&got) {
            assert_eq!(g.to_bits(), Float16::from_bits(bits).to_f32().to_bits());
        }
        let mut odd = vec![0u8];
        odd.extend_from_slice(&all[..2 * 77]);
        let mut few = vec![0.0f32; 77];
        bf16_bytes_to_f32(&odd[1..], &mut few).unwrap();
        for (bits, g) in (0..77u16).zip(&few) {
            assert_eq!(g.to_bits(), BFloat16::from_bits(bits).to_f32().to_bits());
        }
    }

    #[test]
    fn narrow_bytes_match_scalar() {
        let src = f32_probes();
        for len in [src.len(), 3, 0] {
            let src = &src[..len];
            let mut got = vec![0u8; 2 * len];
            f32_to_bf16_bytes(src, &mut got).unwrap();
            let want = le_bytes(src.iter().map(|&x| BFloat16::from_f32(x).to_bits()));
            assert!(got == want);
            f32_to_f16_bytes(src, &mut got).unwrap();
            let want = le_bytes(src.iter().map(|&x| Float16::from_f32(x).to_bits()));
            assert!(got == want);
        }
        let mut out = [0u8; 2];
        f32_to_bf16_bytes(&[f32::from_bits(0x7f80_0001)], &mut out).unwrap();
        assert!(
            BFloat16::from_bits(u16::from_le_bytes(out))
                .to_f32()
                .is_nan()
        );
        f32_to_bf16_bytes(&[1.0 + 2.0f32.powi(-8)], &mut out).unwrap();
        assert_eq!(out, 0x3f80u16.to_le_bytes());
    }

    #[test]
    fn byte_helpers_reject_wrong_lengths() {
        let err = Err(NuminaError::ByteLength {
            expected: 4,
            got: 3,
        });
        assert_eq!(bf16_bytes_to_f32(&[0; 3], &mut [0.0; 2]), err);
        assert_eq!(f32_to_f16_bytes(&[0.0; 2], &mut [0; 3]), err);
        let err = Err(NuminaError::ByteLength {
            expected: 8,
            got: 7,
        });
        assert_eq!(f32_bytes_to_f32(&[0; 7], &mut [0.0; 2]), err);
        assert_eq!(u32_bytes_to_u32(&[0; 7], &mut [0; 2]), err);
    }

    #[test]
    fn word_bytes_decode_little_endian_at_any_offset() {
        let words = [0x3f80_0000u32, 0x7fc0_1234, 0xdead_beef];
        let mut bytes = vec![0u8];
        bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        let mut u = [0u32; 3];
        u32_bytes_to_u32(&bytes[1..], &mut u).unwrap();
        assert_eq!(u, words);
        let mut f = [0.0f32; 3];
        f32_bytes_to_f32(&bytes[1..], &mut f).unwrap();
        assert_eq!(f.map(f32::to_bits), words);
    }
}
