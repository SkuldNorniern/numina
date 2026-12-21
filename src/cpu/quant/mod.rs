//! Dequantization of GGUF block dtypes to floats, and dot products of quantized weight rows.
//!
//! This module is stable API. [`dequantize`], [`dequantize_row_into`], [`dot_row`], [`matvec`],
//! [`matmul`], [`Q8Row`] and [`has_fast_dot`] keep their signatures, and dequantized values are
//! exact `f32` results of the GGML reference formulas, identical on every CPU path. Dot products
//! with an int8 kernel quantize the activations to `Q8Row` first, so their results differ from a
//! full `f32` dot by that rounding, and that rounding is fixed too.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod dot;
#[cfg(target_arch = "x86_64")]
mod dot_avx2;
mod grids;
mod iquants;
mod kquants;
mod legacy;

use super::cast::{Half, cast};
use super::simd;
use crate::array::{Array, NdArray};
use crate::dtype::{BFloat16, DType, DTypeKind, Float16};
use crate::error::{NuminaError, Result};

pub use dot::{Q8Row, dot_row, has_fast_dot, matmul, matmul_row_major, matvec};

const TILE: usize = 2048;

fn half<const N: usize>(b: &[u8; N], at: usize) -> f32 {
    Float16::from_bits(u16::from_le_bytes([b[at], b[at + 1]])).to_f32()
}

fn le32<const N: usize>(b: &[u8; N], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn run<const B: usize, const E: usize>(
    bytes: &[u8],
    out: &mut [f32],
    block: fn(&[u8; B], &mut [f32; E]),
) {
    let (src, _) = bytes.as_chunks::<B>();
    let (dst, _) = out.as_chunks_mut::<E>();
    for (b, y) in src.iter().zip(dst) {
        block(b, y);
    }
}

/// Dequantize the blocks in `bytes` into `out` without allocating.
///
/// `bytes` must hold exactly the blocks for `out.len()` elements, so `out.len()` is a multiple
/// of the block size of `dtype` and `bytes.len()` is `dtype.byte_len(out.len())`. Scales that
/// are NaN or infinite flow through to the output. `F32`, `F16` and `BF16` rows are widened
/// as little-endian floats, so one call covers every GGUF tensor type.
pub fn dequantize_row_into(dtype: DType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    match dtype {
        DType::F32 => return f32_bytes_into(bytes, out),
        DType::F16 => return super::cast::f16_bytes_to_f32(bytes, out),
        DType::BF16 => return super::cast::bf16_bytes_to_f32(bytes, out),
        _ => {}
    }
    if dtype.kind() != DTypeKind::Quantized {
        return Err(NuminaError::UnsupportedDType {
            op: "dequantize_row_into",
            dtype,
        });
    }
    let expected = dtype.byte_len(out.len())?;
    if bytes.len() != expected {
        return Err(NuminaError::ByteLength {
            expected,
            got: bytes.len(),
        });
    }
    if vector_rows(dtype, bytes, out) {
        return Ok(());
    }
    scalar_rows(dtype, bytes, out)
}

fn f32_bytes_into(bytes: &[u8], out: &mut [f32]) -> Result<()> {
    let expected = out.len().checked_mul(4).ok_or(NuminaError::ShapeOverflow {
        dims: vec![out.len(), 4],
    })?;
    if bytes.len() != expected {
        return Err(NuminaError::ByteLength {
            expected,
            got: bytes.len(),
        });
    }
    for (o, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
        *o = f32::from_le_bytes(*c);
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
fn vector_rows(dtype: DType, bytes: &[u8], out: &mut [f32]) -> bool {
    if simd::level() != simd::Level::Avx2 {
        return false;
    }
    // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
    unsafe {
        match dtype {
            DType::Q8_0 => avx2::q8_0(bytes, out),
            DType::Q4_0 => avx2::q4_0(bytes, out),
            DType::Q4K => avx2::q4_k(bytes, out),
            DType::Q6K => avx2::q6_k(bytes, out),
            _ => return false,
        }
    }
    true
}

#[cfg(not(target_arch = "x86_64"))]
fn vector_rows(_dtype: DType, _bytes: &[u8], _out: &mut [f32]) -> bool {
    false
}

fn scalar_rows(dtype: DType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    match dtype {
        DType::Q4_0 => run(bytes, out, legacy::q4_0),
        DType::Q4_1 => run(bytes, out, legacy::q4_1),
        DType::Q5_0 => run(bytes, out, legacy::q5_0),
        DType::Q5_1 => run(bytes, out, legacy::q5_1),
        DType::Q8_0 => run(bytes, out, legacy::q8_0),
        DType::Q8_1 => run(bytes, out, legacy::q8_1),
        DType::Q2K => run(bytes, out, kquants::q2_k),
        DType::Q3K => run(bytes, out, kquants::q3_k),
        DType::Q4K => run(bytes, out, kquants::q4_k),
        DType::Q5K => run(bytes, out, kquants::q5_k),
        DType::Q6K => run(bytes, out, kquants::q6_k),
        DType::Q8K => run(bytes, out, kquants::q8_k),
        DType::IQ2XXS => run(bytes, out, iquants::iq2_xxs),
        DType::IQ2XS => run(bytes, out, iquants::iq2_xs),
        DType::IQ2S => run(bytes, out, iquants::iq2_s),
        DType::IQ3XXS => run(bytes, out, iquants::iq3_xxs),
        DType::IQ3S => run(bytes, out, iquants::iq3_s),
        DType::IQ1S => run(bytes, out, iquants::iq1_s),
        DType::IQ1M => run(bytes, out, iquants::iq1_m),
        DType::IQ4NL => run(bytes, out, iquants::iq4_nl),
        DType::IQ4XS => run(bytes, out, iquants::iq4_xs),
        DType::TQ1_0 => run(bytes, out, iquants::tq1_0),
        DType::TQ2_0 => run(bytes, out, iquants::tq2_0),
        DType::MXFP4 => run(bytes, out, legacy::mxfp4),
        _ => {
            return Err(NuminaError::UnsupportedDType {
                op: "dequantize_row_into",
                dtype,
            });
        }
    }
    Ok(())
}

/// Contiguous copy of `a` as floats of dtype `target`, which is `F32`, `F16` or `BF16`.
///
/// Block dtypes are dequantized, plain float dtypes are cast. Rounding to `F16` or `BF16`
/// happens once, after the `f32` value.
pub fn dequantize<A: NdArray + ?Sized>(a: &A, target: DType) -> Result<Array> {
    if !matches!(target, DType::F32 | DType::F16 | DType::BF16) {
        return Err(NuminaError::UnsupportedDType {
            op: "dequantize",
            dtype: target,
        });
    }
    let dtype = a.dtype();
    match dtype.kind() {
        DTypeKind::Float => return cast(a, target),
        DTypeKind::Quantized => {}
        _ => {
            return Err(NuminaError::UnsupportedDType {
                op: "dequantize",
                dtype,
            });
        }
    }
    let bytes = a.host_bytes().ok_or(NuminaError::NotHostAccessible {
        location: a.location(),
    })?;
    let view = crate::array::ArrayView::new(dtype, a.layout().clone(), bytes)?;
    let owned;
    let blocks: &[u8] = if view.is_contiguous() {
        let start = view.layout().offset() / dtype.block_elems() * dtype.block_bytes();
        let len = dtype.byte_len(view.numel())?;
        bytes
            .get(start..start.saturating_add(len))
            .ok_or(NuminaError::ViewOutOfBounds {
                span_end: start.saturating_add(len),
                storage_len: bytes.len(),
            })?
    } else {
        owned = view.to_owned()?;
        owned.host_bytes().unwrap_or_default()
    };
    let mut out = Array::zeros(target, view.shape().clone())?;
    match target {
        DType::F32 => dequantize_row_into(dtype, blocks, out.as_mut_slice::<f32>()?)?,
        DType::F16 => tiles::<Float16>(
            dtype,
            blocks,
            out.as_mut_slice::<Float16>()?,
            simd::f32_to_f16,
        )?,
        _ => tiles::<BFloat16>(
            dtype,
            blocks,
            out.as_mut_slice::<BFloat16>()?,
            simd::f32_to_bf16,
        )?,
    }
    Ok(out)
}

fn tiles<H: Half>(
    dtype: DType,
    blocks: &[u8],
    out: &mut [H],
    convert: fn(&[f32], &mut [u16]),
) -> Result<()> {
    let step = TILE / dtype.block_elems() * dtype.block_elems();
    let bits = H::bits_mut(out);
    let mut tile = [0.0f32; TILE];
    let mut at = 0;
    while at < bits.len() {
        let n = step.min(bits.len() - at);
        let from = at / dtype.block_elems() * dtype.block_bytes();
        let to = from + dtype.byte_len(n)?;
        let src = blocks.get(from..to).ok_or(NuminaError::ByteLength {
            expected: to,
            got: blocks.len(),
        })?;
        dequantize_row_into(dtype, src, &mut tile[..n])?;
        convert(&tile[..n], &mut bits[at..at + n]);
        at += n;
    }
    Ok(())
}

#[cfg(test)]
mod oracle;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::simd::testing::same;
    use crate::layout::Shape;

    pub(super) fn random_bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 24) as u8
            })
            .collect()
    }

    const BLOCKS: usize = 6;

    fn check(dtype: DType, reference: fn(&[u8]) -> Vec<f32>) {
        let size = dtype.block_bytes();
        let bytes = random_bytes(0x9e37_79b9 ^ u64::from(dtype.id()), BLOCKS * size);
        let expected: Vec<f32> = bytes.chunks(size).flat_map(reference).collect();
        let mut got = vec![0.0; expected.len()];
        dequantize_row_into(dtype, &bytes, &mut got).unwrap();
        assert!(same(&got, &expected), "{dtype}");
    }

    #[test]
    fn float_rows_widen_like_scalar_casts() {
        let bytes = random_bytes(7, 64);
        let mut got = [0.0f32; 16];
        dequantize_row_into(DType::F32, &bytes, &mut got).unwrap();
        let want: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        assert!(same(&got, &want));
        let mut got = [0.0f32; 32];
        dequantize_row_into(DType::F16, &bytes, &mut got).unwrap();
        let want: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| Float16::from_bits(u16::from_le_bytes(*c)).to_f32())
            .collect();
        assert!(same(&got, &want));
        dequantize_row_into(DType::BF16, &bytes, &mut got).unwrap();
        let want: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| BFloat16::from_bits(u16::from_le_bytes(*c)).to_f32())
            .collect();
        assert!(same(&got, &want));
        assert!(dequantize_row_into(DType::F32, &bytes[..63], &mut got[..16]).is_err());
    }

    #[test]
    fn blocks_match_ggml_loops() {
        check(DType::Q4_0, oracle::q4_0);
        check(DType::Q4_1, oracle::q4_1);
        check(DType::Q5_0, oracle::q5_0);
        check(DType::Q5_1, oracle::q5_1);
        check(DType::Q8_0, oracle::q8_0);
        check(DType::Q8_1, oracle::q8_1);
        check(DType::Q2K, oracle::q2_k);
        check(DType::Q3K, oracle::q3_k);
        check(DType::Q4K, oracle::q4_k);
        check(DType::Q5K, oracle::q5_k);
        check(DType::Q6K, oracle::q6_k);
        check(DType::Q8K, oracle::q8_k);
        check(DType::IQ2XXS, oracle::iq2_xxs);
        check(DType::IQ2XS, oracle::iq2_xs);
        check(DType::IQ2S, oracle::iq2_s);
        check(DType::IQ3XXS, oracle::iq3_xxs);
        check(DType::IQ3S, oracle::iq3_s);
        check(DType::IQ1S, oracle::iq1_s);
        check(DType::IQ1M, oracle::iq1_m);
        check(DType::IQ4NL, oracle::iq4_nl);
        check(DType::IQ4XS, oracle::iq4_xs);
        check(DType::TQ1_0, oracle::tq1_0);
        check(DType::TQ2_0, oracle::tq2_0);
        check(DType::MXFP4, oracle::mxfp4);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_exactly() {
        if simd::level() != simd::Level::Avx2 {
            return;
        }
        for dtype in [DType::Q8_0, DType::Q4_0, DType::Q4K, DType::Q6K] {
            for seed in 1..60u64 {
                let n = 5 * dtype.block_elems();
                let bytes = random_bytes(seed * 104_729, 5 * dtype.block_bytes());
                let (mut fast, mut slow) = (vec![0.0; n], vec![0.0; n]);
                // SAFETY: `level()` is `Avx2`, so AVX2 was detected.
                unsafe {
                    match dtype {
                        DType::Q8_0 => avx2::q8_0(&bytes, &mut fast),
                        DType::Q4_0 => avx2::q4_0(&bytes, &mut fast),
                        DType::Q4K => avx2::q4_k(&bytes, &mut fast),
                        _ => avx2::q6_k(&bytes, &mut fast),
                    }
                }
                scalar_rows(dtype, &bytes, &mut slow).unwrap();
                assert!(same(&fast, &slow), "{dtype} seed {seed}");
            }
        }
    }

    #[test]
    fn hand_computed_blocks() {
        let mut q8 = vec![0u8; 34];
        q8[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        q8[2] = 4;
        q8[3] = 0xFE;
        q8[33] = 0x80;
        let mut y = [0.0f32; 32];
        dequantize_row_into(DType::Q8_0, &q8, &mut y).unwrap();
        assert_eq!((y[0], y[1], y[2], y[31]), (2.0, -1.0, 0.0, -64.0));

        let mut q4 = vec![0u8; 18];
        q4[..2].copy_from_slice(&0x4000u16.to_le_bytes());
        q4[2] = 0xF0;
        q4[17] = 0x1F;
        dequantize_row_into(DType::Q4_0, &q4, &mut y).unwrap();
        assert_eq!((y[0], y[16], y[15], y[31]), (-16.0, 14.0, 14.0, -14.0));

        let mut q5 = vec![0u8; 22];
        q5[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q5[2..6].copy_from_slice(&0x0001_0001u32.to_le_bytes());
        q5[6] = 0x03;
        dequantize_row_into(DType::Q5_0, &q5, &mut y).unwrap();
        assert_eq!((y[0], y[16], y[1], y[17]), (3.0, 0.0, -16.0, -16.0));

        let mut k4 = vec![0u8; 144];
        k4[..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        k4[2..4].copy_from_slice(&0x3C00u16.to_le_bytes());
        k4[4..8].copy_from_slice(&[2, 1, 0, 0]);
        k4[8..12].copy_from_slice(&[3, 0, 0, 0]);
        k4[16] = 0x75;
        let mut wide = [0.0f32; 256];
        dequantize_row_into(DType::Q4K, &k4, &mut wide).unwrap();
        assert_eq!(
            (wide[0], wide[32], wide[1], wide[33]),
            (7.0, 7.0, -3.0, 0.0)
        );

        let mut k6 = vec![0u8; 210];
        k6[208..].copy_from_slice(&0x3C00u16.to_le_bytes());
        k6[0] = 0x0F;
        k6[128] = 0x03;
        k6[192] = 3;
        let mut y = [0.0f32; 256];
        dequantize_row_into(DType::Q6K, &k6, &mut y).unwrap();
        assert_eq!((y[0], y[1]), (93.0, -96.0));
    }

    fn decode(dtype: DType, bytes: &[u8]) -> Vec<f32> {
        let mut y = vec![0.0; dtype.block_elems()];
        dequantize_row_into(dtype, bytes, &mut y).unwrap();
        y
    }

    #[test]
    fn hand_computed_iq_blocks() {
        let one = 0x3C00u16.to_le_bytes();

        let mut nl = vec![0u8; 18];
        nl[..2].copy_from_slice(&one);
        nl[2] = 0xF0;
        let y = decode(DType::IQ4NL, &nl);
        assert_eq!((y[0], y[16], y[1], y[17]), (-127.0, 113.0, -127.0, -127.0));

        let mut xs = vec![0u8; 136];
        xs[..2].copy_from_slice(&one);
        xs[2..4].copy_from_slice(&0xAAAAu16.to_le_bytes());
        xs[4..8].fill(0x11);
        xs[8] = 0x08;
        let y = decode(DType::IQ4XS, &xs);
        assert_eq!((y[0], y[16], y[255]), (1.0, -127.0, -127.0));

        let mut xxs = vec![0u8; 98];
        xxs[..2].copy_from_slice(&one);
        xxs[2] = 3;
        xxs[66..70].copy_from_slice(&0x1000_0001u32.to_le_bytes());
        let y = decode(DType::IQ3XXS, &xxs);
        assert_eq!(y[..8], [-9.0, 9.0, 3.0, 3.0, 3.0, 3.0, 3.0, -3.0]);
        assert_eq!(y[8], 3.0);

        let mut s3 = vec![0u8; 110];
        s3[..2].copy_from_slice(&one);
        s3[2] = 2;
        s3[74] = 1;
        let y = decode(DType::IQ3S, &s3);
        assert_eq!(y[..8], [-5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);

        let mut mx = vec![0u8; 17];
        mx[0] = 127;
        mx[1] = 0x21;
        mx[2] = 0xF5;
        let y = decode(DType::MXFP4, &mx);
        assert_eq!((y[0], y[16], y[1], y[17]), (0.5, 1.0, 3.0, -6.0));

        let mut t2 = vec![0u8; 66];
        t2[0] = 0b11_10_01_00;
        t2[64..].copy_from_slice(&0x4000u16.to_le_bytes());
        let y = decode(DType::TQ2_0, &t2);
        assert_eq!(
            (y[0], y[32], y[64], y[96], y[1]),
            (-2.0, 0.0, 2.0, 4.0, -2.0)
        );

        let mut t1 = vec![0u8; 54];
        t1[0] = 255;
        t1[1] = 128;
        t1[52..].copy_from_slice(&0x4000u16.to_le_bytes());
        let y = decode(DType::TQ1_0, &t1);
        assert_eq!((y[0], y[32], y[64], y[1], y[2]), (2.0, 2.0, 2.0, 0.0, -2.0));
    }

    #[test]
    fn rejects_bad_lengths_and_dtypes() {
        let mut y = [0.0f32; 32];
        assert_eq!(
            dequantize_row_into(DType::Q8_0, &[0; 33], &mut y),
            Err(NuminaError::ByteLength {
                expected: 34,
                got: 33
            })
        );
        assert_eq!(
            dequantize_row_into(DType::Q8_0, &[0; 34], &mut y[..31]),
            Err(NuminaError::BlockAlignment {
                dtype: DType::Q8_0,
                elems: 31
            })
        );
        assert!(matches!(
            dequantize_row_into(DType::I32, &[0; 128], &mut y),
            Err(NuminaError::UnsupportedDType { .. })
        ));
        let a = Array::zeros(DType::Q8_0, Shape::new(vec![1, 32]).unwrap()).unwrap();
        assert!(matches!(
            dequantize(&a, DType::I32),
            Err(NuminaError::UnsupportedDType { .. })
        ));
    }

    #[test]
    fn garbage_bytes_do_not_panic() {
        for dtype in DType::ALL
            .into_iter()
            .filter(|t| t.kind() == DTypeKind::Quantized)
        {
            for seed in 1..40u64 {
                let bytes = random_bytes(seed * 7919, 3 * dtype.block_bytes());
                let mut y = vec![0.0; 3 * dtype.block_elems()];
                let _ = dequantize_row_into(dtype, &bytes, &mut y);
                let ones = vec![0xFFu8; 3 * dtype.block_bytes()];
                let _ = dequantize_row_into(dtype, &ones, &mut y);
            }
        }
    }

    #[test]
    fn arrays_dequantize_to_each_target() {
        let size = DType::Q4K.block_bytes();
        let mut bytes = random_bytes(5, 4 * size);
        for b in bytes.chunks_mut(size) {
            b[..2].copy_from_slice(&0x2C00u16.to_le_bytes());
            b[2..4].copy_from_slice(&0x2000u16.to_le_bytes());
        }
        let shape = Shape::new(vec![2, 512]).unwrap();
        let a = Array::from_bytes(DType::Q4K, shape, &bytes).unwrap();
        let wide = dequantize(&a, DType::F32).unwrap();
        assert_eq!(wide.shape().dims(), &[2, 512]);
        let mut expected = vec![0.0; 1024];
        dequantize_row_into(DType::Q4K, &bytes, &mut expected).unwrap();
        assert!(same(&wide.to_vec::<f32>().unwrap(), &expected));
        for target in [DType::F16, DType::BF16] {
            let narrow = dequantize(&a, target).unwrap();
            let back = cast(&narrow, DType::F32).unwrap();
            let rounded = cast(&cast(&wide, target).unwrap(), DType::F32).unwrap();
            assert!(same(
                &back.to_vec::<f32>().unwrap(),
                &rounded.to_vec::<f32>().unwrap()
            ));
        }
        let rows = a.slice(0, 1, 2, 1).unwrap();
        let second = dequantize(&rows, DType::F32).unwrap();
        assert!(same(&second.to_vec::<f32>().unwrap(), &expected[512..]));
        let strided = a.slice(1, 256, 512, 1).unwrap();
        let tail = dequantize(&strided, DType::F32).unwrap();
        let mut want = expected[256..512].to_vec();
        want.extend_from_slice(&expected[768..]);
        assert!(same(&tail.to_vec::<f32>().unwrap(), &want));
        let plain = Array::from_slice(Shape::new(vec![2]).unwrap(), &[1.5f64, -2.0]).unwrap();
        assert_eq!(
            dequantize(&plain, DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [1.5, -2.0]
        );
    }
}
