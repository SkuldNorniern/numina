use super::read::gather;
use crate::dtype::{BFloat16, DType, DTypeKind, Float8E4M3Fn, Float8E5M2, Float16};
use crate::error::{NuminaError, Result};
use crate::layout::Layout;
use crate::storage::AlignedBytes;

#[derive(Clone, Copy)]
enum Num {
    Int(i128),
    Float(f64),
}

fn supported(dtype: DType) -> bool {
    matches!(
        dtype.kind(),
        DTypeKind::Float | DTypeKind::Int | DTypeKind::UInt | DTypeKind::Bool
    )
}

fn head<const N: usize>(chunk: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    for (o, b) in out.iter_mut().zip(chunk) {
        *o = *b;
    }
    out
}

fn decode(dtype: DType, c: &[u8]) -> Num {
    match dtype {
        DType::F16 => Num::Float(f64::from(
            Float16::from_bits(u16::from_le_bytes(head(c))).to_f32(),
        )),
        DType::BF16 => Num::Float(f64::from(
            BFloat16::from_bits(u16::from_le_bytes(head(c))).to_f32(),
        )),
        DType::F8E4M3FN => Num::Float(f64::from(Float8E4M3Fn::from_bits(head::<1>(c)[0]).to_f32())),
        DType::F8E5M2 => Num::Float(f64::from(Float8E5M2::from_bits(head::<1>(c)[0]).to_f32())),
        DType::F32 => Num::Float(f64::from(f32::from_le_bytes(head(c)))),
        DType::F64 => Num::Float(f64::from_le_bytes(head(c))),
        DType::I8 => Num::Int(i8::from_le_bytes(head(c)).into()),
        DType::I16 => Num::Int(i16::from_le_bytes(head(c)).into()),
        DType::I32 => Num::Int(i32::from_le_bytes(head(c)).into()),
        DType::I64 => Num::Int(i64::from_le_bytes(head(c)).into()),
        DType::U16 => Num::Int(u16::from_le_bytes(head(c)).into()),
        DType::U32 => Num::Int(u32::from_le_bytes(head(c)).into()),
        DType::U64 => Num::Int(u64::from_le_bytes(head(c)).into()),
        _ => Num::Int(head::<1>(c)[0].into()),
    }
}

fn int_range(dtype: DType) -> (i128, i128) {
    match dtype {
        DType::I8 => (i8::MIN.into(), i8::MAX.into()),
        DType::I16 => (i16::MIN.into(), i16::MAX.into()),
        DType::I32 => (i32::MIN.into(), i32::MAX.into()),
        DType::I64 => (i64::MIN.into(), i64::MAX.into()),
        DType::U8 => (0, u8::MAX.into()),
        DType::U16 => (0, u16::MAX.into()),
        DType::U32 => (0, u32::MAX.into()),
        _ => (0, u64::MAX.into()),
    }
}

fn store(out: &mut [u8], bytes: &[u8]) {
    for (o, b) in out.iter_mut().zip(bytes) {
        *o = *b;
    }
}

fn encode(dtype: DType, n: Num, out: &mut [u8]) {
    let narrow = match n {
        Num::Float(f) => f as f32,
        Num::Int(i) => i as f32,
    };
    match dtype {
        DType::F32 => store(out, &narrow.to_le_bytes()),
        DType::F64 => store(
            out,
            &match n {
                Num::Float(f) => f,
                Num::Int(i) => i as f64,
            }
            .to_le_bytes(),
        ),
        DType::F16 => store(out, &Float16::from_f32(narrow).to_bits().to_le_bytes()),
        DType::BF16 => store(out, &BFloat16::from_f32(narrow).to_bits().to_le_bytes()),
        DType::F8E4M3FN => store(out, &[Float8E4M3Fn::from_f32(narrow).to_bits()]),
        DType::F8E5M2 => store(out, &[Float8E5M2::from_f32(narrow).to_bits()]),
        DType::Bool => store(
            out,
            &[match n {
                Num::Float(f) => f != 0.0,
                Num::Int(i) => i != 0,
            } as u8],
        ),
        _ => {
            let wide = match n {
                Num::Int(i) => i,
                Num::Float(f) => f as i128,
            };
            let (low, high) = int_range(dtype);
            store(out, &(wide.clamp(low, high) as u64).to_le_bytes());
        }
    }
}

pub(super) fn convert(
    src: DType,
    layout: &Layout,
    bytes: &[u8],
    dst: DType,
) -> Result<AlignedBytes> {
    let gathered = gather(src, layout, bytes)?;
    if src == dst {
        return Ok(gathered);
    }
    for dtype in [src, dst] {
        if !supported(dtype) {
            return Err(NuminaError::UnsupportedDType {
                op: "to_dtype",
                dtype,
            });
        }
    }
    let mut out = AlignedBytes::zeroed(dst.byte_len(layout.numel())?)?;
    let from = src.block_bytes();
    let to = dst.block_bytes();
    for (d, s) in out
        .as_mut_slice()
        .chunks_exact_mut(to)
        .zip(gathered.as_slice().chunks_exact(from))
    {
        encode(dst, decode(src, s), d);
    }
    Ok(out)
}
