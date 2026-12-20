//! Element types, block types and the traits tying Rust types to them.

mod element;
mod types;

pub use element::{Element, Float, as_bytes};
pub use types::{BFloat16, Complex32, Complex64, Complex128, Float8E4M3Fn, Float8E5M2, Float16};
pub(crate) use types::{f64_to_f32_odd, int_to_f32_odd};

use crate::error::{NuminaError, Result};
use std::fmt;

/// Broad class of a dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DTypeKind {
    /// Floating point.
    Float,
    /// Signed integer.
    Int,
    /// Unsigned integer.
    UInt,
    /// Boolean.
    Bool,
    /// Complex.
    Complex,
    /// Block quantized, stored only as bytes.
    Quantized,
}

/// Static facts about a [`DType`]. Fields can be added in minor releases, so get values from
/// [`DType::info`] rather than a struct literal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct DTypeInfo {
    /// Lowercase name.
    pub name: &'static str,
    /// Broad class.
    pub kind: DTypeKind,
    /// Elements per block, 1 for plain types.
    pub block_elems: usize,
    /// Bytes per block, the element size for plain types.
    pub block_bytes: usize,
}

const fn info(
    name: &'static str,
    kind: DTypeKind,
    block_elems: usize,
    block_bytes: usize,
) -> DTypeInfo {
    DTypeInfo {
        name,
        kind,
        block_elems,
        block_bytes,
    }
}

/// Element type of an array. The numeric ids are stable and safe to serialize.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
#[allow(non_camel_case_types, clippy::upper_case_acronyms)]
pub enum DType {
    /// IEEE half precision.
    F16 = 1,
    /// 32-bit float.
    F32 = 2,
    /// 64-bit float.
    F64 = 3,
    /// Brain float 16.
    BF16 = 4,
    /// 8-bit float, 4 exponent bits, finite only.
    F8E4M3FN = 6,
    /// 8-bit float, 5 exponent bits.
    F8E5M2 = 7,
    /// 8-bit signed integer.
    I8 = 10,
    /// 16-bit signed integer.
    I16 = 11,
    /// 32-bit signed integer.
    I32 = 12,
    /// 64-bit signed integer.
    I64 = 13,
    /// 8-bit unsigned integer.
    U8 = 20,
    /// 16-bit unsigned integer.
    U16 = 21,
    /// 32-bit unsigned integer.
    U32 = 22,
    /// 64-bit unsigned integer.
    U64 = 23,
    /// Boolean, one byte.
    Bool = 30,
    /// Complex with two half floats.
    Complex32 = 50,
    /// Complex with two `f32`.
    Complex64 = 51,
    /// Complex with two `f64`.
    Complex128 = 52,
    /// GGUF Q4_0 block type.
    Q4_0 = 60,
    /// GGUF Q4_1 block type.
    Q4_1 = 61,
    /// GGUF Q5_0 block type.
    Q5_0 = 62,
    /// GGUF Q5_1 block type.
    Q5_1 = 63,
    /// GGUF Q8_0 block type.
    Q8_0 = 64,
    /// GGUF Q8_1 block type.
    Q8_1 = 65,
    /// GGUF Q2_K block type.
    Q2K = 66,
    /// GGUF Q3_K block type.
    Q3K = 67,
    /// GGUF Q4_K block type.
    Q4K = 68,
    /// GGUF Q5_K block type.
    Q5K = 69,
    /// GGUF Q6_K block type.
    Q6K = 70,
    /// GGUF Q8_K block type.
    Q8K = 71,
    /// GGUF IQ2_XXS block type.
    IQ2XXS = 72,
    /// GGUF IQ2_XS block type.
    IQ2XS = 73,
    /// GGUF IQ3_XXS block type.
    IQ3XXS = 74,
    /// GGUF IQ1_S block type.
    IQ1S = 75,
    /// GGUF IQ4_NL block type.
    IQ4NL = 76,
    /// GGUF IQ3_S block type.
    IQ3S = 77,
    /// GGUF IQ2_S block type.
    IQ2S = 78,
    /// GGUF IQ4_XS block type.
    IQ4XS = 79,
    /// GGUF IQ1_M block type.
    IQ1M = 80,
    /// GGUF TQ1_0 block type.
    TQ1_0 = 81,
    /// GGUF TQ2_0 block type.
    TQ2_0 = 82,
    /// GGUF MXFP4 block type.
    MXFP4 = 83,
}

impl DType {
    /// Every dtype, in id order.
    pub const ALL: [DType; 42] = [
        DType::F16,
        DType::F32,
        DType::F64,
        DType::BF16,
        DType::F8E4M3FN,
        DType::F8E5M2,
        DType::I8,
        DType::I16,
        DType::I32,
        DType::I64,
        DType::U8,
        DType::U16,
        DType::U32,
        DType::U64,
        DType::Bool,
        DType::Complex32,
        DType::Complex64,
        DType::Complex128,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q8_0,
        DType::Q8_1,
        DType::Q2K,
        DType::Q3K,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
        DType::Q8K,
        DType::IQ2XXS,
        DType::IQ2XS,
        DType::IQ3XXS,
        DType::IQ1S,
        DType::IQ4NL,
        DType::IQ3S,
        DType::IQ2S,
        DType::IQ4XS,
        DType::IQ1M,
        DType::TQ1_0,
        DType::TQ2_0,
        DType::MXFP4,
    ];

    /// Stable numeric id.
    pub fn id(self) -> u8 {
        self as u8
    }

    /// Dtype for a stable id.
    pub fn from_id(id: u8) -> Result<Self> {
        Ok(match id {
            1 => DType::F16,
            2 => DType::F32,
            3 => DType::F64,
            4 => DType::BF16,
            6 => DType::F8E4M3FN,
            7 => DType::F8E5M2,
            10 => DType::I8,
            11 => DType::I16,
            12 => DType::I32,
            13 => DType::I64,
            20 => DType::U8,
            21 => DType::U16,
            22 => DType::U32,
            23 => DType::U64,
            30 => DType::Bool,
            50 => DType::Complex32,
            51 => DType::Complex64,
            52 => DType::Complex128,
            60 => DType::Q4_0,
            61 => DType::Q4_1,
            62 => DType::Q5_0,
            63 => DType::Q5_1,
            64 => DType::Q8_0,
            65 => DType::Q8_1,
            66 => DType::Q2K,
            67 => DType::Q3K,
            68 => DType::Q4K,
            69 => DType::Q5K,
            70 => DType::Q6K,
            71 => DType::Q8K,
            72 => DType::IQ2XXS,
            73 => DType::IQ2XS,
            74 => DType::IQ3XXS,
            75 => DType::IQ1S,
            76 => DType::IQ4NL,
            77 => DType::IQ3S,
            78 => DType::IQ2S,
            79 => DType::IQ4XS,
            80 => DType::IQ1M,
            81 => DType::TQ1_0,
            82 => DType::TQ2_0,
            83 => DType::MXFP4,
            _ => return Err(NuminaError::UnknownDTypeId(id)),
        })
    }

    /// Dtype for a GGML tensor type id as stored in GGUF files, `None` when numina has no
    /// matching dtype. These ids are not [`DType::id`].
    pub const fn from_ggml_type(id: u32) -> Option<Self> {
        Some(match id {
            0 => DType::F32,
            1 => DType::F16,
            2 => DType::Q4_0,
            3 => DType::Q4_1,
            6 => DType::Q5_0,
            7 => DType::Q5_1,
            8 => DType::Q8_0,
            9 => DType::Q8_1,
            10 => DType::Q2K,
            11 => DType::Q3K,
            12 => DType::Q4K,
            13 => DType::Q5K,
            14 => DType::Q6K,
            15 => DType::Q8K,
            16 => DType::IQ2XXS,
            17 => DType::IQ2XS,
            18 => DType::IQ3XXS,
            19 => DType::IQ1S,
            20 => DType::IQ4NL,
            21 => DType::IQ3S,
            22 => DType::IQ2S,
            23 => DType::IQ4XS,
            24 => DType::I8,
            25 => DType::I16,
            26 => DType::I32,
            27 => DType::I64,
            28 => DType::F64,
            29 => DType::IQ1M,
            30 => DType::BF16,
            34 => DType::TQ1_0,
            35 => DType::TQ2_0,
            39 => DType::MXFP4,
            _ => return None,
        })
    }

    /// GGML tensor type id for this dtype, `None` for dtypes GGML has no type for, such as
    /// unsigned integers, `bool`, complex and the 8-bit floats.
    pub const fn ggml_type(self) -> Option<u32> {
        Some(match self {
            DType::F32 => 0,
            DType::F16 => 1,
            DType::Q4_0 => 2,
            DType::Q4_1 => 3,
            DType::Q5_0 => 6,
            DType::Q5_1 => 7,
            DType::Q8_0 => 8,
            DType::Q8_1 => 9,
            DType::Q2K => 10,
            DType::Q3K => 11,
            DType::Q4K => 12,
            DType::Q5K => 13,
            DType::Q6K => 14,
            DType::Q8K => 15,
            DType::IQ2XXS => 16,
            DType::IQ2XS => 17,
            DType::IQ3XXS => 18,
            DType::IQ1S => 19,
            DType::IQ4NL => 20,
            DType::IQ3S => 21,
            DType::IQ2S => 22,
            DType::IQ4XS => 23,
            DType::I8 => 24,
            DType::I16 => 25,
            DType::I32 => 26,
            DType::I64 => 27,
            DType::F64 => 28,
            DType::IQ1M => 29,
            DType::BF16 => 30,
            DType::TQ1_0 => 34,
            DType::TQ2_0 => 35,
            DType::MXFP4 => 39,
            _ => return None,
        })
    }

    /// Static description of this dtype.
    pub const fn info(self) -> DTypeInfo {
        match self {
            DType::F16 => info("float16", DTypeKind::Float, 1, 2),
            DType::F32 => info("float32", DTypeKind::Float, 1, 4),
            DType::F64 => info("float64", DTypeKind::Float, 1, 8),
            DType::BF16 => info("bfloat16", DTypeKind::Float, 1, 2),
            DType::F8E4M3FN => info("float8_e4m3fn", DTypeKind::Float, 1, 1),
            DType::F8E5M2 => info("float8_e5m2", DTypeKind::Float, 1, 1),
            DType::I8 => info("int8", DTypeKind::Int, 1, 1),
            DType::I16 => info("int16", DTypeKind::Int, 1, 2),
            DType::I32 => info("int32", DTypeKind::Int, 1, 4),
            DType::I64 => info("int64", DTypeKind::Int, 1, 8),
            DType::U8 => info("uint8", DTypeKind::UInt, 1, 1),
            DType::U16 => info("uint16", DTypeKind::UInt, 1, 2),
            DType::U32 => info("uint32", DTypeKind::UInt, 1, 4),
            DType::U64 => info("uint64", DTypeKind::UInt, 1, 8),
            DType::Bool => info("bool", DTypeKind::Bool, 1, 1),
            DType::Complex32 => info("complex32", DTypeKind::Complex, 1, 4),
            DType::Complex64 => info("complex64", DTypeKind::Complex, 1, 8),
            DType::Complex128 => info("complex128", DTypeKind::Complex, 1, 16),
            DType::Q4_0 => info("q4_0", DTypeKind::Quantized, 32, 18),
            DType::Q4_1 => info("q4_1", DTypeKind::Quantized, 32, 20),
            DType::Q5_0 => info("q5_0", DTypeKind::Quantized, 32, 22),
            DType::Q5_1 => info("q5_1", DTypeKind::Quantized, 32, 24),
            DType::Q8_0 => info("q8_0", DTypeKind::Quantized, 32, 34),
            DType::Q8_1 => info("q8_1", DTypeKind::Quantized, 32, 36),
            DType::Q2K => info("q2_k", DTypeKind::Quantized, 256, 84),
            DType::Q3K => info("q3_k", DTypeKind::Quantized, 256, 110),
            DType::Q4K => info("q4_k", DTypeKind::Quantized, 256, 144),
            DType::Q5K => info("q5_k", DTypeKind::Quantized, 256, 176),
            DType::Q6K => info("q6_k", DTypeKind::Quantized, 256, 210),
            DType::Q8K => info("q8_k", DTypeKind::Quantized, 256, 292),
            DType::IQ2XXS => info("iq2_xxs", DTypeKind::Quantized, 256, 66),
            DType::IQ2XS => info("iq2_xs", DTypeKind::Quantized, 256, 74),
            DType::IQ3XXS => info("iq3_xxs", DTypeKind::Quantized, 256, 98),
            DType::IQ1S => info("iq1_s", DTypeKind::Quantized, 256, 50),
            DType::IQ4NL => info("iq4_nl", DTypeKind::Quantized, 32, 18),
            DType::IQ3S => info("iq3_s", DTypeKind::Quantized, 256, 110),
            DType::IQ2S => info("iq2_s", DTypeKind::Quantized, 256, 82),
            DType::IQ4XS => info("iq4_xs", DTypeKind::Quantized, 256, 136),
            DType::IQ1M => info("iq1_m", DTypeKind::Quantized, 256, 56),
            DType::TQ1_0 => info("tq1_0", DTypeKind::Quantized, 256, 54),
            DType::TQ2_0 => info("tq2_0", DTypeKind::Quantized, 256, 66),
            DType::MXFP4 => info("mxfp4", DTypeKind::Quantized, 32, 17),
        }
    }

    /// Lowercase name.
    pub fn name(self) -> &'static str {
        self.info().name
    }

    /// Broad class.
    pub fn kind(self) -> DTypeKind {
        self.info().kind
    }

    /// Elements per block, 1 for plain types.
    pub fn block_elems(self) -> usize {
        self.info().block_elems
    }

    /// Bytes per block, the element size for plain types.
    pub fn block_bytes(self) -> usize {
        self.info().block_bytes
    }

    /// True for block quantized types.
    pub fn is_block(self) -> bool {
        self.block_elems() > 1
    }

    /// Bytes needed for `numel` elements. Block types need a multiple of the block size.
    pub fn byte_len(self, numel: usize) -> Result<usize> {
        let info = self.info();
        if !numel.is_multiple_of(info.block_elems) {
            return Err(NuminaError::BlockAlignment {
                dtype: self,
                elems: numel,
            });
        }
        (numel / info.block_elems)
            .checked_mul(info.block_bytes)
            .ok_or_else(|| NuminaError::ShapeOverflow { dims: vec![numel] })
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    fn matches_layout<T: Element>() {
        assert_eq!(size_of::<T>(), T::DTYPE.block_bytes());
        assert!(align_of::<T>() <= 8);
        assert!(!T::DTYPE.is_block());
    }

    #[test]
    fn ids_round_trip_and_are_stable() {
        for dtype in DType::ALL {
            assert_eq!(DType::from_id(dtype.id()).unwrap(), dtype);
        }
        assert_eq!(DType::F32.id(), 2);
        assert_eq!(DType::BF16.id(), 4);
        assert_eq!(DType::Complex128.id(), 52);
        for reserved in [0, 5, 40, 41, 255] {
            assert_eq!(
                DType::from_id(reserved),
                Err(NuminaError::UnknownDTypeId(reserved))
            );
        }
    }

    #[test]
    fn ggml_type_ids_round_trip() {
        let mut seen = 0;
        for dtype in DType::ALL {
            if let Some(id) = dtype.ggml_type() {
                assert_eq!(DType::from_ggml_type(id), Some(dtype));
                seen += 1;
            }
        }
        assert_eq!(seen, 32);
        let mapped = (0..64).filter(|&id| DType::from_ggml_type(id).is_some());
        assert_eq!(mapped.count(), seen);
        assert_eq!(DType::Q4_0.ggml_type(), Some(2));
        assert_eq!(DType::Q6K.ggml_type(), Some(14));
        assert_eq!(DType::BF16.ggml_type(), Some(30));
        assert_eq!(DType::U8.ggml_type(), None);
        assert_eq!(DType::from_ggml_type(31), None);
        assert_eq!(DType::from_ggml_type(u32::MAX), None);
    }

    #[test]
    fn element_types_match_their_dtype() {
        matches_layout::<f32>();
        matches_layout::<f64>();
        matches_layout::<i8>();
        matches_layout::<i16>();
        matches_layout::<i32>();
        matches_layout::<i64>();
        matches_layout::<u8>();
        matches_layout::<u16>();
        matches_layout::<u32>();
        matches_layout::<u64>();
        matches_layout::<bool>();
        matches_layout::<Float16>();
        matches_layout::<BFloat16>();
        matches_layout::<Float8E4M3Fn>();
        matches_layout::<Float8E5M2>();
        matches_layout::<Complex32>();
        matches_layout::<Complex64>();
        matches_layout::<Complex128>();
    }

    #[test]
    fn block_byte_len() {
        assert_eq!(DType::F32.byte_len(5).unwrap(), 20);
        assert_eq!(DType::Q4_0.byte_len(64).unwrap(), 36);
        assert_eq!(DType::Q6K.byte_len(512).unwrap(), 420);
        assert_eq!(DType::MXFP4.byte_len(0).unwrap(), 0);
        assert_eq!(
            DType::Q8_0.byte_len(33),
            Err(NuminaError::BlockAlignment {
                dtype: DType::Q8_0,
                elems: 33
            })
        );
        assert!(DType::F64.byte_len(usize::MAX).is_err());
        assert_eq!(DType::Q8K.block_bytes(), 292);
        assert_eq!(DType::Q8K.kind(), DTypeKind::Quantized);
    }
}
