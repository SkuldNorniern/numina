//! BFloat16 (Brain Float 16-bit) implementation.
//!
//! The canonical byte representation is the raw 16-bit BF16 payload in **little-endian**.

use crate::dtype::{DTypeCandidate, FloatDType};
use std::fmt;

/// Brain Float 16-bit floating point type.
///
/// BF16 is the top 16 bits of an IEEE-754 `f32`: 1 sign bit, 8 exponent bits and 7 mantissa
/// bits. Conversion from `f32` rounds to nearest, ties to even.
///
/// Layout: `#[repr(transparent)]` over `u16` holding the raw bits.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BFloat16(u16);

impl BFloat16 {
    /// Convert an `f32` into `BFloat16`, rounding to nearest, ties to even.
    ///
    /// NaN stays a quiet NaN and keeps its sign.
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        if value.is_nan() {
            return BFloat16(((bits >> 16) | 0x0040) as u16);
        }
        let round_bit = 0x8000;
        if bits & round_bit != 0 && bits & (3 * round_bit - 1) != 0 {
            BFloat16(((bits >> 16) + 1) as u16)
        } else {
            BFloat16((bits >> 16) as u16)
        }
    }

    /// Convert this value to `f32` (lossless for the precision BF16 stores).
    pub fn to_f32(self) -> f32 {
        // Reconstruct f32 from BFloat16 bits
        let bits = (self.0 as u32) << 16;
        f32::from_bits(bits)
    }
}

impl DTypeCandidate for BFloat16 {
    fn size_bytes(&self) -> usize {
        2
    }

    fn is_float(&self) -> bool {
        true
    }

    fn is_int(&self) -> bool {
        false
    }

    fn is_signed(&self) -> bool {
        true // Floating point types are signed
    }

    fn is_bool(&self) -> bool {
        false
    }

    fn type_name(&self) -> &'static str {
        "bfloat16"
    }

    unsafe fn from_bytes(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), 2, "BFloat16 requires exactly 2 bytes");
        let value = u16::from_le_bytes([bytes[0], bytes[1]]);
        BFloat16(value)
    }

    fn to_bytes(&self) -> Vec<u8> {
        self.0.to_le_bytes().to_vec()
    }
}

impl FloatDType for BFloat16 {
    fn from_f32(value: f32) -> Self {
        BFloat16::from_f32(value)
    }

    fn to_f32(self) -> f32 {
        self.to_f32()
    }
}

impl fmt::Display for BFloat16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bfloat16_conversion() {
        let original = 3.25f32;
        let bf16 = BFloat16::from_f32(original);
        let back_to_f32 = bf16.to_f32();

        // BFloat16 has less precision, so it won't be exactly equal
        assert!((back_to_f32 - original).abs() < 0.01); // Should be reasonably close

        // Test byte conversion
        let bytes = bf16.to_bytes();
        let reconstructed = unsafe { BFloat16::from_bytes(&bytes) };
        assert_eq!(bf16, reconstructed);
    }

    #[test]
    fn bfloat16_round_trips_every_pattern() {
        for bits in 0..=u16::MAX {
            let wide = BFloat16(bits).to_f32();
            let back = BFloat16::from_f32(wide);
            if wide.is_nan() {
                assert!(back.to_f32().is_nan());
                assert_eq!(back.0 & 0x8000, bits & 0x8000);
            } else {
                assert_eq!(back.0, bits, "bits {bits:#06x}");
            }
        }
    }

    #[test]
    fn bfloat16_rounds_to_nearest_even() {
        for bits in 0u16..0x7f80 {
            let low = f64::from(BFloat16(bits).to_f32());
            let high = if bits == 0x7f7f {
                2f64.powi(128)
            } else {
                f64::from(BFloat16(bits + 1).to_f32())
            };
            let mid = ((low + high) / 2.0) as f32;
            let even = if bits % 2 == 0 { bits } else { bits + 1 };
            for sign in [0u16, 0x8000] {
                let signed = |v: f32| if sign == 0 { v } else { -v };
                assert_eq!(
                    BFloat16::from_f32(signed(mid)).0,
                    even | sign,
                    "tie {bits:#06x}"
                );
                assert_eq!(BFloat16::from_f32(signed(mid.next_down())).0, bits | sign);
                assert_eq!(
                    BFloat16::from_f32(signed(mid.next_up())).0,
                    (bits + 1) | sign
                );
            }
        }
        let nan_low_bits = f32::from_bits(0x7f80_0001);
        assert!(BFloat16::from_f32(nan_low_bits).to_f32().is_nan());
    }

    #[test]
    fn bfloat16_dtype_candidate() {
        let bf16 = BFloat16::from_f32(1.0);
        assert_eq!(bf16.size_bytes(), 2);
        assert!(bf16.is_float());
        assert!(!bf16.is_int());
        assert!(bf16.is_signed());
        assert!(!bf16.is_bool());
        assert_eq!(bf16.type_name(), "bfloat16");
    }
}
