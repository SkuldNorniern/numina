//! Float16 (IEEE 754 half-precision) implementation.
//!
//! The canonical byte representation is the raw 16-bit IEEE-754 payload in **little-endian**.

use crate::dtype::{DTypeCandidate, FloatDType};
use std::fmt;

/// IEEE-754 half-precision floating point type.
///
/// Layout: `#[repr(transparent)]` over `u16` holding the raw IEEE-754 bits.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Float16(u16);

impl Float16 {
    /// Convert an `f32` into `Float16`, rounding to nearest, ties to even.
    ///
    /// Values past the largest finite half become infinity. NaN stays NaN and keeps its sign.
    pub fn from_f32(value: f32) -> Self {
        value.into()
    }

    /// Create a Float16 from raw bits
    pub(crate) fn from_bits(bits: u16) -> Self {
        Float16(bits)
    }

    /// Return the raw bits
    pub(crate) fn to_bits(self) -> u16 {
        self.0
    }

    /// Convert this value to `f32`.
    pub fn to_f32(self) -> f32 {
        self.into()
    }
}

impl From<f32> for Float16 {
    fn from(x: f32) -> Self {
        let bits = x.to_bits();
        let sign = (bits & 0x8000_0000) >> 16;
        let exp = bits & 0x7f80_0000;
        let man = bits & 0x007f_ffff;

        if exp == 0x7f80_0000 {
            let nan_bit = if man == 0 { 0 } else { 0x0200 };
            return Self((sign | 0x7c00 | nan_bit | (man >> 13)) as u16);
        }

        let half_exp = (exp >> 23) as i32 - 127 + 15;
        if half_exp >= 0x1f {
            return Self((sign | 0x7c00) as u16);
        }

        if half_exp <= 0 {
            if 14 - half_exp > 24 {
                return Self(sign as u16);
            }
            let man = man | 0x0080_0000;
            let shift = (14 - half_exp) as u32;
            let mut half_man = man >> shift;
            let round_bit = 1u32 << (shift - 1);
            if man & round_bit != 0 && man & (3 * round_bit - 1) != 0 {
                half_man += 1;
            }
            return Self((sign | half_man) as u16);
        }

        let packed = sign | ((half_exp as u32) << 10) | (man >> 13);
        let round_bit = 0x1000;
        if man & round_bit != 0 && man & (3 * round_bit - 1) != 0 {
            Self((packed + 1) as u16)
        } else {
            Self(packed as u16)
        }
    }
}

impl From<Float16> for f32 {
    fn from(x: Float16) -> Self {
        let bits = x.0 as u32;
        let sign = (bits & 0x8000) << 16;
        let exp = bits & 0x7c00;
        let man = bits & 0x03ff;

        if bits & 0x7fff == 0 {
            return f32::from_bits(sign);
        }
        if exp == 0x7c00 {
            if man == 0 {
                return f32::from_bits(sign | 0x7f80_0000);
            }
            return f32::from_bits(sign | 0x7fc0_0000 | (man << 13));
        }
        if exp == 0 {
            let e = (man as u16).leading_zeros() - 6;
            let exp = (127 - 15 - e) << 23;
            let man = (man << (14 + e)) & 0x007f_ffff;
            return f32::from_bits(sign | exp | man);
        }
        let exp = ((exp >> 10) + 127 - 15) << 23;
        f32::from_bits(sign | exp | (man << 13))
    }
}

impl DTypeCandidate for Float16 {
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
        true
    }

    fn is_bool(&self) -> bool {
        false
    }

    fn type_name(&self) -> &'static str {
        "float16"
    }

    unsafe fn from_bytes(bytes: &[u8]) -> Self {
        assert_eq!(bytes.len(), 2, "Float16 requires exactly 2 bytes");
        let value = u16::from_le_bytes([bytes[0], bytes[1]]);
        Float16(value)
    }

    fn to_bytes(&self) -> Vec<u8> {
        self.0.to_le_bytes().to_vec()
    }
}

impl FloatDType for Float16 {
    fn from_f32(value: f32) -> Self {
        Float16::from_f32(value)
    }

    fn to_f32(self) -> f32 {
        self.to_f32()
    }
}

impl fmt::Display for Float16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn upper_neighbour(bits: u16) -> f64 {
        if bits == 0x7bff {
            65536.0
        } else {
            f64::from(Float16(bits + 1).to_f32())
        }
    }

    #[test]
    fn float16_round_trips_every_pattern() {
        for bits in 0..=u16::MAX {
            let half = Float16(bits);
            let wide = half.to_f32();
            if wide.is_nan() {
                assert!(Float16::from(wide).to_f32().is_nan());
                assert_eq!(Float16::from(wide).0 & 0x8000, bits & 0x8000);
            } else {
                assert_eq!(Float16::from(wide).0, bits, "bits {bits:#06x}");
            }
        }
    }

    #[test]
    fn float16_rounds_to_nearest_even() {
        for bits in 0u16..0x7c00 {
            let low = f64::from(Float16(bits).to_f32());
            let mid = ((low + upper_neighbour(bits)) / 2.0) as f32;
            let even = if bits % 2 == 0 { bits } else { bits + 1 };
            for sign in [0u16, 0x8000] {
                let signed = |v: f32| if sign == 0 { v } else { -v };
                assert_eq!(Float16::from(signed(mid)).0, even | sign, "tie {bits:#06x}");
                assert_eq!(Float16::from(signed(mid.next_down())).0, bits | sign);
                assert_eq!(Float16::from(signed(mid.next_up())).0, (bits + 1) | sign);
            }
        }
        assert_eq!(Float16::from(f32::INFINITY).0, 0x7c00);
        assert_eq!(Float16::from(f32::NEG_INFINITY).0, 0xfc00);
        assert_eq!(Float16::from(f32::NAN).0, 0x7e00);
        assert_eq!(Float16::from(1e-10f32).0, 0);
        assert_eq!(Float16::from(-1e-10f32).0, 0x8000);
    }

    #[test]
    fn float16_dtype_candidate() {
        let val = Float16::from_f32(1.0);
        assert_eq!(val.size_bytes(), 2);
        assert!(val.is_float());
        assert!(!val.is_int());
        assert!(val.is_signed());
        assert!(!val.is_bool());
        assert_eq!(val.type_name(), "float16");
    }
}
