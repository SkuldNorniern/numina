//! Float8 types (E4M3FN, E5M2).
//!
//! These are compact 8-bit float-like formats used by Numina. The canonical byte representation is
//! the raw 8-bit payload.

use std::fmt;

/// Float8 in E4M3FN (finite-only) format.
///
/// Layout: `#[repr(transparent)]` over `u8` holding the raw bits.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Float8E4M3Fn(u8);

/// Float8 in E5M2 (Inf/NaN capable) format.
///
/// Layout: `#[repr(transparent)]` over `u8` holding the raw bits.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Float8E5M2(u8);

impl Float8E4M3Fn {
    /// Convert an `f32` into Float8 E4M3FN, rounding to nearest, ties to even.
    ///
    /// E4M3FN has no infinity, so values past the largest finite value 448, including infinities,
    /// saturate to it. NaN stays NaN.
    pub fn from_f32(value: f32) -> Self {
        Float8E4M3Fn(encode_e4m3fn(value))
    }

    /// Convert this value to `f32`.
    pub fn to_f32(self) -> f32 {
        decode_e4m3fn(self.0)
    }

    /// Convert an `f64` into `Float8E4M3Fn`, rounding once to nearest, ties to even and
    /// saturating like [`Float8E4M3Fn::from_f32`].
    pub fn from_f64(value: f64) -> Self {
        Self::from_f32(super::f64_to_f32_odd(value))
    }

    /// Create a value from raw bits.
    pub fn from_bits(bits: u8) -> Self {
        Float8E4M3Fn(bits)
    }

    /// Return the raw bits.
    pub fn to_bits(self) -> u8 {
        self.0
    }
}

impl Float8E5M2 {
    /// Convert an `f32` into Float8 E5M2, rounding to nearest, ties to even.
    ///
    /// Values that round past the largest finite value 57344 become infinity, so 61440 and above
    /// overflow while anything below it rounds down to 57344. NaN stays NaN.
    pub fn from_f32(value: f32) -> Self {
        Float8E5M2(encode_e5m2(value))
    }

    /// Convert this value to `f32`.
    pub fn to_f32(self) -> f32 {
        decode_e5m2(self.0)
    }

    /// Convert an `f64` into `Float8E5M2`, rounding once to nearest, ties to even and
    /// overflowing like [`Float8E5M2::from_f32`].
    pub fn from_f64(value: f64) -> Self {
        Self::from_f32(super::f64_to_f32_odd(value))
    }

    /// Create a value from raw bits.
    pub fn from_bits(bits: u8) -> Self {
        Float8E5M2(bits)
    }

    /// Return the raw bits.
    pub fn to_bits(self) -> u8 {
        self.0
    }
}

impl From<f32> for Float8E4M3Fn {
    fn from(value: f32) -> Self {
        Float8E4M3Fn::from_f32(value)
    }
}

impl From<f32> for Float8E5M2 {
    fn from(value: f32) -> Self {
        Float8E5M2::from_f32(value)
    }
}

impl From<Float8E4M3Fn> for f32 {
    fn from(value: Float8E4M3Fn) -> Self {
        value.to_f32()
    }
}

impl From<Float8E5M2> for f32 {
    fn from(value: Float8E5M2) -> Self {
        value.to_f32()
    }
}

impl fmt::Display for Float8E4M3Fn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

impl fmt::Display for Float8E5M2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_f32())
    }
}

fn encode_e4m3fn(value: f32) -> u8 {
    const EXP_BITS: i32 = 4;
    const MANT_BITS: i32 = 3;
    const BIAS: i32 = 7;
    let sign = if value.is_sign_negative() { 1u8 } else { 0u8 };
    let exp_mask = (1u8 << (EXP_BITS as u32)) - 1;
    let mant_mask = (1u8 << (MANT_BITS as u32)) - 1;

    if value.is_nan() {
        return (sign << 7) | (exp_mask << (MANT_BITS as u32)) | mant_mask;
    }

    if value == 0.0 {
        return sign << 7;
    }

    if value.is_infinite() {
        return e4m3fn_max_finite_bits(sign);
    }

    let abs = value.abs() as f64;
    let min_normal_exp = 1 - BIAS;
    let min_normal = 2f64.powi(min_normal_exp);
    let max_exp_field = exp_mask as i32;
    let max_normal_exp = max_exp_field - BIAS;
    let exp_unbiased = abs.log2().floor() as i32;

    if exp_unbiased > max_normal_exp {
        return e4m3fn_max_finite_bits(sign);
    }

    if exp_unbiased < min_normal_exp {
        let scaled = abs / min_normal * (1u32 << (MANT_BITS as u32)) as f64;
        let mant = round_to_even(scaled);
        if mant <= 0 {
            return sign << 7;
        }
        if mant >= (1 << MANT_BITS) {
            return (sign << 7) | (1u8 << (MANT_BITS as u32));
        }
        return (sign << 7) | (mant as u8);
    }

    let mut exp_unbiased = exp_unbiased;
    let base = 2f64.powi(exp_unbiased);
    let frac = abs / base - 1.0;
    let mut mant = round_to_even(frac * (1u32 << (MANT_BITS as u32)) as f64);

    if mant == (1 << MANT_BITS) {
        mant = 0;
        exp_unbiased += 1;
        if exp_unbiased > max_normal_exp {
            return e4m3fn_max_finite_bits(sign);
        }
    }

    let exp_field = (exp_unbiased + BIAS) as u8;
    let mant_field = mant as u8;
    if exp_field == exp_mask && mant_field == mant_mask {
        return e4m3fn_max_finite_bits(sign);
    }

    (sign << 7) | (exp_field << (MANT_BITS as u32)) | mant_field
}

fn decode_e4m3fn(bits: u8) -> f32 {
    const EXP_BITS: i32 = 4;
    const MANT_BITS: i32 = 3;
    const BIAS: i32 = 7;
    let sign = (bits >> 7) & 0x1;
    let exp_mask = (1u8 << (EXP_BITS as u32)) - 1;
    let mant_mask = (1u8 << (MANT_BITS as u32)) - 1;
    let exp = ((bits >> MANT_BITS) & exp_mask) as i32;
    let mant = (bits & mant_mask) as i32;

    let mut value = if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            let frac = mant as f32 / (1 << MANT_BITS) as f32;
            frac * 2f32.powi(1 - BIAS)
        }
    } else if exp == exp_mask as i32 {
        if mant == mant_mask as i32 {
            f32::NAN
        } else {
            let frac = 1.0 + mant as f32 / (1 << MANT_BITS) as f32;
            frac * 2f32.powi(exp - BIAS)
        }
    } else {
        let frac = 1.0 + mant as f32 / (1 << MANT_BITS) as f32;
        frac * 2f32.powi(exp - BIAS)
    };

    if sign == 1 {
        value = -value;
    }

    value
}

fn encode_e5m2(value: f32) -> u8 {
    const EXP_BITS: i32 = 5;
    const MANT_BITS: i32 = 2;
    const BIAS: i32 = 15;
    let sign = if value.is_sign_negative() { 1u8 } else { 0u8 };
    let exp_mask = (1u8 << (EXP_BITS as u32)) - 1;
    let mant_mask = (1u8 << (MANT_BITS as u32)) - 1;

    if value.is_nan() {
        return (sign << 7) | (exp_mask << (MANT_BITS as u32)) | 1;
    }

    if value == 0.0 {
        return sign << 7;
    }

    if value.is_infinite() {
        return (sign << 7) | (exp_mask << (MANT_BITS as u32));
    }

    let abs = value.abs() as f64;
    let min_normal_exp = 1 - BIAS;
    let min_normal = 2f64.powi(min_normal_exp);
    let max_exp_field = (exp_mask - 1) as i32;
    let max_normal_exp = max_exp_field - BIAS;
    let exp_unbiased = abs.log2().floor() as i32;

    if exp_unbiased > max_normal_exp {
        return (sign << 7) | (exp_mask << (MANT_BITS as u32));
    }

    if exp_unbiased < min_normal_exp {
        let scaled = abs / min_normal * (1u32 << (MANT_BITS as u32)) as f64;
        let mant = round_to_even(scaled);
        if mant <= 0 {
            return sign << 7;
        }
        if mant >= (1 << MANT_BITS) {
            return (sign << 7) | (1u8 << (MANT_BITS as u32));
        }
        return (sign << 7) | (mant as u8);
    }

    let mut exp_unbiased = exp_unbiased;
    let base = 2f64.powi(exp_unbiased);
    let frac = abs / base - 1.0;
    let mut mant = round_to_even(frac * (1u32 << (MANT_BITS as u32)) as f64);

    if mant == (1 << MANT_BITS) {
        mant = 0;
        exp_unbiased += 1;
        if exp_unbiased > max_normal_exp {
            return (sign << 7) | (exp_mask << (MANT_BITS as u32));
        }
    }

    let exp_field = (exp_unbiased + BIAS) as u8;
    let mant_field = mant as u8 & mant_mask;
    (sign << 7) | (exp_field << (MANT_BITS as u32)) | mant_field
}

fn decode_e5m2(bits: u8) -> f32 {
    const EXP_BITS: i32 = 5;
    const MANT_BITS: i32 = 2;
    const BIAS: i32 = 15;
    let sign = (bits >> 7) & 0x1;
    let exp_mask = (1u8 << (EXP_BITS as u32)) - 1;
    let mant_mask = (1u8 << (MANT_BITS as u32)) - 1;
    let exp = ((bits >> MANT_BITS) & exp_mask) as i32;
    let mant = (bits & mant_mask) as i32;

    let mut value = if exp == 0 {
        if mant == 0 {
            0.0
        } else {
            let frac = mant as f32 / (1 << MANT_BITS) as f32;
            frac * 2f32.powi(1 - BIAS)
        }
    } else if exp == exp_mask as i32 {
        if mant == 0 { f32::INFINITY } else { f32::NAN }
    } else {
        let frac = 1.0 + mant as f32 / (1 << MANT_BITS) as f32;
        frac * 2f32.powi(exp - BIAS)
    };

    if sign == 1 {
        value = -value;
    }

    value
}

fn round_to_even(value: f64) -> i32 {
    let floor = value.floor();
    let frac = value - floor;
    if frac > 0.5 {
        return (floor + 1.0) as i32;
    }
    if frac < 0.5 {
        return floor as i32;
    }
    let floor_i = floor as i64;
    if floor_i % 2 == 0 {
        floor_i as i32
    } else {
        (floor_i + 1) as i32
    }
}

fn e4m3fn_max_finite_bits(sign: u8) -> u8 {
    let exp_mask = (1u8 << 4) - 1;
    let mant_max_finite = (1u8 << 3) - 2;
    (sign << 7) | (exp_mask << 3) | mant_max_finite
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float8_e4m3fn_limits() {
        let max = Float8E4M3Fn::from_f32(448.0);
        assert_eq!(max.to_bits(), 0x7E);
        assert_eq!(max.to_f32(), 448.0);
        let min_normal = Float8E4M3Fn::from_bits(0x08);
        assert_eq!(min_normal.to_f32(), 0.015625);
        assert_eq!(Float8E4M3Fn::from_f32(0.015625).to_bits(), 0x08);
        let min_sub = Float8E4M3Fn::from_bits(0x01);
        assert_eq!(min_sub.to_f32(), 0.001953125);
        assert_eq!(Float8E4M3Fn::from_f32(0.001953125).to_bits(), 0x01);
        let overflow = Float8E4M3Fn::from_f32(480.0);
        assert_eq!(overflow.to_bits(), 0x7E);
        let inf = Float8E4M3Fn::from_f32(f32::INFINITY);
        assert_eq!(inf.to_bits(), 0x7E);
        let nan = Float8E4M3Fn::from_f32(f32::NAN);
        assert_eq!(nan.to_bits() & 0x7F, 0x7F);
        assert!(f32::from(Float8E4M3Fn::from_bits(0x7F)).is_nan());
    }

    #[test]
    fn float8_e5m2_limits() {
        let max = Float8E5M2::from_f32(57344.0);
        assert_eq!(max.to_bits(), 0x7B);
        assert_eq!(max.to_f32(), 57344.0);
        let min_normal = Float8E5M2::from_bits(0x04);
        assert_eq!(min_normal.to_f32(), 2f32.powi(-14));
        assert_eq!(Float8E5M2::from_f32(2f32.powi(-14)).to_bits(), 0x04);
        let min_sub = Float8E5M2::from_bits(0x01);
        assert_eq!(min_sub.to_f32(), 2f32.powi(-16));
        assert_eq!(Float8E5M2::from_f32(2f32.powi(-16)).to_bits(), 0x01);
        assert_eq!(Float8E5M2::from_f32(60000.0).to_bits(), 0x7B);
        let overflow = Float8E5M2::from_f32(61440.0);
        assert_eq!(overflow.to_bits(), 0x7C);
        let inf = Float8E5M2::from_f32(f32::INFINITY);
        assert_eq!(inf.to_bits(), 0x7C);
        let nan = Float8E5M2::from_f32(f32::NAN);
        assert_eq!(nan.to_bits() & 0x7F, 0x7D);
        assert!(f32::from(Float8E5M2::from_bits(0x7D)).is_nan());
    }

    #[test]
    fn float8_rtne_rounding() {
        let e4m3_low = Float8E4M3Fn::from_f32(1.0625);
        assert_eq!(e4m3_low.to_f32(), 1.0);
        assert_eq!(e4m3_low.to_bits(), 0x38);
        let e4m3_high = Float8E4M3Fn::from_f32(1.1875);
        assert_eq!(e4m3_high.to_f32(), 1.25);
        assert_eq!(e4m3_high.to_bits(), 0x3A);
        let e5m2_low = Float8E5M2::from_f32(1.125);
        assert_eq!(e5m2_low.to_f32(), 1.0);
        assert_eq!(e5m2_low.to_bits(), 0x3C);
        let e5m2_high = Float8E5M2::from_f32(1.375);
        assert_eq!(e5m2_high.to_f32(), 1.5);
        assert_eq!(e5m2_high.to_bits(), 0x3E);
    }

    fn check_nearest_even(decode: fn(u8) -> f32, encode: fn(f32) -> u8, last: u8, overflow: f32) {
        for bits in 0..=last {
            let low = f64::from(decode(bits));
            let high = if bits == last {
                f64::from(overflow)
            } else {
                f64::from(decode(bits + 1))
            };
            let mid = ((low + high) / 2.0) as f32;
            let even = if bits % 2 == 0 { bits } else { bits + 1 };
            let up = if bits == last { None } else { Some(bits + 1) };
            for sign in [0u8, 0x80] {
                let signed = |v: f32| if sign == 0 { v } else { -v };
                let tie = encode(signed(mid));
                let below = encode(signed(mid.next_down()));
                let above = encode(signed(mid.next_up()));
                assert_eq!(below, bits | sign, "below {bits:#04x}");
                match up {
                    Some(up) => {
                        assert_eq!(tie, even | sign, "tie {bits:#04x}");
                        assert_eq!(above, up | sign, "above {bits:#04x}");
                    }
                    None => {
                        assert_eq!(tie & 0x7f, encode(overflow) & 0x7f, "tie {bits:#04x}");
                        assert_eq!(above & 0x7f, encode(overflow) & 0x7f);
                    }
                }
            }
        }
    }

    #[test]
    fn float8_e5m2_rounds_to_nearest_even() {
        check_nearest_even(decode_e5m2, encode_e5m2, 0x7b, 65536.0);
        assert_eq!(encode_e5m2(61440.0), 0x7c);
        assert_eq!(encode_e5m2(61439.0), 0x7b);
        assert_eq!(encode_e5m2(-58000.0), 0xfb);
        assert_eq!(encode_e5m2(f32::MAX), 0x7c);
    }

    #[test]
    fn float8_e4m3fn_rounds_to_nearest_even_and_saturates() {
        check_nearest_even(decode_e4m3fn, encode_e4m3fn, 0x7d, 448.0);
        for value in [464.0f32, 480.0, 1e30, f32::MAX, f32::INFINITY] {
            assert_eq!(encode_e4m3fn(value), 0x7e);
            assert_eq!(encode_e4m3fn(-value), 0xfe);
        }
    }
}
