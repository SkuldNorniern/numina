//! Complex number types.
//!
//! Each type stores the raw bits of its real part, then its imaginary part, little-endian.

use super::float16::Float16;
use std::fmt;

/// Complex number with `Float16` parts, stored as the raw bits of `re` then `im`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Complex32 {
    re: u16,
    im: u16,
}

/// Complex number with `f32` parts, stored as the raw bits of `re` then `im`.
///
/// Bits make `Eq` and `Hash` exact, so NaN payloads and signed zeros stay distinct.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Complex64 {
    re: u32,
    im: u32,
}

/// Complex number with `f64` parts, stored as the raw bits of `re` then `im`.
///
/// Bits make `Eq` and `Hash` exact, so NaN payloads and signed zeros stay distinct.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Complex128 {
    re: u64,
    im: u64,
}

impl Complex32 {
    /// Build from real and imaginary parts.
    pub fn new(re: Float16, im: Float16) -> Self {
        Self {
            re: re.to_bits(),
            im: im.to_bits(),
        }
    }

    /// Build from the raw bits of each part.
    pub fn from_bits(re: u16, im: u16) -> Self {
        Self { re, im }
    }

    /// Raw bits of `(re, im)`.
    pub fn to_bits(self) -> (u16, u16) {
        (self.re, self.im)
    }

    /// Real part.
    pub fn re(self) -> Float16 {
        Float16::from_bits(self.re)
    }

    /// Imaginary part.
    pub fn im(self) -> Float16 {
        Float16::from_bits(self.im)
    }
}

impl Complex64 {
    /// Build from real and imaginary parts.
    pub fn new(re: f32, im: f32) -> Self {
        Self {
            re: re.to_bits(),
            im: im.to_bits(),
        }
    }

    /// Build from the raw bits of each part.
    pub fn from_bits(re: u32, im: u32) -> Self {
        Self { re, im }
    }

    /// Raw bits of `(re, im)`.
    pub fn to_bits(self) -> (u32, u32) {
        (self.re, self.im)
    }

    /// Real part.
    pub fn re(self) -> f32 {
        f32::from_bits(self.re)
    }

    /// Imaginary part.
    pub fn im(self) -> f32 {
        f32::from_bits(self.im)
    }
}

impl Complex128 {
    /// Build from real and imaginary parts.
    pub fn new(re: f64, im: f64) -> Self {
        Self {
            re: re.to_bits(),
            im: im.to_bits(),
        }
    }

    /// Build from the raw bits of each part.
    pub fn from_bits(re: u64, im: u64) -> Self {
        Self { re, im }
    }

    /// Raw bits of `(re, im)`.
    pub fn to_bits(self) -> (u64, u64) {
        (self.re, self.im)
    }

    /// Real part.
    pub fn re(self) -> f64 {
        f64::from_bits(self.re)
    }

    /// Imaginary part.
    pub fn im(self) -> f64 {
        f64::from_bits(self.im)
    }
}

fn write_complex(
    f: &mut fmt::Formatter<'_>,
    re: impl fmt::Display,
    im: impl fmt::Display,
    im_negative: bool,
) -> fmt::Result {
    if im_negative {
        write!(f, "{re}{im}i")
    } else {
        write!(f, "{re}+{im}i")
    }
}

impl fmt::Display for Complex32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let im = self.im().to_f32();
        write_complex(f, self.re().to_f32(), im, im.is_sign_negative())
    }
}

impl fmt::Display for Complex64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_complex(f, self.re(), self.im(), self.im().is_sign_negative())
    }
}

impl fmt::Display for Complex128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_complex(f, self.re(), self.im(), self.im().is_sign_negative())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_parts_round_trip() {
        let c = Complex32::new(Float16::from_f32(1.5), Float16::from_f32(-2.0));
        assert_eq!((c.re().to_f32(), c.im().to_f32()), (1.5, -2.0));
        assert_eq!(Complex32::from_bits(c.to_bits().0, c.to_bits().1), c);
        let c = Complex64::new(1.5, -2.0);
        assert_eq!((c.re(), c.im()), (1.5, -2.0));
        assert_eq!(c.to_string(), "1.5-2i");
        assert_eq!(Complex64::new(1.1, 0.0).to_string(), "1.1+0i");
        let c = Complex128::new(1.5, 2.0);
        assert_eq!((c.re(), c.im()), (1.5, 2.0));
        assert_eq!(c.to_bits(), (1.5f64.to_bits(), 2.0f64.to_bits()));
    }
}
