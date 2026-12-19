use super::DType;
use super::types::{BFloat16, Complex32, Complex64, Complex128, Float8E4M3Fn, Float8E5M2, Float16};

/// A Rust type that can be stored in an array of a fixed [`DType`].
///
/// # Safety
/// `Self` must have exactly the size and little-endian byte layout of `DTYPE`, a
/// `DTYPE` that is not a block type, no padding, and alignment no larger than 8. Every
/// byte pattern must be a valid value, except that `bool` may only hold 0 or 1.
pub unsafe trait Element: Copy + Send + Sync + 'static {
    /// The dtype stored by this type.
    const DTYPE: DType;
}

/// View elements as their little-endian bytes.
pub fn as_bytes<T: Element>(data: &[T]) -> &[u8] {
    // SAFETY: `Element` types have no padding, so every byte of `data` is initialised, and
    // `u8` has alignment 1.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) }
}

/// A floating point [`Element`] convertible through `f32`.
pub trait Float: Element {
    /// Convert from `f32`, rounding to nearest even where precision is lost.
    fn from_f32(value: f32) -> Self;
    /// Convert to `f32`.
    fn to_f32(self) -> f32;
}

macro_rules! element {
    ($($ty:ty => $dtype:ident),* $(,)?) => {
        $(
            // SAFETY: the primitive matches the dtype's size and layout.
            unsafe impl Element for $ty {
                const DTYPE: DType = DType::$dtype;
            }
        )*
    };
}

element! {
    f32 => F32, f64 => F64,
    i8 => I8, i16 => I16, i32 => I32, i64 => I64,
    u8 => U8, u16 => U16, u32 => U32, u64 => U64,
    bool => Bool,
    Float16 => F16, BFloat16 => BF16,
    Float8E4M3Fn => F8E4M3FN, Float8E5M2 => F8E5M2,
    Complex32 => Complex32, Complex64 => Complex64, Complex128 => Complex128,
}

impl Float for f32 {
    fn from_f32(value: f32) -> Self {
        value
    }

    fn to_f32(self) -> f32 {
        self
    }
}

impl Float for f64 {
    fn from_f32(value: f32) -> Self {
        f64::from(value)
    }

    fn to_f32(self) -> f32 {
        self as f32
    }
}

macro_rules! float_wrapper {
    ($($ty:ty),* $(,)?) => {
        $(
            impl Float for $ty {
                fn from_f32(value: f32) -> Self {
                    <$ty>::from_f32(value)
                }

                fn to_f32(self) -> f32 {
                    <$ty>::to_f32(self)
                }
            }
        )*
    };
}

float_wrapper!(Float16, BFloat16, Float8E4M3Fn, Float8E5M2);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_bytes_matches_le_bytes() {
        let data = [1.5f32, -2.0];
        let expected: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(as_bytes(&data), expected.as_slice());
    }
}
