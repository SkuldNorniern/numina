//! Reference ops on host arrays.
//!
//! These ops exist to check other backends and to run small workloads. They are not part of the
//! stable contract: names, rounding details and performance may change between releases.
//!
//! Inputs are any [`NdArray`](crate::NdArray) with host bytes and any strided layout, otherwise
//! [`NuminaError::NotHostAccessible`](crate::NuminaError::NotHostAccessible). Outputs are new
//! contiguous [`Array`](crate::Array)s. Block dtypes are rejected with
//! [`NuminaError::UnsupportedDType`](crate::NuminaError::UnsupportedDType).
//!
//! `f16`, `bf16` and the 8-bit floats are computed in `f32` and rounded once on the way out.
//! Integers are computed in their own type with wrapping arithmetic.

mod cast;
mod simd;
mod work;

pub use cast::cast;
