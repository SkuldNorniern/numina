//! Reference ops on host arrays.
//!
//! # Stability
//!
//! [`quant`] is stable API: [`dequantize`], [`dequantize_row_into`], [`quant::dot_row`],
//! [`quant::matvec`], [`quant::matmul_input_major`], [`quant::matmul_weight_major`],
//! [`quant::has_fast_dot`] and [`quant::Q8Row`] keep their signatures and results within 0.x
//! minor releases, and the byte casts [`bf16_bytes_to_f32`], [`f32_to_bf16_bytes`], [`f16_bytes_to_f32`],
//! [`f32_to_f16_bytes`], [`f32_bytes_to_f32`] and [`u32_bytes_to_u32`] are bit-exact by contract.
//!
//! Every other op here is a reference implementation, best effort. It exists to check other
//! backends and to run small workloads. Names, signatures, rounding details and performance may
//! change between releases.
//!
//! Inputs are any [`NdArray`](crate::NdArray) with host bytes and any strided layout, otherwise
//! [`NuminaError::NotHostAccessible`](crate::NuminaError::NotHostAccessible). Outputs are new
//! contiguous [`Array`](crate::Array)s. Block dtypes are rejected with
//! [`NuminaError::UnsupportedDType`](crate::NuminaError::UnsupportedDType).
//!
//! `f16`, `bf16` and the 8-bit floats are computed in `f32` and rounded once on the way out.
//! Integers are computed in their own type with wrapping arithmetic.

mod cast;
mod compare;
mod elementwise;
mod matmul;
mod num;
pub mod quant;
mod reduce;
mod simd;
pub mod slice;
mod softmax;
mod sort;
mod work;

pub use cast::{
    bf16_bytes_to_f32, cast, f16_bytes_to_f32, f32_bytes_to_f32, f32_to_bf16_bytes,
    f32_to_f16_bytes, u32_bytes_to_u32,
};
pub use compare::{CompareOp, compare, eq, ge, gt, le, lt, ne, select};
pub use elementwise::{
    BinaryOp, UnaryOp, abs, add, add_scalar, binary, binary_scalar, cos, div, div_scalar, exp,
    gelu, log, maximum, maximum_scalar, minimum, minimum_scalar, mul, mul_scalar, neg, pow,
    pow_scalar, relu, sigmoid, silu, sin, sqrt, sub, sub_scalar, tanh, unary,
};
pub use matmul::matmul;
pub use quant::{dequantize, dequantize_row_into};
pub use reduce::{argmax, argmin, max, mean, min, prod, sum};
pub use softmax::{log_softmax, softmax};
pub use sort::{argsort, sort};
