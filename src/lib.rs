#![doc = include_str!("../README.md")]
#![warn(missing_docs)]

pub mod array;
pub mod cpu;
pub mod dtype;
pub mod error;
pub mod layout;
pub mod storage;

pub use array::{Array, ArrayView, NdArray};
pub use dtype::{
    BFloat16, Complex32, Complex64, Complex128, DType, DTypeInfo, DTypeKind, Element, Float,
    Float8E4M3Fn, Float8E5M2, Float16, as_bytes,
};
pub use error::{NuminaError, Result};
pub use layout::{Layout, Shape, broadcast_shapes};
pub use storage::{AlignedBytes, DeviceApi, Location};
