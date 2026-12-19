//! Shapes and strided layouts.

mod shape;
mod strided;

pub use shape::{Shape, broadcast_shapes};
pub use strided::{Layout, Offsets};
