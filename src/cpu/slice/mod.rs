//! `f32` kernels over plain slices, writing into caller buffers without allocating an `Array`.
//!
//! Every reduction here runs in one fixed order that does not depend on the SIMD level or the
//! thread count, so results are bit-identical across machines with IEEE `f32` and the same
//! `libm`-backed `exp`, `ln`, `powf` and `sin_cos`. Each function states its order.

mod activation;
mod matvec;
mod norm;
mod rope;
mod select;
mod softmax;

pub use activation::{sigmoid, silu, softplus};
pub use matvec::matvec;
pub use norm::{l2_norm, rms_norm, rms_norm_in_place};
pub use rope::{RopeLayout, rope};
pub use select::{argmax_last, top_k};
pub use softmax::{log_softmax, softmax};
