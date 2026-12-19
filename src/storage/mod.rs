//! Byte storage and placement.

mod aligned;
mod location;

pub use aligned::{AlignedBytes, DEFAULT_ALIGN};
pub use location::{DeviceApi, Location};
