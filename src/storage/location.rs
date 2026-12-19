use std::fmt;

/// Device API that owns a device allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DeviceApi {
    /// AMD HIP / ROCm.
    Hip,
    /// NVIDIA CUDA.
    Cuda,
    /// Vulkan.
    Vulkan,
    /// Apple Metal.
    Metal,
}

/// Where the bytes of an array live.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Location {
    /// Host memory.
    Host,
    /// Memory on a device.
    Device {
        /// API that owns the allocation.
        api: DeviceApi,
        /// Device ordinal within that API.
        ordinal: u32,
    },
}

impl fmt::Display for DeviceApi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            DeviceApi::Hip => "hip",
            DeviceApi::Cuda => "cuda",
            DeviceApi::Vulkan => "vulkan",
            DeviceApi::Metal => "metal",
        })
    }
}

impl fmt::Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Location::Host => f.write_str("host"),
            Location::Device { api, ordinal } => write!(f, "{api}:{ordinal}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn location_display() {
        assert_eq!(Location::Host.to_string(), "host");
        let dev = Location::Device {
            api: DeviceApi::Hip,
            ordinal: 1,
        };
        assert_eq!(dev.to_string(), "hip:1");
    }
}
