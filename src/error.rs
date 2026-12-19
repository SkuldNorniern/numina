//! Error type.

use crate::dtype::DType;
use crate::storage::Location;
use std::error::Error;
use std::fmt;

/// Result alias using [`NuminaError`].
pub type Result<T> = std::result::Result<T, NuminaError>;

/// Errors returned by Numina.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum NuminaError {
    /// The element count of a shape does not fit in `usize`.
    ShapeOverflow {
        /// Offending dimensions.
        dims: Vec<usize>,
    },
    /// Two shapes were required to be equal.
    ShapeMismatch {
        /// Required shape.
        expected: Vec<usize>,
        /// Shape that was given.
        got: Vec<usize>,
    },
    /// Two shapes cannot be broadcast together.
    BroadcastMismatch {
        /// Left shape.
        left: Vec<usize>,
        /// Right shape.
        right: Vec<usize>,
    },
    /// A rank did not match.
    RankMismatch {
        /// Required rank.
        expected: usize,
        /// Rank that was given.
        got: usize,
    },
    /// An axis is not below the rank.
    AxisOutOfRange {
        /// Offending axis.
        axis: usize,
        /// Rank of the array.
        rank: usize,
    },
    /// An axis appears more than once in an axis list.
    DuplicateAxis {
        /// Repeated axis.
        axis: usize,
    },
    /// An index is outside the shape.
    IndexOutOfRange {
        /// Offending index.
        index: Vec<usize>,
        /// Shape that was indexed.
        shape: Vec<usize>,
    },
    /// A slice range is outside its dimension or empty-stepped.
    SliceOutOfRange {
        /// Sliced axis.
        axis: usize,
        /// Range start.
        start: usize,
        /// Range end.
        end: usize,
        /// Extent of the axis.
        dim: usize,
    },
    /// A dtype did not match.
    DTypeMismatch {
        /// Required dtype.
        expected: DType,
        /// Dtype that was given.
        got: DType,
    },
    /// The operation does not support the dtype.
    UnsupportedDType {
        /// Operation name.
        op: &'static str,
        /// Rejected dtype.
        dtype: DType,
    },
    /// A serialized dtype id is not known.
    UnknownDTypeId(u8),
    /// A byte length did not match.
    ByteLength {
        /// Required length.
        expected: usize,
        /// Length that was given.
        got: usize,
    },
    /// The layout must be contiguous for this operation.
    NotContiguous,
    /// The bytes are not in host memory.
    NotHostAccessible {
        /// Where the bytes live.
        location: Location,
    },
    /// An element count or offset is not a multiple of the block size.
    BlockAlignment {
        /// Block dtype.
        dtype: DType,
        /// Offending element count.
        elems: usize,
    },
    /// Allocation failed or the layout is invalid.
    Allocation {
        /// Requested bytes.
        bytes: usize,
        /// Requested alignment.
        align: usize,
    },
    /// Bytes are not aligned for the requested element type.
    Misaligned {
        /// Required alignment in bytes.
        align: usize,
    },
    /// Bytes hold a value that is invalid for the dtype.
    InvalidBitPattern {
        /// Dtype that rejected the bytes.
        dtype: DType,
    },
    /// An operand value or extent is invalid for the operation.
    InvalidOperand {
        /// Operation name.
        op: &'static str,
    },
    /// A scalar is not representable in the integer dtype of the array.
    ScalarOutOfRange {
        /// Integer dtype of the array.
        dtype: DType,
    },
    /// A view reaches past its storage.
    ViewOutOfBounds {
        /// One past the last byte the view touches.
        span_end: usize,
        /// Length of the storage.
        storage_len: usize,
    },
}

impl fmt::Display for NuminaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeOverflow { dims } => write!(f, "element count of shape {dims:?} overflows"),
            Self::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected:?}, got {got:?}")
            }
            Self::BroadcastMismatch { left, right } => {
                write!(f, "cannot broadcast shapes {left:?} and {right:?}")
            }
            Self::RankMismatch { expected, got } => {
                write!(f, "rank mismatch: expected {expected}, got {got}")
            }
            Self::AxisOutOfRange { axis, rank } => {
                write!(f, "axis {axis} out of range for rank {rank}")
            }
            Self::DuplicateAxis { axis } => write!(f, "axis {axis} appears more than once"),
            Self::IndexOutOfRange { index, shape } => {
                write!(f, "index {index:?} out of range for shape {shape:?}")
            }
            Self::SliceOutOfRange {
                axis,
                start,
                end,
                dim,
            } => write!(
                f,
                "slice {start}..{end} out of range for axis {axis} of extent {dim}"
            ),
            Self::DTypeMismatch { expected, got } => {
                write!(f, "dtype mismatch: expected {expected}, got {got}")
            }
            Self::UnsupportedDType { op, dtype } => {
                write!(f, "{op} does not support dtype {dtype}")
            }
            Self::UnknownDTypeId(id) => write!(f, "unknown dtype id {id}"),
            Self::ByteLength { expected, got } => {
                write!(f, "byte length mismatch: expected {expected}, got {got}")
            }
            Self::NotContiguous => f.write_str("layout is not contiguous"),
            Self::NotHostAccessible { location } => {
                write!(f, "bytes at {location} are not host accessible")
            }
            Self::BlockAlignment { dtype, elems } => {
                write!(f, "{elems} elements are not block aligned for {dtype}")
            }
            Self::Allocation { bytes, align } => {
                write!(f, "cannot allocate {bytes} bytes aligned to {align}")
            }
            Self::Misaligned { align } => write!(f, "bytes are not aligned to {align}"),
            Self::InvalidBitPattern { dtype } => write!(f, "invalid bit pattern for {dtype}"),
            Self::InvalidOperand { op } => write!(f, "invalid operand for {op}"),
            Self::ScalarOutOfRange { dtype } => {
                write!(f, "scalar is not an integer in the range of {dtype}")
            }
            Self::ViewOutOfBounds {
                span_end,
                storage_len,
            } => write!(
                f,
                "view ends at byte {span_end}, storage has {storage_len} bytes"
            ),
        }
    }
}

impl Error for NuminaError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_is_readable() {
        let err = NuminaError::AxisOutOfRange { axis: 3, rank: 2 };
        assert_eq!(err.to_string(), "axis 3 out of range for rank 2");
    }
}
