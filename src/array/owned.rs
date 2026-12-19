use super::NdArray;
use super::cast::cast_slice_mut;
use super::convert::convert;
use super::read::{self, check_bool, check_layout};
use crate::dtype::{DType, Element};
use crate::error::{NuminaError, Result};
use crate::layout::{Layout, Shape};
use crate::storage::{AlignedBytes, Location};
use std::sync::Arc;

/// Host array with shared storage. Clones and views are cheap and share the same bytes.
#[derive(Debug, Clone)]
pub struct Array {
    dtype: DType,
    layout: Layout,
    storage: Arc<AlignedBytes>,
}

impl Array {
    fn from_storage(dtype: DType, layout: Layout, storage: Arc<AlignedBytes>) -> Result<Self> {
        check_layout(dtype, &layout, storage.len())?;
        Ok(Self {
            dtype,
            layout,
            storage,
        })
    }

    fn from_aligned(dtype: DType, shape: Shape, bytes: AlignedBytes) -> Result<Self> {
        Self::from_storage(dtype, Layout::contiguous(shape)?, Arc::new(bytes))
    }

    fn relayout(&self, layout: Layout) -> Result<Self> {
        Self::from_storage(self.dtype, layout, Arc::clone(&self.storage))
    }

    /// Zero-filled array.
    pub fn zeros(dtype: DType, shape: Shape) -> Result<Self> {
        let bytes = AlignedBytes::zeroed(dtype.byte_len(shape.numel())?)?;
        Self::from_aligned(dtype, shape, bytes)
    }

    /// Copy `data` into a new contiguous array.
    pub fn from_slice<T: Element>(shape: Shape, data: &[T]) -> Result<Self> {
        let size = std::mem::size_of_val(data);
        let expected = T::DTYPE.byte_len(shape.numel())?;
        if expected != size {
            return Err(NuminaError::ByteLength {
                expected,
                got: size,
            });
        }
        let mut bytes = AlignedBytes::zeroed(size)?;
        cast_slice_mut::<T>(bytes.as_mut_slice())?.copy_from_slice(data);
        Self::from_aligned(T::DTYPE, shape, bytes)
    }

    /// Copy `data` into a new contiguous array.
    pub fn from_vec<T: Element>(shape: Shape, data: Vec<T>) -> Result<Self> {
        Self::from_slice(shape, &data)
    }

    /// Copy raw little-endian bytes into a new contiguous array. `Bool` bytes must be 0 or 1.
    pub fn from_bytes(dtype: DType, shape: Shape, bytes: &[u8]) -> Result<Self> {
        let expected = dtype.byte_len(shape.numel())?;
        if expected != bytes.len() {
            return Err(NuminaError::ByteLength {
                expected,
                got: bytes.len(),
            });
        }
        let layout = Layout::contiguous(shape)?;
        check_bool(dtype, &layout, bytes)?;
        Self::from_storage(dtype, layout, Arc::new(AlignedBytes::from_slice(bytes)?))
    }

    /// View with dimensions reordered, see [`Layout::permute`].
    pub fn permute(&self, perm: &[usize]) -> Result<Self> {
        self.relayout(self.layout.permute(perm)?)
    }

    /// View with two dimensions swapped.
    pub fn transpose(&self, a: usize, b: usize) -> Result<Self> {
        self.relayout(self.layout.transpose(a, b)?)
    }

    /// View of `start..end` with `step` along `axis`.
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        self.relayout(self.layout.slice(axis, start, end, step)?)
    }

    /// View broadcast to `shape`.
    pub fn broadcast_to(&self, shape: &Shape) -> Result<Self> {
        self.relayout(self.layout.broadcast_to(shape)?)
    }

    /// View with another shape. The array must be contiguous.
    pub fn reshape(&self, shape: Shape) -> Result<Self> {
        self.relayout(self.layout.reshape(shape)?)
    }

    /// View with an extra dimension of extent 1.
    pub fn unsqueeze(&self, axis: usize) -> Result<Self> {
        self.relayout(self.layout.unsqueeze(axis)?)
    }

    /// View without the extent-1 dimension at `axis`.
    pub fn squeeze(&self, axis: usize) -> Result<Self> {
        self.relayout(self.layout.squeeze(axis)?)
    }

    /// This array when already contiguous, otherwise a row-major copy.
    pub fn contiguous(&self) -> Result<Self> {
        if self.layout.numel() != 0 && self.layout.is_contiguous() {
            return Ok(self.clone());
        }
        let bytes = read::gather(self.dtype, &self.layout, self.storage.as_slice())?;
        Self::from_aligned(self.dtype, self.layout.shape().clone(), bytes)
    }

    /// Elements as a slice. Needs a contiguous layout and a matching dtype.
    pub fn as_slice<T: Element>(&self) -> Result<&[T]> {
        read::as_slice(self.dtype, &self.layout, self.storage.as_slice())
    }

    /// Elements as a mutable slice, copying shared storage first. Needs a contiguous layout.
    pub fn as_mut_slice<T: Element>(&mut self) -> Result<&mut [T]> {
        let range = read::contiguous_range::<T>(self.dtype, &self.layout, self.storage.len())?;
        let bytes = Arc::make_mut(&mut self.storage).as_mut_slice();
        let len = bytes.len();
        let target = bytes
            .get_mut(range.clone())
            .ok_or(NuminaError::ViewOutOfBounds {
                span_end: range.end,
                storage_len: len,
            })?;
        cast_slice_mut(target)
    }

    /// Elements in row-major order, for any layout.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        read::to_vec(self.dtype, &self.layout, self.storage.as_slice())
    }

    /// One element.
    pub fn get<T: Element>(&self, index: &[usize]) -> Result<T> {
        read::get(self.dtype, &self.layout, self.storage.as_slice(), index)
    }

    /// Contiguous copy converted to `dtype`. Block dtypes are only accepted when unchanged.
    pub fn to_dtype(&self, dtype: DType) -> Result<Self> {
        let bytes = convert(self.dtype, &self.layout, self.storage.as_slice(), dtype)?;
        Self::from_aligned(dtype, self.layout.shape().clone(), bytes)
    }
}

impl NdArray for Array {
    fn dtype(&self) -> DType {
        self.dtype
    }

    fn layout(&self) -> &Layout {
        &self.layout
    }

    fn location(&self) -> Location {
        Location::Host
    }

    fn host_bytes(&self) -> Option<&[u8]> {
        Some(self.storage.as_slice())
    }
}
