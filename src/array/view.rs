use super::NdArray;
use super::convert::convert;
use super::owned::Array;
use super::read::{self, check_bool, check_layout};
use crate::dtype::{DType, Element};
use crate::error::Result;
use crate::layout::{Layout, Shape};
use crate::storage::{AlignedBytes, Location};

/// Array over borrowed host bytes, for example a memory-mapped weight file.
#[derive(Debug, Clone)]
pub struct ArrayView<'a> {
    dtype: DType,
    layout: Layout,
    bytes: &'a [u8],
}

impl<'a> ArrayView<'a> {
    /// View `bytes` as `dtype` with `layout`, checking that every element lies inside `bytes`
    /// and that `Bool` bytes are 0 or 1.
    pub fn new(dtype: DType, layout: Layout, bytes: &'a [u8]) -> Result<Self> {
        check_bool(dtype, &layout, bytes)?;
        Self::unchecked(dtype, layout, bytes)
    }

    fn unchecked(dtype: DType, layout: Layout, bytes: &'a [u8]) -> Result<Self> {
        check_layout(dtype, &layout, bytes.len())?;
        Ok(Self {
            dtype,
            layout,
            bytes,
        })
    }

    fn relayout(&self, layout: Layout) -> Result<Self> {
        Self::unchecked(self.dtype, layout, self.bytes)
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

    /// View with another shape. The view must be contiguous.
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

    /// Elements as a slice. Needs a contiguous, aligned layout and a matching dtype.
    pub fn as_slice<T: Element>(&self) -> Result<&'a [T]> {
        read::as_slice(self.dtype, &self.layout, self.bytes)
    }

    /// Elements in row-major order, for any layout and any byte alignment.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        read::to_vec(self.dtype, &self.layout, self.bytes)
    }

    /// One element.
    pub fn get<T: Element>(&self, index: &[usize]) -> Result<T> {
        read::get(self.dtype, &self.layout, self.bytes, index)
    }

    /// Contiguous owned copy.
    pub fn to_owned(&self) -> Result<Array> {
        self.to_dtype(self.dtype)
    }

    /// Contiguous owned copy converted to `dtype`.
    pub fn to_dtype(&self, dtype: DType) -> Result<Array> {
        let bytes: AlignedBytes = convert(self.dtype, &self.layout, self.bytes, dtype)?;
        let shape = self.layout.shape().clone();
        Array::from_bytes(dtype, shape, bytes.as_slice())
    }
}

impl NdArray for ArrayView<'_> {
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
        Some(self.bytes)
    }
}
