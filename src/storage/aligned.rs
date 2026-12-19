use crate::error::{NuminaError, Result};
use std::alloc::{self, Layout};
use std::fmt;
use std::num::NonZeroUsize;
use std::ptr::NonNull;

/// Default allocation alignment in bytes.
pub const DEFAULT_ALIGN: usize = 64;

/// Zero-initialised heap bytes with a guaranteed alignment.
pub struct AlignedBytes {
    ptr: NonNull<u8>,
    len: usize,
    align: NonZeroUsize,
}

// SAFETY: the allocation is uniquely owned and only exposed through `&self` / `&mut self` slices.
unsafe impl Send for AlignedBytes {}
// SAFETY: shared access only yields `&[u8]`; mutation needs `&mut self`.
unsafe impl Sync for AlignedBytes {}

impl AlignedBytes {
    /// Allocate `len` zeroed bytes aligned to 64 bytes.
    pub fn zeroed(len: usize) -> Result<Self> {
        Self::with_align(len, DEFAULT_ALIGN)
    }

    /// Allocate `len` zeroed bytes with the given power-of-two alignment.
    pub fn with_align(len: usize, align: usize) -> Result<Self> {
        let failed = NuminaError::Allocation { bytes: len, align };
        let layout = Layout::from_size_align(len, align).map_err(|_| failed.clone())?;
        let align = NonZeroUsize::new(align).ok_or_else(|| failed.clone())?;
        let ptr = if len == 0 {
            NonNull::new(std::ptr::without_provenance_mut::<u8>(align.get())).ok_or(failed)?
        } else {
            // SAFETY: the layout has a non-zero size.
            let raw = unsafe { alloc::alloc_zeroed(layout) };
            NonNull::new(raw).ok_or(failed)?
        };
        Ok(Self { ptr, len, align })
    }

    /// Copy `bytes` into a new 64-byte aligned buffer.
    pub fn from_slice(bytes: &[u8]) -> Result<Self> {
        let mut out = Self::zeroed(bytes.len())?;
        out.as_mut_slice().copy_from_slice(bytes);
        Ok(out)
    }

    /// Length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the buffer holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Alignment in bytes.
    pub fn align(&self) -> usize {
        self.align.get()
    }

    /// The bytes.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` initialised bytes (or dangling with `len == 0`).
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// The bytes, mutably.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: as in `as_slice`, and `&mut self` guarantees unique access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    fn layout(&self) -> Layout {
        // SAFETY: these values were accepted by `Layout::from_size_align` at construction.
        unsafe { Layout::from_size_align_unchecked(self.len, self.align.get()) }
    }
}

impl Clone for AlignedBytes {
    fn clone(&self) -> Self {
        match Self::with_align(self.len, self.align()) {
            Ok(mut out) => {
                out.as_mut_slice().copy_from_slice(self.as_slice());
                out
            }
            Err(_) => alloc::handle_alloc_error(self.layout()),
        }
    }
}

impl Drop for AlignedBytes {
    fn drop(&mut self) {
        if self.len != 0 {
            // SAFETY: allocated in `with_align` with this exact layout and not freed before.
            unsafe { alloc::dealloc(self.ptr.as_ptr(), self.layout()) }
        }
    }
}

impl fmt::Debug for AlignedBytes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedBytes")
            .field("len", &self.len)
            .field("align", &self.align)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn is_send_and_sync() {
        assert_send_sync::<AlignedBytes>();
    }

    #[test]
    fn alignment_and_contents() {
        let b = AlignedBytes::zeroed(100).unwrap();
        assert_eq!(b.as_slice().as_ptr() as usize % 64, 0);
        assert!(b.as_slice().iter().all(|&x| x == 0));
        let c = AlignedBytes::from_slice(&[1, 2, 3]).unwrap().clone();
        assert_eq!(c.as_slice(), [1, 2, 3]);
        let e = AlignedBytes::with_align(0, 256).unwrap();
        assert_eq!(e.as_slice().as_ptr() as usize % 256, 0);
        assert!(e.is_empty());
    }

    #[test]
    fn rejects_bad_requests() {
        assert!(AlignedBytes::with_align(8, 3).is_err());
        assert!(AlignedBytes::with_align(8, 0).is_err());
        assert!(AlignedBytes::zeroed(usize::MAX).is_err());
    }
}
