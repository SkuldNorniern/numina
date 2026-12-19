use super::shape::Shape;
use crate::error::{NuminaError, Result};
use std::ops::Range;

/// Shape, element strides and a start offset into a backing buffer.
///
/// Every constructor and view operation validates that all addressed elements
/// lie in `0..isize::MAX`, so offsets can be computed without overflow.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Layout {
    shape: Shape,
    strides: Vec<isize>,
    offset: usize,
}

impl Layout {
    /// Row-major layout starting at element 0.
    pub fn contiguous(shape: Shape) -> Result<Self> {
        Self::contiguous_at(shape, 0)
    }

    fn contiguous_at(shape: Shape, offset: usize) -> Result<Self> {
        let strides = contiguous_strides(&shape)?;
        Self::from_parts(shape, strides, offset)
    }

    /// Build a layout from explicit strides (in elements) and an offset.
    pub fn from_parts(shape: Shape, strides: Vec<isize>, offset: usize) -> Result<Self> {
        if strides.len() != shape.rank() {
            return Err(NuminaError::RankMismatch {
                expected: shape.rank(),
                got: strides.len(),
            });
        }
        span_of(&shape, &strides, offset)?;
        Ok(Self {
            shape,
            strides,
            offset,
        })
    }

    /// The shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Strides in elements.
    pub fn strides(&self) -> &[isize] {
        &self.strides
    }

    /// Offset of the first element, in elements.
    pub fn offset(&self) -> usize {
        self.offset
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// True when the elements are laid out row-major without gaps. Size-1 dimensions are ignored.
    pub fn is_contiguous(&self) -> bool {
        if self.numel() == 0 {
            return true;
        }
        let mut expected = 1usize;
        for (&dim, &stride) in self.shape.dims().iter().zip(&self.strides).rev() {
            if dim == 1 {
                continue;
            }
            if usize::try_from(stride) != Ok(expected) {
                return false;
            }
            expected *= dim;
        }
        true
    }

    /// Element range touched by this layout, or `None` when it has no elements.
    pub fn span(&self) -> Option<Range<usize>> {
        span_of(&self.shape, &self.strides, self.offset)
            .ok()
            .flatten()
    }

    /// Reorder dimensions: output axis `i` is input axis `perm[i]`.
    pub fn permute(&self, perm: &[usize]) -> Result<Self> {
        let rank = self.rank();
        if perm.len() != rank {
            return Err(NuminaError::RankMismatch {
                expected: rank,
                got: perm.len(),
            });
        }
        let mut seen = vec![false; rank];
        let mut dims = Vec::with_capacity(rank);
        let mut strides = Vec::with_capacity(rank);
        for &axis in perm {
            match seen.get_mut(axis) {
                Some(slot) if !*slot => *slot = true,
                _ => return Err(NuminaError::AxisOutOfRange { axis, rank }),
            }
            dims.push(self.shape.dims()[axis]);
            strides.push(self.strides[axis]);
        }
        Self::from_parts(Shape::new(dims)?, strides, self.offset)
    }

    /// Swap two dimensions.
    pub fn transpose(&self, a: usize, b: usize) -> Result<Self> {
        let rank = self.rank();
        for axis in [a, b] {
            if axis >= rank {
                return Err(NuminaError::AxisOutOfRange { axis, rank });
            }
        }
        let mut perm: Vec<usize> = (0..rank).collect();
        perm.swap(a, b);
        self.permute(&perm)
    }

    /// Take `start..end` with the given step along `axis`.
    pub fn slice(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        let rank = self.rank();
        let dim = *self
            .shape
            .dims()
            .get(axis)
            .ok_or(NuminaError::AxisOutOfRange { axis, rank })?;
        let out_of_range = NuminaError::SliceOutOfRange {
            axis,
            start,
            end,
            dim,
        };
        if step == 0 || start > end || end > dim {
            return Err(out_of_range);
        }
        let overflow = || NuminaError::ShapeOverflow {
            dims: self.shape.dims().to_vec(),
        };
        let stride = self.strides[axis];
        let moved = isize::try_from(start)
            .ok()
            .and_then(|s| s.checked_mul(stride))
            .and_then(|delta| self.offset.checked_add_signed(delta));
        let new_stride = isize::try_from(step)
            .ok()
            .and_then(|s| s.checked_mul(stride));
        let (moved, new_stride) = if start == end {
            (
                moved.unwrap_or(self.offset),
                new_stride.unwrap_or(isize::MAX),
            )
        } else {
            (
                moved.ok_or_else(overflow)?,
                new_stride.ok_or_else(overflow)?,
            )
        };
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims[axis] = (end - start).div_ceil(step);
        strides[axis] = new_stride;
        Self::from_parts(Shape::new(dims)?, strides, moved)
    }

    /// Broadcast to `target` with stride 0 on expanded dimensions.
    pub fn broadcast_to(&self, target: &Shape) -> Result<Self> {
        let mismatch = || NuminaError::BroadcastMismatch {
            left: self.shape.dims().to_vec(),
            right: target.dims().to_vec(),
        };
        let lead = target
            .rank()
            .checked_sub(self.rank())
            .ok_or_else(mismatch)?;
        let mut strides = vec![0isize; target.rank()];
        for (i, &dim) in self.shape.dims().iter().enumerate() {
            let wanted = target.dims()[lead + i];
            if dim == wanted {
                strides[lead + i] = self.strides[i];
            } else if dim != 1 {
                return Err(mismatch());
            }
        }
        Self::from_parts(target.clone(), strides, self.offset)
    }

    /// Reinterpret a contiguous layout with another shape of the same element count.
    pub fn reshape(&self, shape: Shape) -> Result<Self> {
        if shape.numel() != self.numel() {
            return Err(NuminaError::ShapeMismatch {
                expected: self.shape.dims().to_vec(),
                got: shape.dims().to_vec(),
            });
        }
        if !self.is_contiguous() {
            return Err(NuminaError::NotContiguous);
        }
        Self::contiguous_at(shape, self.offset)
    }

    /// Insert a dimension of extent 1 at `axis`.
    pub fn unsqueeze(&self, axis: usize) -> Result<Self> {
        let rank = self.rank();
        if axis > rank {
            return Err(NuminaError::AxisOutOfRange { axis, rank });
        }
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.insert(axis, 1);
        strides.insert(axis, 0);
        Self::from_parts(Shape::new(dims)?, strides, self.offset)
    }

    /// Remove the extent-1 dimension at `axis`.
    pub fn squeeze(&self, axis: usize) -> Result<Self> {
        let rank = self.rank();
        let dim = *self
            .shape
            .dims()
            .get(axis)
            .ok_or(NuminaError::AxisOutOfRange { axis, rank })?;
        if dim != 1 {
            let mut expected = self.shape.dims().to_vec();
            expected[axis] = 1;
            return Err(NuminaError::ShapeMismatch {
                expected,
                got: self.shape.dims().to_vec(),
            });
        }
        let mut dims = self.shape.dims().to_vec();
        let mut strides = self.strides.clone();
        dims.remove(axis);
        strides.remove(axis);
        Self::from_parts(Shape::new(dims)?, strides, self.offset)
    }

    /// Element offset of `index` in the backing buffer.
    pub fn index_offset(&self, index: &[usize]) -> Result<usize> {
        if index.len() != self.rank() {
            return Err(NuminaError::RankMismatch {
                expected: self.rank(),
                got: index.len(),
            });
        }
        let mut acc = self.offset as isize;
        for ((&i, &dim), &stride) in index.iter().zip(self.shape.dims()).zip(&self.strides) {
            if i >= dim {
                return Err(NuminaError::IndexOutOfRange {
                    index: index.to_vec(),
                    shape: self.shape.dims().to_vec(),
                });
            }
            acc = acc.wrapping_add((i as isize).wrapping_mul(stride));
        }
        Ok(acc as usize)
    }

    /// Element offsets of every element in C order.
    pub fn offsets(&self) -> Offsets<'_> {
        Offsets {
            layout: self,
            index: vec![0; self.rank()],
            current: self.offset as isize,
            remaining: self.numel(),
        }
    }
}

/// Iterator over element offsets in C order, see [`Layout::offsets`].
#[derive(Debug, Clone)]
pub struct Offsets<'a> {
    layout: &'a Layout,
    index: Vec<usize>,
    current: isize,
    remaining: usize,
}

impl Iterator for Offsets<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.remaining == 0 {
            return None;
        }
        let out = self.current as usize;
        self.remaining -= 1;
        if self.remaining > 0 {
            for axis in (0..self.index.len()).rev() {
                let stride = self.layout.strides[axis];
                self.index[axis] += 1;
                self.current = self.current.wrapping_add(stride);
                if self.index[axis] < self.layout.shape.dims()[axis] {
                    break;
                }
                let back = (self.layout.shape.dims()[axis] as isize).wrapping_mul(stride);
                self.current = self.current.wrapping_sub(back);
                self.index[axis] = 0;
            }
        }
        Some(out)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for Offsets<'_> {}

fn contiguous_strides(shape: &Shape) -> Result<Vec<isize>> {
    let mut strides = vec![0isize; shape.rank()];
    let mut running = 1usize;
    for (slot, &dim) in strides.iter_mut().zip(shape.dims()).rev() {
        *slot = match isize::try_from(running) {
            Ok(stride) => stride,
            Err(_) if shape.numel() == 0 => isize::MAX,
            Err(_) => {
                return Err(NuminaError::ShapeOverflow {
                    dims: shape.dims().to_vec(),
                });
            }
        };
        running = running.saturating_mul(dim.max(1));
    }
    Ok(strides)
}

fn span_of(shape: &Shape, strides: &[isize], offset: usize) -> Result<Option<Range<usize>>> {
    if shape.numel() == 0 {
        return Ok(None);
    }
    let overflow = || NuminaError::ShapeOverflow {
        dims: shape.dims().to_vec(),
    };
    let mut low = offset as i128;
    let mut high = low;
    for (&dim, &stride) in shape.dims().iter().zip(strides) {
        let reach = ((dim - 1) as i128)
            .checked_mul(stride as i128)
            .ok_or_else(overflow)?;
        if reach >= 0 {
            high = high.checked_add(reach).ok_or_else(overflow)?;
        } else {
            low = low.checked_add(reach).ok_or_else(overflow)?;
        }
    }
    if low < 0 || high >= isize::MAX as i128 {
        return Err(overflow());
    }
    Ok(Some(low as usize..high as usize + 1))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout<const N: usize>(dims: [usize; N]) -> Layout {
        Layout::contiguous(Shape::try_from(dims).unwrap()).unwrap()
    }

    fn offsets(l: &Layout) -> Vec<usize> {
        l.offsets().collect()
    }

    #[test]
    fn contiguous_offsets_are_sequential() {
        let l = layout([2, 3]);
        assert!(l.is_contiguous());
        assert_eq!(offsets(&l), [0, 1, 2, 3, 4, 5]);
        assert_eq!(layout([]).offsets().collect::<Vec<_>>(), [0]);
        assert_eq!(layout([2, 0]).offsets().count(), 0);
    }

    #[test]
    fn permute_matches_manual_index_math() {
        let l = layout([2, 3, 4]);
        let p = l.permute(&[2, 0, 1]).unwrap();
        assert_eq!(p.shape().dims(), &[4, 2, 3]);
        assert!(!p.is_contiguous());
        let mut manual = Vec::new();
        for k in 0..4 {
            for i in 0..2 {
                for j in 0..3 {
                    manual.push(i * 12 + j * 4 + k);
                }
            }
        }
        assert_eq!(offsets(&p), manual);
        assert_eq!(p.index_offset(&[3, 1, 2]).unwrap(), manual[3 * 6 + 5]);
        assert!(l.permute(&[0, 0, 1]).is_err());
        assert!(l.permute(&[0, 1]).is_err());
    }

    #[test]
    fn transpose_slice_and_span() {
        let t = layout([2, 3]).transpose(0, 1).unwrap();
        assert_eq!(offsets(&t), [0, 3, 1, 4, 2, 5]);
        let s = layout([4, 5]).slice(1, 1, 5, 2).unwrap();
        assert_eq!(s.shape().dims(), &[4, 2]);
        assert_eq!(offsets(&s), [1, 3, 6, 8, 11, 13, 16, 18]);
        assert_eq!(s.span(), Some(1..19));
        assert!(layout([4]).slice(0, 2, 5, 1).is_err());
        assert!(layout([4]).slice(0, 0, 4, 0).is_err());
        assert_eq!(layout([4]).slice(0, 4, 4, 1).unwrap().span(), None);
    }

    #[test]
    fn zero_size_layouts_with_huge_dims() {
        let s = Shape::new(vec![0, 1usize << 62, 2]).unwrap();
        let l = Layout::contiguous(s).unwrap();
        assert_eq!((l.numel(), l.span()), (0, None));
        let s = Shape::new(vec![usize::MAX, 2, 0]).unwrap();
        assert!(Layout::contiguous(s).is_ok());
        let s = Shape::new(vec![1usize << 62, 2]).unwrap();
        assert!(Layout::contiguous(s).is_err());
        let rev = Layout::from_parts(Shape::try_from([4]).unwrap(), vec![-1], 3).unwrap();
        let e = rev.slice(0, 4, 4, 1).unwrap();
        assert_eq!(e.numel(), 0);
        assert_eq!(rev.slice(0, 1, 1, 3).unwrap().numel(), 0);
        assert_eq!(offsets(&rev.slice(0, 1, 3, 1).unwrap()), [2, 1]);
    }

    #[test]
    fn broadcast_reshape_squeeze() {
        let b = layout([3, 1])
            .broadcast_to(&Shape::try_from([2, 3, 4]).unwrap())
            .unwrap();
        assert_eq!(b.strides(), &[0, 1, 0]);
        assert_eq!(b.numel(), 24);
        assert!(
            layout([3])
                .broadcast_to(&Shape::try_from([4]).unwrap())
                .is_err()
        );
        let r = layout([2, 6])
            .reshape(Shape::try_from([3, 4]).unwrap())
            .unwrap();
        assert_eq!(r.strides(), &[4, 1]);
        let t = layout([2, 3]).transpose(0, 1).unwrap();
        assert_eq!(
            t.reshape(Shape::try_from([6]).unwrap()),
            Err(NuminaError::NotContiguous)
        );
        let u = layout([2, 3]).unsqueeze(1).unwrap();
        assert_eq!(u.shape().dims(), &[2, 1, 3]);
        assert!(u.is_contiguous());
        assert_eq!(u.squeeze(1).unwrap().shape().dims(), &[2, 3]);
        assert!(layout([2, 3]).squeeze(0).is_err());
    }

    #[test]
    fn from_parts_rejects_unaddressable_layouts() {
        let shape = Shape::try_from([3]).unwrap();
        assert!(Layout::from_parts(shape.clone(), vec![-1], 1).is_err());
        assert!(Layout::from_parts(shape.clone(), vec![-1], 2).is_ok());
        assert!(Layout::from_parts(shape.clone(), vec![isize::MAX], 0).is_err());
        assert!(Layout::from_parts(shape, vec![1, 1], 0).is_err());
        assert!(layout([2, 2]).index_offset(&[2, 0]).is_err());
    }
}
