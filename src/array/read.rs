use super::cast::{cast_slice, read_element};
use crate::dtype::{DType, Element};
use crate::error::{NuminaError, Result};
use crate::layout::{Layout, Shape};
use crate::storage::AlignedBytes;
use std::ops::Range;

pub(super) fn unit_layout(dtype: DType, layout: &Layout) -> Result<Layout> {
    let block = dtype.block_elems();
    if block == 1 {
        return Ok(layout.clone());
    }
    let misaligned = |elems: usize| NuminaError::BlockAlignment { dtype, elems };
    let Some((&inner, outer)) = layout.shape().dims().split_last() else {
        return Err(misaligned(1));
    };
    if inner % block != 0 {
        return Err(misaligned(inner));
    }
    if !layout.offset().is_multiple_of(block) {
        return Err(misaligned(layout.offset()));
    }
    let strides = layout.strides();
    if inner > 1 && strides[outer.len()] != 1 {
        return Err(misaligned(inner));
    }
    let mut unit_strides = Vec::with_capacity(strides.len());
    for &stride in &strides[..outer.len()] {
        if stride % block as isize != 0 {
            return Err(misaligned(stride.unsigned_abs()));
        }
        unit_strides.push(stride / block as isize);
    }
    unit_strides.push(1);
    let mut dims = outer.to_vec();
    dims.push(inner / block);
    Layout::from_parts(Shape::new(dims)?, unit_strides, layout.offset() / block)
}

pub(super) fn check_layout(dtype: DType, layout: &Layout, storage_len: usize) -> Result<()> {
    let units = unit_layout(dtype, layout)?;
    let Some(span) = units.span() else {
        return Ok(());
    };
    let span_end = span.end.saturating_mul(dtype.block_bytes());
    if span_end > storage_len {
        return Err(NuminaError::ViewOutOfBounds {
            span_end,
            storage_len,
        });
    }
    Ok(())
}

pub(super) fn check_bool(dtype: DType, layout: &Layout, bytes: &[u8]) -> Result<()> {
    if dtype != DType::Bool {
        return Ok(());
    }
    let reached = layout
        .span()
        .and_then(|span| bytes.get(span))
        .unwrap_or_default();
    if reached.iter().any(|&b| b > 1) {
        return Err(NuminaError::InvalidBitPattern { dtype });
    }
    Ok(())
}

fn bytes_at(bytes: &[u8], start: usize, len: usize) -> Result<&[u8]> {
    let end = start.saturating_add(len);
    bytes.get(start..end).ok_or(NuminaError::ViewOutOfBounds {
        span_end: end,
        storage_len: bytes.len(),
    })
}

pub(super) fn gather(dtype: DType, layout: &Layout, bytes: &[u8]) -> Result<AlignedBytes> {
    let units = unit_layout(dtype, layout)?;
    let item = dtype.block_bytes();
    let total = units
        .numel()
        .checked_mul(item)
        .ok_or_else(|| NuminaError::ShapeOverflow {
            dims: layout.shape().dims().to_vec(),
        })?;
    let mut out = AlignedBytes::zeroed(total)?;
    if total == 0 {
        return Ok(out);
    }
    if units.is_contiguous() {
        let start = units.offset().saturating_mul(item);
        out.as_mut_slice()
            .copy_from_slice(bytes_at(bytes, start, total)?);
    } else {
        for (dst, offset) in out
            .as_mut_slice()
            .chunks_exact_mut(item)
            .zip(units.offsets())
        {
            dst.copy_from_slice(bytes_at(bytes, offset * item, item)?);
        }
    }
    Ok(out)
}

pub(super) fn expect_dtype<T: Element>(dtype: DType) -> Result<()> {
    if dtype != T::DTYPE {
        return Err(NuminaError::DTypeMismatch {
            expected: T::DTYPE,
            got: dtype,
        });
    }
    Ok(())
}

pub(super) fn contiguous_range<T: Element>(
    dtype: DType,
    layout: &Layout,
    bytes_len: usize,
) -> Result<Range<usize>> {
    expect_dtype::<T>(dtype)?;
    if !layout.is_contiguous() {
        return Err(NuminaError::NotContiguous);
    }
    if layout.numel() == 0 {
        return Ok(0..0);
    }
    let size = dtype.block_bytes();
    let start = layout.offset().saturating_mul(size);
    let end = layout.numel().saturating_mul(size).saturating_add(start);
    if end > bytes_len {
        return Err(NuminaError::ViewOutOfBounds {
            span_end: end,
            storage_len: bytes_len,
        });
    }
    Ok(start..end)
}

pub(super) fn as_slice<'a, T: Element>(
    dtype: DType,
    layout: &Layout,
    bytes: &'a [u8],
) -> Result<&'a [T]> {
    let range = contiguous_range::<T>(dtype, layout, bytes.len())?;
    cast_slice(bytes_at(bytes, range.start, range.len())?)
}

pub(super) fn to_vec<T: Element>(dtype: DType, layout: &Layout, bytes: &[u8]) -> Result<Vec<T>> {
    expect_dtype::<T>(dtype)?;
    let size = dtype.block_bytes();
    layout
        .offsets()
        .map(|offset| read_element(bytes_at(bytes, offset * size, size)?))
        .collect()
}

pub(super) fn get<T: Element>(
    dtype: DType,
    layout: &Layout,
    bytes: &[u8],
    index: &[usize],
) -> Result<T> {
    expect_dtype::<T>(dtype)?;
    let offset = layout.index_offset(index)?;
    let size = dtype.block_bytes();
    read_element(bytes_at(bytes, offset * size, size)?)
}

#[cfg(test)]
mod tests {
    use crate::array::{Array, ArrayView, NdArray};
    use crate::cpu;
    use crate::dtype::DType;
    use crate::error::NuminaError;
    use crate::layout::{Layout, Shape};

    fn shape<const N: usize>(dims: [usize; N]) -> Shape {
        Shape::try_from(dims).unwrap()
    }

    #[test]
    fn empty_views_past_storage_read_as_empty() {
        let a = Array::from_slice(shape([5]), &[1i32, 2, 3, 4, 5]).unwrap();
        let e = a.slice(0, 0, 5, 4).unwrap().slice(0, 2, 2, 1).unwrap();
        assert_eq!(e.numel(), 0);
        assert!(e.layout().offset() > 5);
        for dtype in [DType::I32, DType::F32, DType::F16] {
            let c = e.to_dtype(dtype).unwrap();
            assert_eq!((c.dtype(), c.numel()), (dtype, 0));
            assert_eq!(c.layout().offset(), 0);
        }
        let c = e.contiguous().unwrap();
        assert_eq!((c.numel(), c.layout().offset()), (0, 0));
        assert!(e.as_slice::<i32>().unwrap().is_empty());
        assert!(e.to_vec::<i32>().unwrap().is_empty());
        let added = cpu::add(&e, &e).unwrap();
        assert_eq!(added.shape().dims(), &[0]);
        let cond = e.to_dtype(DType::Bool).unwrap();
        assert_eq!(cpu::select(&cond, &e, &e).unwrap().numel(), 0);
    }

    #[test]
    fn bool_bytes_above_one_are_rejected() {
        let bad = Array::from_bytes(DType::Bool, shape([3]), &[0, 1, 2]);
        assert!(matches!(bad, Err(NuminaError::InvalidBitPattern { .. })));
        assert!(Array::from_bytes(DType::Bool, shape([3]), &[0, 1, 1]).is_ok());
        let bytes = [0u8, 1, 7, 0];
        let layout = Layout::contiguous(shape([2])).unwrap();
        assert!(ArrayView::new(DType::Bool, layout.clone(), &bytes).is_ok());
        let far = layout.slice(0, 0, 2, 1).unwrap();
        assert!(ArrayView::new(DType::Bool, far, &bytes[1..]).is_err());
        let wide = Layout::contiguous(shape([4])).unwrap();
        assert!(ArrayView::new(DType::Bool, wide, &bytes).is_err());
    }

    #[test]
    fn empty_view_with_far_offset_copies() {
        let bytes = [0u8; 16];
        let l = Layout::from_parts(shape([0]), vec![1], 100).unwrap();
        let v = ArrayView::new(DType::F32, l, &bytes).unwrap();
        let o = v.to_owned().unwrap();
        assert_eq!(o.numel(), 0);
        assert_eq!(o.host_bytes().unwrap().len(), 0);
    }
}
