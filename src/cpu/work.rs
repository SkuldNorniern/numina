use super::cast::cast_view;
use crate::array::{Array, ArrayView, NdArray};
use crate::dtype::{DType, DTypeKind, Element};
use crate::error::{NuminaError, Result};
use std::borrow::Cow;

pub(super) fn host_view<'a, A: NdArray + ?Sized>(
    op: &'static str,
    a: &'a A,
) -> Result<ArrayView<'a>> {
    let dtype = a.dtype();
    if dtype.kind() == DTypeKind::Quantized {
        return Err(NuminaError::UnsupportedDType { op, dtype });
    }
    let bytes = a.host_bytes().ok_or(NuminaError::NotHostAccessible {
        location: a.location(),
    })?;
    ArrayView::new(dtype, a.layout().clone(), bytes)
}

pub(super) fn load<'a, T: Element>(view: &ArrayView<'a>) -> Result<Cow<'a, [T]>> {
    if view.is_contiguous() {
        match view.as_slice::<T>() {
            Ok(slice) => return Ok(Cow::Borrowed(slice)),
            Err(NuminaError::Misaligned { .. }) => {}
            Err(err) => return Err(err),
        }
    }
    Ok(Cow::Owned(view.to_vec::<T>()?))
}

pub(super) fn is_promoted(dtype: DType) -> bool {
    matches!(
        dtype,
        DType::F16 | DType::BF16 | DType::F8E4M3FN | DType::F8E5M2
    )
}

pub(super) enum Work<'a> {
    Native(ArrayView<'a>),
    Promoted(Array),
}

impl<'a> Work<'a> {
    pub(super) fn new<A: NdArray + ?Sized>(op: &'static str, a: &'a A) -> Result<Self> {
        let view = host_view(op, a)?;
        if is_promoted(view.dtype()) {
            Ok(Self::Promoted(cast_view(&view, DType::F32)?))
        } else {
            Ok(Self::Native(view))
        }
    }

    pub(super) fn view(&self) -> Result<ArrayView<'_>> {
        match self {
            Self::Native(view) => Ok(view.clone()),
            Self::Promoted(array) => host_view("cpu", array),
        }
    }
}

pub(super) fn finish(out: Array, dtype: DType) -> Result<Array> {
    if out.dtype() == dtype {
        return Ok(out);
    }
    cast_view(&host_view("cpu", &out)?, dtype)
}

pub(super) fn axis_last(rank: usize, axis: usize) -> Vec<usize> {
    (0..rank).filter(|&i| i != axis).chain([axis]).collect()
}

pub(super) fn from_axis_last<T: Element>(
    data: Vec<T>,
    dims: &[usize],
    perm: &[usize],
) -> Result<Array> {
    let moved: Vec<usize> = perm.iter().map(|&i| dims[i]).collect();
    let mut inverse = vec![0; perm.len()];
    for (at, &i) in perm.iter().enumerate() {
        inverse[i] = at;
    }
    Array::from_vec(crate::layout::Shape::new(moved)?, data)?
        .permute(&inverse)?
        .contiguous()
}
