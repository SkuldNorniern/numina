use super::simd;
use super::work::{host_view, load};
use crate::array::{Array, ArrayView, NdArray};
use crate::dtype::{BFloat16, DType, Element, Float, Float16};
use crate::error::Result;

/// Contiguous copy of `a` converted to `dtype`.
///
/// Conversions between `f32` and `f16` or `bf16` run in bulk, other pairs follow
/// [`Array::to_dtype`]: floats round to nearest even, integers saturate.
pub fn cast<A: NdArray + ?Sized>(a: &A, dtype: DType) -> Result<Array> {
    cast_view(&host_view("cast", a)?, dtype)
}

/// # Safety
/// Implementors must be `repr(transparent)` over `u16`.
pub(super) unsafe trait Half: Float {
    fn bits(slice: &[Self]) -> &[u16] {
        // SAFETY: `Self` is transparent over `u16`, so size and alignment match.
        unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), slice.len()) }
    }

    fn bits_mut(slice: &mut [Self]) -> &mut [u16] {
        // SAFETY: `Self` is transparent over `u16`, so size and alignment match.
        unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast(), slice.len()) }
    }
}

// SAFETY: `Float16` is `repr(transparent)` over `u16`.
unsafe impl Half for Float16 {}
// SAFETY: `BFloat16` is `repr(transparent)` over `u16`.
unsafe impl Half for BFloat16 {}

pub(super) fn cast_view(view: &ArrayView<'_>, dtype: DType) -> Result<Array> {
    match (view.dtype(), dtype) {
        (DType::F16, DType::F32) => widen::<Float16>(view, simd::f16_to_f32),
        (DType::BF16, DType::F32) => widen::<BFloat16>(view, simd::bf16_to_f32),
        (DType::F32, DType::F16) => narrow::<Float16>(view, simd::f32_to_f16),
        (DType::F32, DType::BF16) => narrow::<BFloat16>(view, simd::f32_to_bf16),
        _ => view.to_dtype(dtype),
    }
}

fn widen<H: Half>(view: &ArrayView<'_>, convert: fn(&[u16], &mut [f32])) -> Result<Array> {
    let src = load::<H>(view)?;
    let mut out = Array::zeros(f32::DTYPE, view.shape().clone())?;
    convert(H::bits(&src), out.as_mut_slice::<f32>()?);
    Ok(out)
}

fn narrow<H: Half>(view: &ArrayView<'_>, convert: fn(&[f32], &mut [u16])) -> Result<Array> {
    let src = load::<f32>(view)?;
    let mut out = Array::zeros(H::DTYPE, view.shape().clone())?;
    convert(&src, H::bits_mut(out.as_mut_slice::<H>()?));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Shape;

    #[test]
    fn strided_input_converts_in_row_major_order() {
        let shape = Shape::new(vec![2, 3]).unwrap();
        let a = Array::from_slice(shape, &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let t = a.transpose(0, 1).unwrap();
        for dtype in [DType::F16, DType::BF16, DType::F64, DType::I32] {
            let c = cast(&t, dtype).unwrap();
            let back = cast(&c, DType::F32).unwrap();
            assert_eq!(
                back.to_vec::<f32>().unwrap(),
                [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
            );
            assert_eq!(c.shape().dims(), &[3, 2]);
        }
    }

    #[test]
    fn bulk_matches_element_conversion() {
        let n = 1000;
        let data: Vec<f32> = (0..n).map(|i| (i as f32 - 500.0) * 0.37).collect();
        let a = Array::from_vec(Shape::new(vec![n]).unwrap(), data).unwrap();
        for dtype in [DType::F16, DType::BF16] {
            let bulk = cast(&a, dtype).unwrap();
            let each = a.to_dtype(dtype).unwrap();
            assert_eq!(bulk.host_bytes(), each.host_bytes());
            let wide = cast(&bulk, DType::F32).unwrap();
            let wide_each = each.to_dtype(DType::F32).unwrap();
            assert_eq!(wide.host_bytes(), wide_each.host_bytes());
        }
    }
}
