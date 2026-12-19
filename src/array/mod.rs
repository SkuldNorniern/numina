//! Array trait, owned host arrays and borrowed views.

mod cast;
mod convert;
mod owned;
mod read;
mod view;

pub use owned::Array;
pub use view::ArrayView;

use crate::dtype::DType;
use crate::layout::{Layout, Shape};
use crate::storage::Location;

/// Backend-agnostic array. Device-backed arrays return `None` from [`host_bytes`](Self::host_bytes).
pub trait NdArray {
    /// Element type.
    fn dtype(&self) -> DType;
    /// Shape, strides and offset into the backing storage.
    fn layout(&self) -> &Layout;
    /// Where the backing storage lives.
    fn location(&self) -> Location;
    /// The whole backing storage when it is host accessible. The layout indexes into it.
    fn host_bytes(&self) -> Option<&[u8]>;

    /// Shape of the array.
    fn shape(&self) -> &Shape {
        self.layout().shape()
    }

    /// Number of dimensions.
    fn rank(&self) -> usize {
        self.layout().rank()
    }

    /// Number of elements.
    fn numel(&self) -> usize {
        self.layout().numel()
    }

    /// True when elements are row-major without gaps.
    fn is_contiguous(&self) -> bool {
        self.layout().is_contiguous()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{BFloat16, Float16};
    use crate::error::NuminaError;
    use crate::layout::Shape;

    fn shape<const N: usize>(dims: [usize; N]) -> Shape {
        Shape::try_from(dims).unwrap()
    }

    fn assert_send_sync<T: Send + Sync>() {}

    fn iota(dims: [usize; 2]) -> Array {
        let n = dims[0] * dims[1];
        Array::from_slice(shape(dims), &(0..n as i32).collect::<Vec<_>>()).unwrap()
    }

    #[test]
    fn arrays_are_send_and_sync() {
        assert_send_sync::<Array>();
        assert_send_sync::<ArrayView<'static>>();
    }

    #[test]
    fn to_vec_on_non_contiguous_views() {
        let a = iota([2, 3]);
        let t = a.transpose(0, 1).unwrap();
        assert!(!t.is_contiguous());
        assert_eq!(t.to_vec::<i32>().unwrap(), [0, 3, 1, 4, 2, 5]);
        assert!(matches!(
            t.as_slice::<i32>(),
            Err(NuminaError::NotContiguous)
        ));
        let s = a.slice(1, 1, 3, 1).unwrap();
        assert_eq!(s.to_vec::<i32>().unwrap(), [1, 2, 4, 5]);
        assert_eq!(s.get::<i32>(&[1, 0]).unwrap(), 4);
        let c = t.contiguous().unwrap();
        assert_eq!(c.as_slice::<i32>().unwrap(), [0, 3, 1, 4, 2, 5]);
        let b = iota([3, 1]).broadcast_to(&shape([3, 2])).unwrap();
        assert_eq!(b.to_vec::<i32>().unwrap(), [0, 0, 1, 1, 2, 2]);
        assert!(matches!(
            a.to_vec::<f32>(),
            Err(NuminaError::DTypeMismatch { .. })
        ));
    }

    #[test]
    fn views_share_storage_and_copy_on_write() {
        let mut a = iota([2, 2]);
        let v = a.slice(0, 1, 2, 1).unwrap();
        a.as_mut_slice::<i32>().unwrap()[2] = 99;
        assert_eq!(v.to_vec::<i32>().unwrap(), [2, 3]);
        assert_eq!(a.to_vec::<i32>().unwrap(), [0, 1, 99, 3]);
    }

    #[test]
    fn view_bounds_are_checked() {
        let bytes = [0u8; 16];
        let layout = |dims: [usize; 1]| Layout::contiguous(shape(dims)).unwrap();
        assert!(ArrayView::new(DType::F32, layout([4]), &bytes).is_ok());
        assert!(matches!(
            ArrayView::new(DType::F32, layout([5]), &bytes),
            Err(NuminaError::ViewOutOfBounds { .. })
        ));
        let shifted = Layout::from_parts(shape([4]), vec![1], 1).unwrap();
        assert!(ArrayView::new(DType::F32, shifted, &bytes).is_err());
        assert!(ArrayView::new(DType::Q4_0, layout([32]), &bytes).is_err());
        let mut blocks = [0u8; 36];
        blocks[0] = 1;
        let view = ArrayView::new(DType::Q4_0, layout([64]), &blocks).unwrap();
        assert_eq!(view.to_owned().unwrap().host_bytes().unwrap().len(), 36);
        assert!(matches!(
            ArrayView::new(DType::Q4_0, layout([33]), &blocks),
            Err(NuminaError::BlockAlignment { .. })
        ));
        assert!(view.slice(0, 0, 32, 1).is_ok());
        assert!(view.slice(0, 1, 33, 1).is_err());
        assert!(view.slice(0, 0, 64, 2).is_err());
    }

    #[test]
    fn view_reads_unaligned_bytes() {
        let mut bytes = [0u8; 9];
        bytes[1..5].copy_from_slice(&7i32.to_le_bytes());
        let layout = Layout::contiguous(shape([1])).unwrap();
        let view = ArrayView::new(DType::I32, layout, &bytes[1..5]).unwrap();
        assert_eq!(view.to_vec::<i32>().unwrap(), [7]);
    }

    #[test]
    fn dtype_conversions_round_trip() {
        let a = Array::from_slice(shape([4]), &[1.0f32, -2.5, 0.0, 65280.0]).unwrap();
        for mid in [DType::F16, DType::BF16, DType::F64] {
            let back = a.to_dtype(mid).unwrap().to_dtype(DType::F32).unwrap();
            assert_eq!(
                back.to_vec::<f32>().unwrap(),
                [1.0, -2.5, 0.0, 65280.0],
                "{mid}"
            );
        }
        let half = a.to_dtype(DType::F16).unwrap();
        assert_eq!(half.get::<Float16>(&[1]).unwrap().to_f32(), -2.5);
        assert_eq!(
            a.to_dtype(DType::BF16)
                .unwrap()
                .get::<BFloat16>(&[3])
                .unwrap(),
            BFloat16::from_f32(65280.0)
        );
        let i = Array::from_slice(shape([3]), &[-1i64, 300, i64::MAX]).unwrap();
        let narrow = i.to_dtype(DType::U8).unwrap();
        assert_eq!(narrow.to_vec::<u8>().unwrap(), [0, 255, 255]);
        let wide = i
            .to_dtype(DType::I32)
            .unwrap()
            .to_dtype(DType::I64)
            .unwrap();
        assert_eq!(wide.to_vec::<i64>().unwrap(), [-1, 300, i32::MAX as i64]);
        let f = Array::from_slice(shape([3]), &[f32::NAN, 1e30, -0.5]).unwrap();
        assert_eq!(
            f.to_dtype(DType::I32).unwrap().to_vec::<i32>().unwrap(),
            [0, i32::MAX, 0]
        );
        assert_eq!(
            f.to_dtype(DType::Bool).unwrap().to_vec::<bool>().unwrap(),
            [true, true, true]
        );
        assert!(matches!(
            a.to_dtype(DType::Q4_0),
            Err(NuminaError::UnsupportedDType { .. })
        ));
    }

    #[test]
    fn from_bytes_checks_length() {
        assert!(matches!(
            Array::from_bytes(DType::F32, shape([2]), &[0; 7]),
            Err(NuminaError::ByteLength {
                expected: 8,
                got: 7
            })
        ));
        assert!(Array::zeros(DType::Q8_0, shape([2, 32])).is_ok());
    }
}
