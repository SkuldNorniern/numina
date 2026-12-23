use super::elementwise::{operand, zip};
use super::num::{Kernel, Num, dispatch, map2};
use super::work::{Work, host_view};
use crate::array::{Array, ArrayView, NdArray};
use crate::dtype::DType;
use crate::error::{NuminaError, Result};
use crate::layout::{Shape, broadcast_shapes};

/// Comparison producing a bool array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum CompareOp {
    /// `a == b`.
    Eq,
    /// `a != b`.
    Ne,
    /// `a < b`.
    Lt,
    /// `a <= b`.
    Le,
    /// `a > b`.
    Gt,
    /// `a >= b`.
    Ge,
}

impl CompareOp {
    fn name(self) -> &'static str {
        match self {
            Self::Eq => "eq",
            Self::Ne => "ne",
            Self::Lt => "lt",
            Self::Le => "le",
            Self::Gt => "gt",
            Self::Ge => "ge",
        }
    }

    fn test<T: Num>(self, a: T, b: T) -> bool {
        match self {
            Self::Eq => a == b,
            Self::Ne => a != b,
            Self::Lt => a < b,
            Self::Le => a <= b,
            Self::Gt => a > b,
            Self::Ge => a >= b,
        }
    }
}

struct Compare<'a> {
    op: CompareOp,
    a: ArrayView<'a>,
    b: ArrayView<'a>,
}

impl Kernel for Compare<'_> {
    type Out = Array;

    fn run<T: Num>(self) -> Result<Array> {
        let shape = broadcast_shapes(self.a.shape(), self.b.shape())?;
        let mut out = Array::zeros(DType::Bool, shape.clone())?;
        if shape.numel() == 0 {
            return Ok(out);
        }
        let a = operand::<T>(&self.a, &shape)?;
        let b = operand::<T>(&self.b, &shape)?;
        let op = self.op;
        zip(&a, &b, out.as_mut_slice::<bool>()?, |x, y, o| {
            map2(x, y, o, |x, y| op.test(x, y));
        });
        Ok(out)
    }
}

/// Elementwise comparison with NumPy broadcasting. Both dtypes must match and NaN compares
/// unequal to everything. Bool arrays compare as `u8`.
pub fn compare(
    op: CompareOp,
    a: &(impl NdArray + ?Sized),
    b: &(impl NdArray + ?Sized),
) -> Result<Array> {
    if a.dtype() != b.dtype() {
        return Err(NuminaError::DTypeMismatch {
            expected: a.dtype(),
            got: b.dtype(),
        });
    }
    if a.dtype() == DType::Bool {
        let (a, b) = (super::cast(a, DType::U8)?, super::cast(b, DType::U8)?);
        return compare(op, &a, &b);
    }
    let (wa, wb) = (Work::new(op.name(), a)?, Work::new(op.name(), b)?);
    let (va, vb) = (wa.view()?, wb.view()?);
    let dtype = va.dtype();
    dispatch(op.name(), dtype, Compare { op, a: va, b: vb })
}

macro_rules! compare_fns {
    ($($name:ident, $op:ident;)*) => {
        $(
            /// Elementwise comparison, see [`compare`].
            pub fn $name(a: &(impl NdArray + ?Sized), b: &(impl NdArray + ?Sized)) -> Result<Array> {
                compare(CompareOp::$op, a, b)
            }
        )*
    };
}

compare_fns! {
    eq, Eq;
    ne, Ne;
    lt, Lt;
    le, Le;
    gt, Gt;
    ge, Ge;
}

/// NumPy `where`: elements of `a` where `cond` is true, else of `b`, with broadcasting of all
/// three. `cond` must be bool, `a` and `b` share any non-block dtype.
pub fn select(
    cond: &(impl NdArray + ?Sized),
    a: &(impl NdArray + ?Sized),
    b: &(impl NdArray + ?Sized),
) -> Result<Array> {
    let (vc, va, vb) = (
        host_view("where", cond)?,
        host_view("where", a)?,
        host_view("where", b)?,
    );
    if vc.dtype() != DType::Bool {
        return Err(NuminaError::DTypeMismatch {
            expected: DType::Bool,
            got: vc.dtype(),
        });
    }
    if va.dtype() != vb.dtype() {
        return Err(NuminaError::DTypeMismatch {
            expected: va.dtype(),
            got: vb.dtype(),
        });
    }
    let shape: Shape = broadcast_shapes(vc.shape(), &broadcast_shapes(va.shape(), vb.shape())?)?;
    let cond = vc.broadcast_to(&shape)?.to_owned()?;
    let on_true = va.broadcast_to(&shape)?.to_owned()?;
    let on_false = vb.broadcast_to(&shape)?.to_owned()?;
    let item = va.dtype().block_bytes();
    let mut bytes = on_true.host_bytes().unwrap_or_default().to_vec();
    let other = on_false.host_bytes().unwrap_or_default();
    for ((dst, src), &keep) in bytes
        .chunks_exact_mut(item)
        .zip(other.chunks_exact(item))
        .zip(cond.as_slice::<bool>()?)
    {
        if !keep {
            dst.copy_from_slice(src);
        }
    }
    Array::from_bytes(va.dtype(), shape, &bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape<const N: usize>(dims: [usize; N]) -> Shape {
        Shape::try_from(dims).unwrap()
    }

    #[test]
    fn compare_broadcasts_and_orders_nan() {
        let a = Array::from_slice(shape([2, 1]), &[1.0f32, f32::NAN]).unwrap();
        let b = Array::from_slice(shape([3]), &[0.0f32, 1.0, 2.0]).unwrap();
        let lt = lt(&a, &b).unwrap();
        assert_eq!(lt.shape().dims(), &[2, 3]);
        assert_eq!(
            lt.to_vec::<bool>().unwrap(),
            [false, false, true, false, false, false]
        );
        assert_eq!(ne(&a, &a).unwrap().to_vec::<bool>().unwrap(), [false, true]);
        let flags = Array::from_slice(shape([2]), &[true, false]).unwrap();
        assert_eq!(
            eq(&flags, &flags).unwrap().to_vec::<bool>().unwrap(),
            [true, true]
        );
    }

    #[test]
    fn select_broadcasts_all_operands() {
        let cond = Array::from_slice(shape([2, 1]), &[true, false]).unwrap();
        let a = Array::from_slice(shape([3]), &[1i16, 2, 3]).unwrap();
        let b = Array::from_slice(shape([2, 3]), &[10i16, 20, 30, 40, 50, 60]).unwrap();
        let out = select(&cond, &a, &b).unwrap();
        assert_eq!(out.to_vec::<i16>().unwrap(), [1, 2, 3, 40, 50, 60]);
        let strided = b.transpose(0, 1).unwrap();
        let cond =
            Array::from_slice(shape([3, 2]), &[true, false, false, true, true, true]).unwrap();
        let out = select(&cond, &strided, &strided).unwrap();
        assert_eq!(out.to_vec::<i16>().unwrap(), [10, 40, 20, 50, 30, 60]);
        let not_bool = select(&a, &a, &a);
        assert!(matches!(not_bool, Err(NuminaError::DTypeMismatch { .. })));
    }
}
