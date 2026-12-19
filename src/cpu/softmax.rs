use super::elementwise::{BinaryOp, UnaryOp};
use super::num::{Kernel, Num, Side, dispatch};
use super::work::{Work, axis_last, finish, from_axis_last, load};
use crate::array::{Array, ArrayView, NdArray};
use crate::dtype::DType;
use crate::error::{NuminaError, Result};

struct Softmax<'a> {
    a: ArrayView<'a>,
    axis: usize,
    log: bool,
}

impl Kernel for Softmax<'_> {
    type Out = Array;

    fn run<T: Num>(self) -> Result<Array> {
        let dims = self.a.shape().dims();
        let perm = axis_last(dims.len(), self.axis);
        let mut data = load::<T>(&self.a.permute(&perm)?)?.into_owned();
        let n = dims[self.axis];
        if n > 0 {
            let mut shifted = vec![T::ZERO; n];
            let mut exps = vec![T::ZERO; n];
            for row in data.chunks_exact_mut(n) {
                let max = T::max_slice(row);
                T::binary_chunk(
                    BinaryOp::Sub,
                    Side::Slice(row),
                    Side::Splat(max),
                    &mut shifted,
                );
                T::unary_chunk(UnaryOp::Exp, &shifted, &mut exps);
                let total = T::sum_slice(&exps);
                if self.log {
                    let shift = T::unary(UnaryOp::Log, total);
                    T::binary_chunk(
                        BinaryOp::Sub,
                        Side::Slice(&shifted),
                        Side::Splat(shift),
                        row,
                    );
                } else {
                    T::binary_chunk(BinaryOp::Div, Side::Slice(&exps), Side::Splat(total), row);
                }
            }
        }
        from_axis_last(data, dims, &perm)
    }
}

fn softmax_impl(a: &(impl NdArray + ?Sized), axis: usize, log: bool) -> Result<Array> {
    let op = if log { "log_softmax" } else { "softmax" };
    let dtype = a.dtype();
    let work = Work::new(op, a)?;
    let view = work.view()?;
    if axis >= view.shape().rank() {
        return Err(NuminaError::AxisOutOfRange {
            axis,
            rank: view.shape().rank(),
        });
    }
    if !matches!(view.dtype(), DType::F32 | DType::F64) {
        return Err(NuminaError::UnsupportedDType { op, dtype });
    }
    let out = dispatch(
        op,
        view.dtype(),
        Softmax {
            a: view.clone(),
            axis,
            log,
        },
    )?;
    finish(out, dtype)
}

/// Softmax along `axis`, computed as `exp(x - max) / sum`. Floats only.
pub fn softmax(a: &(impl NdArray + ?Sized), axis: usize) -> Result<Array> {
    softmax_impl(a, axis, false)
}

/// Log of the softmax along `axis`, computed as `x - max - ln(sum(exp(x - max)))`. Floats only.
pub fn log_softmax(a: &(impl NdArray + ?Sized), axis: usize) -> Result<Array> {
    softmax_impl(a, axis, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Shape;

    fn sample() -> Array {
        let data: Vec<f32> = (0..24).map(|i| ((i * 5) % 11) as f32 - 4.0).collect();
        Array::from_vec(Shape::new(vec![2, 3, 4]).unwrap(), data).unwrap()
    }

    #[test]
    fn rows_sum_to_one_on_any_axis() {
        let a = sample();
        for axis in 0..3 {
            let s = softmax(&a, axis).unwrap();
            assert_eq!(s.shape().dims(), a.shape().dims());
            let total = super::super::sum(&s, &[axis], false).unwrap();
            for v in total.to_vec::<f32>().unwrap() {
                assert!((v - 1.0).abs() < 1e-5);
            }
        }
        let t = a.transpose(0, 2).unwrap();
        let s = softmax(&t, 2).unwrap();
        assert_eq!(s.shape().dims(), &[4, 3, 2]);
    }

    #[test]
    fn stable_and_consistent_with_log() {
        let big = Array::from_slice(
            Shape::new(vec![1, 3]).unwrap(),
            &[1000.0f32, 1001.0, 1002.0],
        )
        .unwrap();
        let s = softmax(&big, 1).unwrap().to_vec::<f32>().unwrap();
        let l = log_softmax(&big, 1).unwrap().to_vec::<f32>().unwrap();
        for (p, q) in s.iter().zip(&l) {
            assert!(p.is_finite() && (p.ln() - q).abs() < 1e-5);
        }
        assert!((s[2] - 0.665_240_9).abs() < 1e-6);
        let ints = Array::from_slice(Shape::new(vec![2]).unwrap(), &[1i32, 2]).unwrap();
        assert!(softmax(&ints, 0).is_err());
        assert!(matches!(
            softmax(&big, 2),
            Err(NuminaError::AxisOutOfRange { .. })
        ));
    }
}
