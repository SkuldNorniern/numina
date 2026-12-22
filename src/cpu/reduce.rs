use super::elementwise::BinaryOp;
use super::num::{Kernel, Num, dispatch};
use super::work::{Work, finish, load};
use crate::array::{Array, ArrayView, NdArray};
use crate::dtype::DType;
use crate::error::{NuminaError, Result};
use crate::layout::Shape;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
    Prod,
}

impl ReduceOp {
    fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Mean => "mean",
            Self::Max => "max",
            Self::Min => "min",
            Self::Prod => "prod",
        }
    }
}

fn normalize(axes: &[usize], rank: usize) -> Result<Vec<usize>> {
    let mut axes = axes.to_vec();
    axes.sort_unstable();
    if let Some(&axis) = axes.iter().find(|&&axis| axis >= rank) {
        return Err(NuminaError::AxisOutOfRange { axis, rank });
    }
    if let Some(pair) = axes.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(NuminaError::DuplicateAxis { axis: pair[0] });
    }
    Ok(axes)
}

struct Grouped<T: Num> {
    data: Vec<T>,
    outer: usize,
    inner: usize,
    shape: Shape,
}

fn group<T: Num>(view: &ArrayView<'_>, axes: &[usize], keepdim: bool) -> Result<Grouped<T>> {
    let dims = view.shape().dims();
    let kept: Vec<usize> = (0..dims.len()).filter(|i| !axes.contains(i)).collect();
    let perm: Vec<usize> = kept.iter().chain(axes).copied().collect();
    let data = load::<T>(&view.permute(&perm)?)?.into_owned();
    let outer = kept.iter().map(|&i| dims[i]).product();
    let inner = axes.iter().map(|&i| dims[i]).product();
    let out_dims = dims
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| match (axes.contains(&i), keepdim) {
            (false, _) => Some(d),
            (true, true) => Some(1),
            (true, false) => None,
        })
        .collect();
    Ok(Grouped {
        data,
        outer,
        inner,
        shape: Shape::new(out_dims)?,
    })
}

struct Reduce<'a> {
    op: ReduceOp,
    a: ArrayView<'a>,
    axes: Vec<usize>,
    keepdim: bool,
}

impl Kernel for Reduce<'_> {
    type Out = Array;

    fn run<T: Num>(self) -> Result<Array> {
        let g = group::<T>(&self.a, &self.axes, self.keepdim)?;
        if g.inner == 0 && g.outer != 0 && matches!(self.op, ReduceOp::Max | ReduceOp::Min) {
            return Err(NuminaError::InvalidOperand { op: self.op.name() });
        }
        let mut out = Array::zeros(T::DTYPE, g.shape.clone())?;
        let count = T::from_f64(g.inner as f64);
        for (r, o) in out
            .as_mut_slice::<T>()?
            .iter_mut()
            .enumerate()
            .take(g.outer)
        {
            let chunk = &g.data[r * g.inner..(r + 1) * g.inner];
            *o = match self.op {
                ReduceOp::Sum => T::sum_slice(chunk),
                ReduceOp::Mean => T::binary(BinaryOp::Div, T::sum_slice(chunk), count),
                ReduceOp::Max => T::max_slice(chunk),
                ReduceOp::Min => T::min_slice(chunk),
                ReduceOp::Prod => T::prod_slice(chunk),
            };
        }
        Ok(out)
    }
}

struct ArgReduce<'a> {
    largest: bool,
    a: ArrayView<'a>,
    axis: usize,
    keepdim: bool,
}

impl Kernel for ArgReduce<'_> {
    type Out = Array;

    fn run<T: Num>(self) -> Result<Array> {
        let name = if self.largest { "argmax" } else { "argmin" };
        let g = group::<T>(&self.a, &[self.axis], self.keepdim)?;
        if g.inner == 0 && g.outer != 0 {
            return Err(NuminaError::InvalidOperand { op: name });
        }
        let mut out = Array::zeros(DType::I64, g.shape.clone())?;
        for (r, o) in out
            .as_mut_slice::<i64>()?
            .iter_mut()
            .enumerate()
            .take(g.outer)
        {
            let chunk = &g.data[r * g.inner..(r + 1) * g.inner];
            let mut best = 0;
            for (i, &v) in chunk.iter().enumerate() {
                if chunk[best].is_nan() {
                    break;
                }
                let better = if self.largest {
                    v > chunk[best]
                } else {
                    v < chunk[best]
                };
                if v.is_nan() || better {
                    best = i;
                }
            }
            *o = best as i64;
        }
        Ok(out)
    }
}

fn reduce(
    op: ReduceOp,
    a: &(impl NdArray + ?Sized),
    axes: &[usize],
    keepdim: bool,
) -> Result<Array> {
    let dtype = a.dtype();
    let work = Work::new(op.name(), a)?;
    let view = work.view()?;
    let axes = normalize(axes, view.shape().rank())?;
    if op == ReduceOp::Mean && !matches!(view.dtype(), DType::F32 | DType::F64) {
        return Err(NuminaError::UnsupportedDType {
            op: op.name(),
            dtype,
        });
    }
    let kernel = Reduce {
        op,
        a: view.clone(),
        axes,
        keepdim,
    };
    finish(dispatch(op.name(), view.dtype(), kernel)?, dtype)
}

fn arg_reduce(
    largest: bool,
    a: &(impl NdArray + ?Sized),
    axis: usize,
    keepdim: bool,
) -> Result<Array> {
    let op = if largest { "argmax" } else { "argmin" };
    let work = Work::new(op, a)?;
    let view = work.view()?;
    normalize(&[axis], view.shape().rank())?;
    let kernel = ArgReduce {
        largest,
        a: view.clone(),
        axis,
        keepdim,
    };
    dispatch(op, view.dtype(), kernel)
}

/// Sum over `axes`, which reduces nothing when empty. Repeating an axis is an error. Floats accumulate in blocked lanes of their
/// own width, `f16`-like types in `f32`; integers wrap.
pub fn sum(a: &(impl NdArray + ?Sized), axes: &[usize], keepdim: bool) -> Result<Array> {
    reduce(ReduceOp::Sum, a, axes, keepdim)
}

/// Mean over `axes`. Floats only.
pub fn mean(a: &(impl NdArray + ?Sized), axes: &[usize], keepdim: bool) -> Result<Array> {
    reduce(ReduceOp::Mean, a, axes, keepdim)
}

/// Maximum over `axes`, NaN when any element is NaN. An empty reduced extent is an error unless the result is empty too.
pub fn max(a: &(impl NdArray + ?Sized), axes: &[usize], keepdim: bool) -> Result<Array> {
    reduce(ReduceOp::Max, a, axes, keepdim)
}

/// Minimum over `axes`, NaN when any element is NaN. An empty reduced extent is an error unless the result is empty too.
pub fn min(a: &(impl NdArray + ?Sized), axes: &[usize], keepdim: bool) -> Result<Array> {
    reduce(ReduceOp::Min, a, axes, keepdim)
}

/// Product over `axes`. Integers wrap.
pub fn prod(a: &(impl NdArray + ?Sized), axes: &[usize], keepdim: bool) -> Result<Array> {
    reduce(ReduceOp::Prod, a, axes, keepdim)
}

/// Index of the first maximum along `axis` as `i64`. Ties keep the lowest index, and `-0.0` ties
/// with `0.0`. The first NaN of either sign wins when present. An empty axis is an error unless
/// the result is empty too.
pub fn argmax(a: &(impl NdArray + ?Sized), axis: usize, keepdim: bool) -> Result<Array> {
    arg_reduce(true, a, axis, keepdim)
}

/// Index of the first minimum along `axis` as `i64`. Ties keep the lowest index, and `-0.0` ties
/// with `0.0`. The first NaN of either sign wins when present. An empty axis is an error unless
/// the result is empty too.
pub fn argmin(a: &(impl NdArray + ?Sized), axis: usize, keepdim: bool) -> Result<Array> {
    arg_reduce(false, a, axis, keepdim)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape<const N: usize>(dims: [usize; N]) -> Shape {
        Shape::try_from(dims).unwrap()
    }

    fn iota(dims: [usize; 3]) -> Array {
        let n = dims.iter().product::<usize>();
        let data: Vec<f32> = (0..n).map(|i| ((i * 7) % 13) as f32 - 6.0).collect();
        Array::from_vec(shape(dims), data).unwrap()
    }

    #[test]
    fn axis_lists_match_naive_sums() {
        let a = iota([3, 4, 5]);
        let v = a.to_vec::<f32>().unwrap();
        let s = sum(&a, &[0, 2], false).unwrap();
        assert_eq!(s.shape().dims(), &[4]);
        let want: Vec<f32> = (0..4)
            .map(|j| {
                (0..3)
                    .flat_map(|i| (0..5).map(move |k| (i, k)))
                    .map(|(i, k)| v[i * 20 + j * 5 + k])
                    .sum()
            })
            .collect();
        assert_eq!(s.to_vec::<f32>().unwrap(), want);
        let k = mean(&a, &[1], true).unwrap();
        assert_eq!(k.shape().dims(), &[3, 1, 5]);
        let all = sum(&a, &[0, 1, 2], false).unwrap();
        assert_eq!(all.shape().dims(), &[] as &[usize]);
        assert_eq!(all.to_vec::<f32>().unwrap(), [v.iter().sum::<f32>()]);
        let t = a.transpose(0, 2).unwrap();
        let st = sum(&t, &[1], false).unwrap();
        assert_eq!(st.shape().dims(), &[5, 3]);
        assert!(matches!(
            sum(&a, &[3], false),
            Err(NuminaError::AxisOutOfRange { .. })
        ));
        assert_eq!(sum(&a, &[], false).unwrap().to_vec::<f32>().unwrap(), v);
    }

    #[test]
    fn long_rows_match_f64_reference() {
        let n = 1003;
        let data: Vec<f32> = (0..3 * n)
            .map(|i| ((i * 29) % 97) as f32 / 7.0 - 6.0)
            .collect();
        let a = Array::from_vec(shape([3, n]), data.clone()).unwrap();
        let s = sum(&a, &[1], false).unwrap().to_vec::<f32>().unwrap();
        let hi = max(&a, &[1], false).unwrap().to_vec::<f32>().unwrap();
        let lo = min(&a, &[1], false).unwrap().to_vec::<f32>().unwrap();
        for (r, row) in data.chunks(n).enumerate() {
            let want: f64 = row.iter().map(|&v| f64::from(v)).sum();
            assert!((f64::from(s[r]) - want).abs() < 1e-3 * want.abs().max(1.0));
            assert_eq!(hi[r], row.iter().copied().fold(f32::MIN, f32::max));
            assert_eq!(lo[r], row.iter().copied().fold(f32::MAX, f32::min));
        }
    }

    #[test]
    fn extremes_nan_and_arg_reductions() {
        let a = Array::from_slice(shape([2, 3]), &[1.0f32, 5.0, 5.0, f32::NAN, 0.0, 2.0]).unwrap();
        let m = max(&a, &[1], false).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(m[0], 5.0);
        assert!(m[1].is_nan());
        assert_eq!(
            argmax(&a, 1, false).unwrap().to_vec::<i64>().unwrap(),
            [1, 0]
        );
        assert_eq!(argmin(&a, 0, true).unwrap().shape().dims(), &[1, 3]);
        assert_eq!(
            argmin(&a, 1, false).unwrap().to_vec::<i64>().unwrap(),
            [0, 0]
        );
        let e = Array::zeros(DType::F32, shape([2, 0])).unwrap();
        assert!(matches!(
            max(&e, &[1], false),
            Err(NuminaError::InvalidOperand { .. })
        ));
        assert_eq!(
            sum(&e, &[1], false).unwrap().to_vec::<f32>().unwrap(),
            [0.0, 0.0]
        );
        assert!(matches!(
            argmax(&e, 1, false),
            Err(NuminaError::InvalidOperand { .. })
        ));
    }

    #[test]
    fn duplicate_axes_are_rejected() {
        let a = iota([2, 3, 4]);
        for axes in [&[1, 1][..], &[2, 0, 2]] {
            assert!(matches!(
                sum(&a, axes, false),
                Err(NuminaError::DuplicateAxis { .. })
            ));
            assert!(matches!(
                max(&a, axes, true),
                Err(NuminaError::DuplicateAxis { .. })
            ));
        }
        let dup = sum(&a, &[1, 1], false).unwrap_err();
        assert_eq!(dup, NuminaError::DuplicateAxis { axis: 1 });
        let far = sum(&a, &[5, 5], false).unwrap_err();
        assert_eq!(far, NuminaError::AxisOutOfRange { axis: 5, rank: 3 });
    }

    #[test]
    fn empty_output_needs_no_reduced_extent() {
        for dims in [[0, 0], [0, 3], [3, 0]] {
            let e = Array::zeros(DType::F32, shape(dims)).unwrap();
            if dims[0] == 3 {
                assert!(max(&e, &[1], false).is_err());
                continue;
            }
            for keepdim in [false, true] {
                let want: &[usize] = match (dims[0], keepdim) {
                    (_, true) => &[0, 1],
                    _ => &[0],
                };
                assert_eq!(max(&e, &[1], keepdim).unwrap().shape().dims(), want);
                assert_eq!(min(&e, &[1], keepdim).unwrap().shape().dims(), want);
                let arg = argmax(&e, 1, keepdim).unwrap();
                assert_eq!((arg.dtype(), arg.shape().dims()), (DType::I64, want));
                assert_eq!(argmin(&e, 1, keepdim).unwrap().numel(), 0);
            }
        }
    }

    #[test]
    fn integers_and_halves() {
        let a = Array::from_slice(shape([4]), &[i8::MAX, 1, 2, 3]).unwrap();
        assert_eq!(
            sum(&a, &[0], false).unwrap().to_vec::<i8>().unwrap(),
            [-123]
        );
        assert_eq!(prod(&a, &[0], false).unwrap().to_vec::<i8>().unwrap(), [-6]);
        assert!(mean(&a, &[0], false).is_err());
        let h = Array::from_slice(shape([3]), &[0.1f32, 0.2, 0.3])
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let s = sum(&h, &[0], false).unwrap();
        assert_eq!(s.dtype(), DType::F16);
        assert!((s.to_vec::<crate::Float16>().unwrap()[0].to_f32() - 0.6).abs() < 1e-3);
    }
}
