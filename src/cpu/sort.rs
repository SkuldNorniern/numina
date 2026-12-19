use super::num::{Kernel, Num, dispatch};
use super::work::{Work, axis_last, finish, from_axis_last, load};
use crate::array::{Array, ArrayView, NdArray};
use crate::error::NuminaError;
use crate::error::Result;
use std::cmp::Ordering;

struct Sort<'a> {
    a: ArrayView<'a>,
    axis: usize,
    descending: bool,
    indices: bool,
}

fn order<T: Num>(descending: bool, a: T, b: T) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => {
            let ord = a.partial_cmp(&b).unwrap_or(Ordering::Equal);
            if descending { ord.reverse() } else { ord }
        }
    }
}

impl Kernel for Sort<'_> {
    type Out = Array;

    fn run<T: Num>(self) -> Result<Array> {
        let dims = self.a.shape().dims();
        let perm = axis_last(dims.len(), self.axis);
        let data = load::<T>(&self.a.permute(&perm)?)?;
        let n = dims[self.axis];
        let mut sorted = Vec::with_capacity(data.len());
        let mut picks: Vec<i64> = Vec::new();
        if n > 0 {
            let mut idx: Vec<usize> = Vec::with_capacity(n);
            for row in data.chunks_exact(n) {
                idx.clear();
                idx.extend(0..n);
                idx.sort_by(|&i, &j| order(self.descending, row[i], row[j]));
                if self.indices {
                    picks.extend(idx.iter().map(|&i| i as i64));
                } else {
                    sorted.extend(idx.iter().map(|&i| row[i]));
                }
            }
        }
        if self.indices {
            from_axis_last(picks, dims, &perm)
        } else {
            from_axis_last(sorted, dims, &perm)
        }
    }
}

fn sort_impl(
    a: &(impl NdArray + ?Sized),
    axis: usize,
    descending: bool,
    indices: bool,
) -> Result<Array> {
    let op = if indices { "argsort" } else { "sort" };
    let dtype = a.dtype();
    let work = Work::new(op, a)?;
    let view = work.view()?;
    let rank = view.shape().rank();
    if axis >= rank {
        return Err(NuminaError::AxisOutOfRange { axis, rank });
    }
    let kernel = Sort {
        a: view.clone(),
        axis,
        descending,
        indices,
    };
    let out = dispatch(op, view.dtype(), kernel)?;
    if indices { Ok(out) } else { finish(out, dtype) }
}

/// Stable sort along `axis`. NaN sorts last for both ascending and descending order, so a
/// descending sort puts the largest finite value first and NaN at the end.
pub fn sort(a: &(impl NdArray + ?Sized), axis: usize, descending: bool) -> Result<Array> {
    sort_impl(a, axis, descending, false)
}

/// Indices (`i64`) that stably sort `a` along `axis`. NaN sorts last for both ascending and
/// descending order.
pub fn argsort(a: &(impl NdArray + ?Sized), axis: usize, descending: bool) -> Result<Array> {
    sort_impl(a, axis, descending, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::Shape;

    #[test]
    fn stable_with_nan_last() {
        let a = Array::from_slice(
            Shape::new(vec![6]).unwrap(),
            &[2.0f32, f32::NAN, 1.0, 2.0, -0.0, 0.0],
        )
        .unwrap();
        assert_eq!(
            argsort(&a, 0, false).unwrap().to_vec::<i64>().unwrap(),
            [4, 5, 2, 0, 3, 1]
        );
        assert_eq!(
            argsort(&a, 0, true).unwrap().to_vec::<i64>().unwrap(),
            [0, 3, 2, 4, 5, 1]
        );
        let s = sort(&a, 0, false).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(&s[..5], [0.0, 0.0, 1.0, 2.0, 2.0]);
        assert!(s[5].is_nan());
        let d = sort(&a, 0, true).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(&d[..5], [2.0, 2.0, 1.0, -0.0, 0.0]);
        assert!(d[5].is_nan());
    }

    #[test]
    fn sorts_any_axis_and_dtype() {
        let a = Array::from_slice(Shape::new(vec![2, 3]).unwrap(), &[3i32, 1, 2, 0, 9, 5]).unwrap();
        assert_eq!(
            sort(&a, 1, false).unwrap().to_vec::<i32>().unwrap(),
            [1, 2, 3, 0, 5, 9]
        );
        assert_eq!(
            sort(&a, 0, true).unwrap().to_vec::<i32>().unwrap(),
            [3, 9, 5, 0, 1, 2]
        );
        let t = a.transpose(0, 1).unwrap();
        assert_eq!(
            argsort(&t, 0, false).unwrap().to_vec::<i64>().unwrap(),
            [1, 0, 2, 2, 0, 1]
        );
        let h = Array::from_slice(Shape::new(vec![3]).unwrap(), &[0.5f32, -1.0, 0.25])
            .unwrap()
            .to_dtype(crate::DType::BF16)
            .unwrap();
        let s = sort(&h, 0, false).unwrap();
        assert_eq!(s.dtype(), crate::DType::BF16);
        assert_eq!(
            super::super::cast(&s, crate::DType::F32)
                .unwrap()
                .to_vec::<f32>()
                .unwrap(),
            [-1.0, 0.25, 0.5]
        );
    }
}
