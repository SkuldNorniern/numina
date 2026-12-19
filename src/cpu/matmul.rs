use super::elementwise::BinaryOp;
use super::num::{Kernel, Num, dispatch};
use super::work::{Work, finish, load};
use crate::array::{Array, ArrayView, NdArray};
use crate::error::{NuminaError, Result};
use crate::layout::{Shape, broadcast_shapes};

pub(super) type Micro<T> = unsafe fn(usize, *const T, *const T, *mut T, usize);

pub(super) struct Blocking<T> {
    pub mr: usize,
    pub nr: usize,
    pub mc: usize,
    pub kc: usize,
    pub nc: usize,
    pub micro: Micro<T>,
}

impl<T: Num> Blocking<T> {
    pub(super) fn scalar() -> Self {
        Self {
            mr: 4,
            nr: 8,
            mc: 64,
            kc: 256,
            nc: 512,
            micro: micro_scalar::<T, 4, 8>,
        }
    }
}

/// # Safety
/// `a` holds `kc * MR` values, `b` holds `kc * NR` values and `c` addresses an `MR x NR` tile
/// with row stride `ldc`.
unsafe fn micro_scalar<T: Num, const MR: usize, const NR: usize>(
    kc: usize,
    a: *const T,
    b: *const T,
    c: *mut T,
    ldc: usize,
) {
    let mut acc = [[T::ZERO; NR]; MR];
    for p in 0..kc {
        for (i, row) in acc.iter_mut().enumerate() {
            // SAFETY: `p * MR + i < kc * MR`.
            let x = unsafe { *a.add(p * MR + i) };
            for (j, cell) in row.iter_mut().enumerate() {
                // SAFETY: `p * NR + j < kc * NR`.
                let y = unsafe { *b.add(p * NR + j) };
                *cell = T::binary(BinaryOp::Add, *cell, T::binary(BinaryOp::Mul, x, y));
            }
        }
    }
    for (i, row) in acc.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            // SAFETY: `i < MR`, `j < NR` stay inside the tile.
            unsafe {
                let dst = c.add(i * ldc + j);
                *dst = T::binary(BinaryOp::Add, *dst, v);
            }
        }
    }
}

fn pack_a<T: Num>(
    a: &[T],
    lda: usize,
    (ic, mb): (usize, usize),
    (pc, kb): (usize, usize),
    mr: usize,
    out: &mut [T],
) {
    for (panel, dst) in out.chunks_exact_mut(mr * kb).enumerate() {
        let row0 = ic + panel * mr;
        for (p, col) in dst.chunks_exact_mut(mr).enumerate() {
            for (i, slot) in col.iter_mut().enumerate() {
                let row = panel * mr + i;
                *slot = if row < mb {
                    a[(row0 + i) * lda + pc + p]
                } else {
                    T::ZERO
                };
            }
        }
    }
}

fn pack_b<T: Num>(
    b: &[T],
    ldb: usize,
    (pc, kb): (usize, usize),
    (jc, nb): (usize, usize),
    nr: usize,
    out: &mut [T],
) {
    for (panel, dst) in out.chunks_exact_mut(nr * kb).enumerate() {
        let col0 = jc + panel * nr;
        for (p, row) in dst.chunks_exact_mut(nr).enumerate() {
            for (j, slot) in row.iter_mut().enumerate() {
                let col = panel * nr + j;
                *slot = if col < nb {
                    b[(pc + p) * ldb + col0 + j]
                } else {
                    T::ZERO
                };
            }
        }
    }
}

/// `c += a * b` for row-major `m x k`, `k x n` and `m x n` matrices.
pub(super) fn gemm<T: Num>(
    (m, n, k): (usize, usize, usize),
    a: &[T],
    b: &[T],
    c: &mut [T],
    blocking: &Blocking<T>,
) {
    if m == 0 || n == 0 || k == 0 || a.len() < m * k || b.len() < k * n || c.len() < m * n {
        return;
    }
    let Blocking {
        mr,
        nr,
        mc,
        kc,
        nc,
        micro,
    } = *blocking;
    let mut a_pack = vec![T::ZERO; mc.min(m).div_ceil(mr) * mr * kc.min(k)];
    let mut b_pack = vec![T::ZERO; nc.min(n).div_ceil(nr) * nr * kc.min(k)];
    let mut tile = vec![T::ZERO; mr * nr];
    let c_ptr = c.as_mut_ptr();
    for jc in (0..n).step_by(nc) {
        let nb = nc.min(n - jc);
        for pc in (0..k).step_by(kc) {
            let kb = kc.min(k - pc);
            let b_len = nb.div_ceil(nr) * nr * kb;
            pack_b(b, n, (pc, kb), (jc, nb), nr, &mut b_pack[..b_len]);
            for ic in (0..m).step_by(mc) {
                let mb = mc.min(m - ic);
                let a_len = mb.div_ceil(mr) * mr * kb;
                pack_a(a, k, (ic, mb), (pc, kb), mr, &mut a_pack[..a_len]);
                for (jp, b_panel) in b_pack[..b_len].chunks_exact(nr * kb).enumerate() {
                    let cols = nr.min(nb - jp * nr);
                    for (ip, a_panel) in a_pack[..a_len].chunks_exact(mr * kb).enumerate() {
                        let rows = mr.min(mb - ip * mr);
                        let row = ic + ip * mr;
                        let col = jc + jp * nr;
                        if rows == mr && cols == nr {
                            // SAFETY: the panels hold `kb * mr` and `kb * nr` values and the
                            // full `mr x nr` tile at (row, col) lies inside `c`, which holds
                            // `m * n` values.
                            unsafe {
                                micro(
                                    kb,
                                    a_panel.as_ptr(),
                                    b_panel.as_ptr(),
                                    c_ptr.add(row * n + col),
                                    n,
                                );
                            }
                        } else {
                            tile.fill(T::ZERO);
                            // SAFETY: the panels are sized as above and `tile` holds `mr * nr`
                            // values with row stride `nr`.
                            unsafe {
                                micro(
                                    kb,
                                    a_panel.as_ptr(),
                                    b_panel.as_ptr(),
                                    tile.as_mut_ptr(),
                                    nr,
                                );
                            }
                            for i in 0..rows {
                                for j in 0..cols {
                                    let dst = &mut c[(row + i) * n + col + j];
                                    *dst = T::binary(BinaryOp::Add, *dst, tile[i * nr + j]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

fn block<T>(data: &[T], start: usize, len: usize) -> Result<&[T]> {
    let end = start.saturating_add(len);
    data.get(start..end).ok_or(NuminaError::ViewOutOfBounds {
        span_end: end,
        storage_len: data.len(),
    })
}

fn batch_strides(own: &[usize], out: &[usize]) -> Vec<usize> {
    let mut strides = vec![0; out.len()];
    let mut run = 1;
    for (i, &d) in own.iter().enumerate().rev() {
        let slot = out.len() - own.len() + i;
        strides[slot] = if d == 1 { 0 } else { run };
        run *= d;
    }
    strides
}

struct Matmul<'a> {
    a: ArrayView<'a>,
    b: ArrayView<'a>,
}

impl Kernel for Matmul<'_> {
    type Out = Array;

    fn run<T: Num>(self) -> Result<Array> {
        let (da, db) = (self.a.shape().dims(), self.b.shape().dims());
        if da.is_empty() || db.is_empty() {
            return Err(NuminaError::RankMismatch {
                expected: 1,
                got: 0,
            });
        }
        let (a_rows, a_batch) = match da {
            [k] => ([1, *k], &da[..0]),
            _ => ([da[da.len() - 2], da[da.len() - 1]], &da[..da.len() - 2]),
        };
        let (b_cols, b_batch) = match db {
            [k] => ([*k, 1], &db[..0]),
            _ => ([db[db.len() - 2], db[db.len() - 1]], &db[..db.len() - 2]),
        };
        let [m, k] = a_rows;
        let [k2, n] = b_cols;
        if k != k2 {
            return Err(NuminaError::ShapeMismatch {
                expected: vec![k],
                got: vec![k2],
            });
        }
        let batch = broadcast_shapes(
            &Shape::new(a_batch.to_vec())?,
            &Shape::new(b_batch.to_vec())?,
        )?;
        let mut out_dims = batch.dims().to_vec();
        if da.len() > 1 {
            out_dims.push(m);
        }
        if db.len() > 1 {
            out_dims.push(n);
        }
        let mut out = Array::zeros(T::DTYPE, Shape::new(out_dims)?)?;
        let (a, b) = (load::<T>(&self.a)?, load::<T>(&self.b)?);
        let (sa, sb) = (
            batch_strides(a_batch, batch.dims()),
            batch_strides(b_batch, batch.dims()),
        );
        let c = out.as_mut_slice::<T>()?;
        let mut index = vec![0usize; batch.rank()];
        for bi in 0..batch.numel() {
            let ao: usize = index.iter().zip(&sa).map(|(i, s)| i * s).sum();
            let bo: usize = index.iter().zip(&sb).map(|(i, s)| i * s).sum();
            let a_mat = block(&a, ao * m * k, m * k)?;
            let b_mat = block(&b, bo * k * n, k * n)?;
            let start = bi * m * n;
            let end = start.saturating_add(m * n);
            let storage_len = c.len();
            let c_mat = c.get_mut(start..end).ok_or(NuminaError::ViewOutOfBounds {
                span_end: end,
                storage_len,
            })?;
            T::gemm((m, n, k), a_mat, b_mat, c_mat);
            for (i, &d) in index.iter_mut().zip(batch.dims()).rev() {
                *i += 1;
                if *i < d {
                    break;
                }
                *i = 0;
            }
        }
        Ok(out)
    }
}

/// Matrix product with NumPy rules: 1-D operands act as a row or column and are dropped from the
/// result, leading dimensions broadcast. Floats accumulate in their own width, `f16`-like types
/// in `f32`, integers wrap.
pub fn matmul(a: &(impl NdArray + ?Sized), b: &(impl NdArray + ?Sized)) -> Result<Array> {
    let dtype = a.dtype();
    if dtype != b.dtype() {
        return Err(NuminaError::DTypeMismatch {
            expected: dtype,
            got: b.dtype(),
        });
    }
    let (wa, wb) = (Work::new("matmul", a)?, Work::new("matmul", b)?);
    let (va, vb) = (wa.view()?, wb.view()?);
    let work_dtype = va.dtype();
    let out = dispatch("matmul", work_dtype, Matmul { a: va, b: vb })?;
    finish(out, dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(dims: &[usize]) -> Shape {
        Shape::new(dims.to_vec()).unwrap()
    }

    fn filled(dims: &[usize], seed: u32) -> Array {
        let n = dims.iter().product::<usize>();
        let mut x = seed;
        let data: Vec<f32> = (0..n)
            .map(|_| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((x >> 16) % 17) as f32 / 8.0 - 1.0
            })
            .collect();
        Array::from_vec(shape(dims), data).unwrap()
    }

    fn naive(m: usize, n: usize, k: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
        let mut c = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                for p in 0..k {
                    c[i * n + j] += f64::from(a[i * k + p]) * f64::from(b[p * n + j]);
                }
            }
        }
        c
    }

    #[test]
    fn matches_triple_loop_on_odd_sizes() {
        for &m in &[1usize, 7, 33, 65, 129] {
            for &(n, k) in &[(1usize, 7usize), (33, 65), (129, 33), (7, 129)] {
                let a = filled(&[m, k], 1);
                let b = filled(&[k, n], 2);
                let got = matmul(&a, &b).unwrap().to_vec::<f32>().unwrap();
                let want = naive(m, n, k, &a.to_vec().unwrap(), &b.to_vec().unwrap());
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        (f64::from(*g) - w).abs() < 1e-3 * (1.0 + w.abs()),
                        "{m}x{n}x{k}"
                    );
                }
            }
        }
    }

    #[test]
    fn transposed_and_batched_operands() {
        let a = filled(&[5, 3], 3);
        let b = filled(&[5, 4], 4);
        let at = a.transpose(0, 1).unwrap();
        let got = matmul(&at, &b).unwrap().to_vec::<f32>().unwrap();
        let want = naive(3, 4, 5, &at.to_vec().unwrap(), &b.to_vec().unwrap());
        for (g, w) in got.iter().zip(&want) {
            assert!((f64::from(*g) - w).abs() < 1e-4);
        }
        let x = filled(&[2, 1, 3, 5], 5);
        let y = filled(&[4, 5, 2], 6);
        let z = matmul(&x, &y).unwrap();
        assert_eq!(z.shape().dims(), &[2, 4, 3, 2]);
        let (xv, yv) = (x.to_vec::<f32>().unwrap(), y.to_vec::<f32>().unwrap());
        let zv = z.to_vec::<f32>().unwrap();
        for i in 0..2 {
            for j in 0..4 {
                let want = naive(
                    3,
                    2,
                    5,
                    &xv[i * 15..(i + 1) * 15],
                    &yv[j * 10..(j + 1) * 10],
                );
                let at = (i * 4 + j) * 6;
                for (g, w) in zv[at..at + 6].iter().zip(&want) {
                    assert!((f64::from(*g) - w).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn vector_rules_and_errors() {
        let v = Array::from_slice(shape(&[3]), &[1.0f32, 2.0, 3.0]).unwrap();
        let m = Array::from_slice(shape(&[3, 2]), &[1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
        assert_eq!(matmul(&v, &m).unwrap().to_vec::<f32>().unwrap(), [4.0, 5.0]);
        let dot = matmul(&v, &v).unwrap();
        assert_eq!(dot.shape().dims(), &[] as &[usize]);
        assert_eq!(dot.to_vec::<f32>().unwrap(), [14.0]);
        let col = matmul(&m.transpose(0, 1).unwrap(), &v).unwrap();
        assert_eq!(col.to_vec::<f32>().unwrap(), [4.0, 5.0]);
        assert!(matches!(
            matmul(&m, &m),
            Err(NuminaError::ShapeMismatch { .. })
        ));
        let ints = Array::from_slice(shape(&[2, 2]), &[1i32, 2, 3, 4]).unwrap();
        let sq = matmul(&ints, &ints).unwrap();
        assert_eq!(sq.to_vec::<i32>().unwrap(), [7, 10, 15, 22]);
    }
}
