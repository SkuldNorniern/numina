//! Dot products of GGUF weight rows with a block-quantized activation row.

#[cfg(target_arch = "x86_64")]
use super::dot_avx2;
#[cfg(target_arch = "x86_64")]
use super::simd;
use super::{dequantize_row_into, half, le32};
use crate::dtype::{BFloat16, DType, Float16};
use crate::error::{NuminaError, Result};
use std::ops::Range;

const SCRATCH: usize = 2048;

/// Activation row quantized in blocks of 32 for [`dot_row`], [`matvec`] and the matmuls.
///
/// Each block keeps its `i8` values, an `f32` scale `amax / 127`, the exact `f32` sum of the
/// inputs and the `i32` sum of the `i8` values. Values round half to even. The input is also kept
/// as `f32` for dtypes without an int8 kernel.
///
/// A block whose largest magnitude is zero quantizes to zeros. NaN inputs quantize to zero and do
/// not set the scale. An infinite input makes the scale infinite and every value of that block
/// zero. Nothing panics, but dots against such rows are NaN or infinite.
#[derive(Debug, Clone, Default)]
pub struct Q8Row {
    pub(super) q: Vec<i8>,
    pub(super) d: Vec<f32>,
    pub(super) sum: Vec<f32>,
    pub(super) isum: Vec<i32>,
    raw: Vec<f32>,
}

impl Q8Row {
    /// Empty row.
    pub fn new() -> Self {
        Self::default()
    }

    /// Quantizes `x`, reusing the buffers. `x.len()` must be a multiple of 32.
    pub fn set(&mut self, x: &[f32]) -> Result<()> {
        if !x.len().is_multiple_of(32) {
            return Err(NuminaError::BlockAlignment {
                dtype: DType::Q8_0,
                elems: x.len(),
            });
        }
        self.q.clear();
        self.d.clear();
        self.sum.clear();
        self.isum.clear();
        self.raw.clear();
        self.raw.extend_from_slice(x);
        for block in x.as_chunks::<32>().0 {
            let amax = block.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut isum = 0i32;
            for v in block {
                let q = (v * inv).round_ties_even() as i8;
                isum += i32::from(q);
                self.q.push(q);
            }
            self.d.push(d);
            self.sum.push(block.iter().sum());
            self.isum.push(isum);
        }
        Ok(())
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.raw.len()
    }

    /// True when no elements are set.
    pub fn is_empty(&self) -> bool {
        self.raw.is_empty()
    }
}

/// Whether [`dot_row`] has an int8 kernel for `dtype`, which holds for `Q8_0`, `Q5_0`, `Q4K`
/// and `Q6K`. Other dtypes are dequantized and dotted with the original `f32` input.
pub fn has_fast_dot(dtype: DType) -> bool {
    matches!(dtype, DType::Q8_0 | DType::Q5_0 | DType::Q4K | DType::Q6K)
}

/// Dot product of one weight row of `dtype` with `x`.
///
/// `row` holds exactly `dtype.byte_len(x.len())` bytes. Block dtypes and `F32`, `F16` and `BF16`
/// are accepted, anything else is [`NuminaError::UnsupportedDType`].
pub fn dot_row(dtype: DType, row: &[u8], x: &Q8Row) -> Result<f32> {
    let expected = dtype.byte_len(x.len())?;
    if row.len() != expected {
        return Err(NuminaError::ByteLength {
            expected,
            got: row.len(),
        });
    }
    if has_fast_dot(dtype) {
        let mut out = [0.0f32];
        rows_scalar_or_simd(
            dtype,
            row,
            expected,
            &[x],
            &mut out,
            Strides { input: 1, row: 1 },
        )?;
        return Ok(out[0]);
    }
    float_dot(dtype, row, x)
}

/// `y[r - rows.start] = W[r] . x` for `rows` of `weights`, a row-major matrix of `cols` columns.
///
/// Each row is `dtype.byte_len(cols)` bytes and `x.len()` equals `cols`. `weights` may hold more
/// rows than `rows` selects. `y.len()` equals `rows.len()`.
pub fn matvec(
    dtype: DType,
    weights: &[u8],
    cols: usize,
    rows: Range<usize>,
    x: &Q8Row,
    y: &mut [f32],
) -> Result<()> {
    matmul_input_major(dtype, weights, cols, rows, &[x], y)
}

/// `y[i * rows.len() + (r - rows.start)] = W[r] . xs[i]` for every input in `xs`.
///
/// `y` reads as `[xs.len(), rows.len()]`, the layout of [`matvec`] with one result block per
/// input. Each weight row is read once for
/// all inputs, and every result equals the one [`matvec`] gives for that input alone.
/// `y.len()` equals `xs.len() * rows.len()`.
pub fn matmul_input_major(
    dtype: DType,
    weights: &[u8],
    cols: usize,
    rows: Range<usize>,
    xs: &[&Q8Row],
    y: &mut [f32],
) -> Result<()> {
    let n = rows.len();
    matmul_strided(
        dtype,
        weights,
        cols,
        rows,
        xs,
        y,
        Strides { input: n, row: 1 },
    )
}

/// Same results as [`matmul_input_major`] written as
/// `y[(r - rows.start) * xs.len() + i] = W[r] . xs[i]`.
///
/// `y` reads as `[rows.len(), xs.len()]`, one value per input for each weight row, without a
/// transpose. Validation is that of [`matmul_input_major`], `y.len()` equals
/// `xs.len() * rows.len()`.
pub fn matmul_weight_major(
    dtype: DType,
    weights: &[u8],
    cols: usize,
    rows: Range<usize>,
    xs: &[&Q8Row],
    y: &mut [f32],
) -> Result<()> {
    let k = xs.len();
    matmul_strided(
        dtype,
        weights,
        cols,
        rows,
        xs,
        y,
        Strides { input: 1, row: k },
    )
}

#[derive(Clone, Copy)]
pub(super) struct Strides {
    pub(super) input: usize,
    pub(super) row: usize,
}

impl Strides {
    pub(super) fn at(self, input: usize, row: usize) -> usize {
        input * self.input + row * self.row
    }
}

fn matmul_strided(
    dtype: DType,
    weights: &[u8],
    cols: usize,
    rows: Range<usize>,
    xs: &[&Q8Row],
    y: &mut [f32],
    strides: Strides,
) -> Result<()> {
    let row_bytes = dtype.byte_len(cols)?;
    if let Some(x) = xs.iter().find(|x| x.len() != cols) {
        return Err(NuminaError::ShapeMismatch {
            expected: vec![cols],
            got: vec![x.len()],
        });
    }
    let n = rows.len();
    let want = xs.len().checked_mul(n).ok_or(NuminaError::ShapeOverflow {
        dims: vec![xs.len(), n],
    })?;
    if y.len() != want {
        return Err(NuminaError::ShapeMismatch {
            expected: vec![want],
            got: vec![y.len()],
        });
    }
    let end = rows
        .end
        .checked_mul(row_bytes)
        .ok_or(NuminaError::ShapeOverflow {
            dims: vec![rows.end, row_bytes],
        })?;
    if rows.start > rows.end {
        return Err(NuminaError::SliceOutOfRange {
            axis: 0,
            start: rows.start,
            end: rows.end,
            dim: weights.len().checked_div(row_bytes).unwrap_or(rows.end),
        });
    }
    let w = weights
        .get(rows.start * row_bytes..end)
        .ok_or(NuminaError::ByteLength {
            expected: end,
            got: weights.len(),
        })?;
    if row_bytes == 0 || xs.is_empty() {
        y.fill(0.0);
        return Ok(());
    }
    if has_fast_dot(dtype) {
        return rows_scalar_or_simd(dtype, w, row_bytes, xs, y, strides);
    }
    for (r, wr) in w.chunks_exact(row_bytes).enumerate() {
        for (i, x) in xs.iter().enumerate() {
            y[strides.at(i, r)] = float_dot(dtype, wr, x)?;
        }
    }
    Ok(())
}

fn rows_scalar_or_simd(
    dtype: DType,
    w: &[u8],
    row_bytes: usize,
    xs: &[&Q8Row],
    y: &mut [f32],
    strides: Strides,
) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if simd::level() == simd::Level::Avx2 {
        // SAFETY: `level()` is `Avx2` only after AVX2 and FMA were detected.
        unsafe { dot_avx2::rows(dtype, w, row_bytes, xs, y, strides) };
        return Ok(());
    }
    rows_scalar(dtype, w, row_bytes, xs, y, strides);
    Ok(())
}

fn rows_scalar(
    dtype: DType,
    w: &[u8],
    row_bytes: usize,
    xs: &[&Q8Row],
    y: &mut [f32],
    strides: Strides,
) {
    for (r, wr) in w.chunks_exact(row_bytes).enumerate() {
        for (i, x) in xs.iter().enumerate() {
            y[strides.at(i, r)] = scalar_row(dtype, wr, x);
        }
    }
}

fn scalar_row(dtype: DType, w: &[u8], x: &Q8Row) -> f32 {
    match dtype {
        DType::Q8_0 => row_q8_0(w, x),
        DType::Q5_0 => row_q5_0(w, x),
        DType::Q4K => row_q4_k(w, x),
        _ => row_q6_k(w, x),
    }
}

fn idot(a: &[i8], b: &[i8]) -> i32 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| i32::from(a) * i32::from(b))
        .sum()
}

fn row_q8_0(w: &[u8], x: &Q8Row) -> f32 {
    let mut acc = 0.0f32;
    for (b, blk) in w.as_chunks::<34>().0.iter().enumerate() {
        let mut q = [0i8; 32];
        for (q, &v) in q.iter_mut().zip(&blk[2..]) {
            *q = v as i8;
        }
        acc += half(blk, 0) * x.d[b] * idot(&q, &x.q[b * 32..b * 32 + 32]) as f32;
    }
    acc
}

fn row_q5_0(w: &[u8], x: &Q8Row) -> f32 {
    let mut acc = 0.0f32;
    for (b, blk) in w.as_chunks::<22>().0.iter().enumerate() {
        let qh = le32(blk, 2);
        let mut q = [0i8; 32];
        for j in 0..16 {
            let v = blk[6 + j];
            q[j] = ((v & 0x0F) | ((((qh >> j) & 1) as u8) << 4)) as i8 - 16;
            q[j + 16] = ((v >> 4) | ((((qh >> (j + 16)) & 1) as u8) << 4)) as i8 - 16;
        }
        acc += half(blk, 0) * x.d[b] * idot(&q, &x.q[b * 32..b * 32 + 32]) as f32;
    }
    acc
}

pub(super) fn scale_min(j: usize, s: &[u8]) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        (
            (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4),
            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
        )
    }
}

fn row_q4_k(w: &[u8], x: &Q8Row) -> f32 {
    let mut acc = 0.0f32;
    for (sb, blk) in w.as_chunks::<144>().0.iter().enumerate() {
        let (d, dmin) = (half(blk, 0), half(blk, 2));
        let scales = &blk[4..16];
        for chunk in 0..4 {
            let qs = &blk[16 + 32 * chunk..48 + 32 * chunk];
            let (mut lo, mut hi) = ([0i8; 32], [0i8; 32]);
            for l in 0..32 {
                lo[l] = (qs[l] & 0x0F) as i8;
                hi[l] = (qs[l] >> 4) as i8;
            }
            for (k, q) in [lo, hi].iter().enumerate() {
                let j = 2 * chunk + k;
                let b = sb * 8 + j;
                let (sc, m) = scale_min(j, scales);
                let dot = idot(q, &x.q[b * 32..b * 32 + 32]) as f32;
                acc += d * f32::from(sc) * x.d[b] * dot - dmin * f32::from(m) * x.sum[b];
            }
        }
    }
    acc
}

fn row_q6_k(w: &[u8], x: &Q8Row) -> f32 {
    let mut acc = 0.0f32;
    for (sb, blk) in w.as_chunks::<210>().0.iter().enumerate() {
        let d = half(blk, 208);
        for h in 0..2 {
            let ql = &blk[h * 64..h * 64 + 64];
            let qh = &blk[128 + h * 32..160 + h * 32];
            let sc = &blk[192 + h * 8..200 + h * 8];
            let mut q = [[0i8; 32]; 4];
            for l in 0..32 {
                let hb = qh[l];
                q[0][l] = ((ql[l] & 0x0F) | ((hb & 3) << 4)) as i8 - 32;
                q[1][l] = ((ql[l + 32] & 0x0F) | (((hb >> 2) & 3) << 4)) as i8 - 32;
                q[2][l] = ((ql[l] >> 4) | (((hb >> 4) & 3) << 4)) as i8 - 32;
                q[3][l] = ((ql[l + 32] >> 4) | (((hb >> 6) & 3) << 4)) as i8 - 32;
            }
            for (k, q) in q.iter().enumerate() {
                let b = sb * 8 + h * 4 + k;
                let xq = &x.q[b * 32..b * 32 + 32];
                let s0 = f32::from(sc[2 * k] as i8) * idot(&q[..16], &xq[..16]) as f32;
                let s1 = f32::from(sc[2 * k + 1] as i8) * idot(&q[16..], &xq[16..]) as f32;
                acc += d * x.d[b] * (s0 + s1);
            }
        }
    }
    acc
}

fn fill_floats(dtype: DType, bytes: &[u8], out: &mut [f32]) -> Result<()> {
    match dtype {
        DType::F32 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = f32::from_le_bytes(*c);
            }
        }
        DType::F16 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = Float16::from_bits(u16::from_le_bytes(*c)).to_f32();
            }
        }
        DType::BF16 => {
            for (o, c) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = BFloat16::from_bits(u16::from_le_bytes(*c)).to_f32();
            }
        }
        _ => return dequantize_row_into(dtype, bytes, out),
    }
    Ok(())
}

fn float_dot(dtype: DType, row: &[u8], x: &Q8Row) -> Result<f32> {
    let step = SCRATCH / dtype.block_elems() * dtype.block_elems();
    let mut scratch = [0.0f32; SCRATCH];
    let mut acc = 0.0f32;
    let mut at = 0;
    while at < x.raw.len() {
        let n = step.min(x.raw.len() - at);
        let from = dtype.byte_len(at)?;
        let to = from + dtype.byte_len(n)?;
        let src = row.get(from..to).ok_or(NuminaError::ByteLength {
            expected: to,
            got: row.len(),
        })?;
        fill_floats(dtype, src, &mut scratch[..n])?;
        let part: f32 = scratch[..n]
            .iter()
            .zip(&x.raw[at..at + n])
            .map(|(a, b)| a * b)
            .sum();
        acc += part;
        at += n;
    }
    Ok(acc)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FAST: [DType; 4] = [DType::Q8_0, DType::Q5_0, DType::Q4K, DType::Q6K];
    const OTHER: [DType; 6] = [
        DType::Q4_0,
        DType::Q3K,
        DType::IQ4XS,
        DType::F16,
        DType::BF16,
        DType::F32,
    ];

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state >> 11
    }

    fn unit(state: &mut u64) -> f32 {
        (xorshift(state) % 20001) as f32 / 10000.0 - 1.0
    }

    fn scale_offsets(dtype: DType) -> &'static [usize] {
        match dtype {
            DType::Q4K => &[0, 2],
            DType::Q6K => &[208],
            DType::Q3K => &[108],
            _ => &[0],
        }
    }

    fn weights(dtype: DType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let mut s = seed | 1;
        let row = dtype.byte_len(cols).unwrap();
        if dtype.block_elems() == 1 {
            let mut out = Vec::new();
            for _ in 0..rows * cols {
                let v = unit(&mut s) * 4.0;
                match dtype {
                    DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
                    DType::F16 => {
                        out.extend_from_slice(&Float16::from_f32(v).to_bits().to_le_bytes())
                    }
                    _ => out.extend_from_slice(&BFloat16::from_f32(v).to_bits().to_le_bytes()),
                }
            }
            return out;
        }
        let mut out: Vec<u8> = (0..rows * row).map(|_| xorshift(&mut s) as u8).collect();
        for blk in out.chunks_mut(dtype.block_bytes()) {
            for &at in scale_offsets(dtype) {
                let d = Float16::from_f32(0.01 + unit(&mut s).abs() * 0.1);
                blk[at..at + 2].copy_from_slice(&d.to_bits().to_le_bytes());
            }
        }
        out
    }

    fn quantized(x: &[f32]) -> Q8Row {
        let mut q = Q8Row::new();
        q.set(x).unwrap();
        q
    }

    fn exact_input(cols: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        let mut x: Vec<f32> = (0..cols)
            .map(|_| (xorshift(&mut s) % 255) as f32 - 127.0)
            .collect();
        for b in x.chunks_mut(32) {
            b[0] = 127.0;
        }
        x
    }

    fn reference(dtype: DType, row: &[u8], x: &[f32]) -> (f64, f64) {
        let mut w = vec![0.0f32; x.len()];
        if dtype.block_elems() > 1 {
            dequantize_row_into(dtype, row, &mut w).unwrap();
        } else {
            fill_floats(dtype, row, &mut w).unwrap();
        }
        let dot = w.iter().zip(x).map(|(&a, &b)| f64::from(a) * f64::from(b));
        let mag = w.iter().zip(x).map(|(&a, &b)| f64::from(a * b).abs());
        (dot.sum(), mag.sum())
    }

    #[test]
    fn rounding_is_half_to_even() {
        let mut x = vec![0.0f32; 32];
        x[0] = 127.0;
        x[1..9].copy_from_slice(&[0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5, 126.5]);
        let q = quantized(&x);
        assert_eq!(q.d[0], 1.0);
        assert_eq!(&q.q[..9], &[127, 0, 2, 2, 4, 0, -2, -2, 126]);
        assert_eq!(
            q.isum[0],
            q.q[..32].iter().map(|&v| i32::from(v)).sum::<i32>()
        );
        assert_eq!(q.sum[0], x.iter().sum::<f32>());
        assert!(matches!(
            Q8Row::new().set(&[0.0; 33]),
            Err(NuminaError::BlockAlignment { .. })
        ));
        let mut bad = vec![1.0f32; 64];
        bad[3] = f32::NAN;
        bad[40] = f32::INFINITY;
        let q = quantized(&bad);
        assert_eq!(q.len(), 64);
        assert!(q.d[1].is_infinite() && q.q[32..].iter().all(|&v| v == 0));
        assert_eq!(q.q[3], 0);
    }

    #[test]
    fn fast_rows_match_dequantized_oracle() {
        let cols = 1024;
        let exact = exact_input(cols, 7);
        let xq = quantized(&exact);
        let loose: Vec<f32> = {
            let mut s = 11u64;
            (0..cols).map(|_| unit(&mut s)).collect()
        };
        let lq = quantized(&loose);
        for dtype in FAST {
            let w = weights(dtype, 5, cols, 3 + u64::from(dtype.id()));
            let row = dtype.byte_len(cols).unwrap();
            for wr in w.chunks(row) {
                let (want, mag) = reference(dtype, wr, &exact);
                let got = f64::from(scalar_row(dtype, wr, &xq));
                assert!((got - want).abs() <= 1e-5 * mag, "{dtype} {got} vs {want}");
                let got = f64::from(dot_row(dtype, wr, &xq).unwrap());
                assert!((got - want).abs() <= 1e-5 * mag, "{dtype} {got} vs {want}");
                let (want, mag) = reference(dtype, wr, &loose);
                let got = f64::from(dot_row(dtype, wr, &lq).unwrap());
                assert!((got - want).abs() <= 2e-2 * mag, "{dtype} {got} vs {want}");
            }
        }
    }

    #[test]
    fn other_dtypes_match_dequant_then_dot() {
        let cols = 4352;
        let mut s = 5u64;
        let x: Vec<f32> = (0..cols).map(|_| unit(&mut s)).collect();
        let xq = quantized(&x);
        for dtype in OTHER {
            let w = weights(dtype, 3, cols, 9 + u64::from(dtype.id()));
            let row = dtype.byte_len(cols).unwrap();
            for wr in w.chunks(row) {
                let (want, mag) = reference(dtype, wr, &x);
                let got = f64::from(dot_row(dtype, wr, &xq).unwrap());
                assert!((got - want).abs() <= 1e-4 * mag, "{dtype} {got} vs {want}");
            }
        }
    }

    #[test]
    fn matmul_equals_matvecs() {
        let (rows, cols) = (7, 512);
        let inputs: Vec<Q8Row> = (0..5)
            .map(|i| {
                let mut s = 20 + i as u64;
                quantized(
                    &(0..cols)
                        .map(|_| unit(&mut s) * (i + 1) as f32)
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        for dtype in FAST.into_iter().chain([DType::Q4_0, DType::F16]) {
            let w = weights(dtype, rows, cols, 40 + u64::from(dtype.id()));
            for k in 1..=5 {
                let xs: Vec<&Q8Row> = inputs.iter().take(k).collect();
                let range = 1..rows - 1;
                let n = range.len();
                let mut all = vec![0.0f32; k * n];
                matmul_input_major(dtype, &w, cols, range.clone(), &xs, &mut all).unwrap();
                for (i, x) in xs.iter().enumerate() {
                    let mut one = vec![0.0f32; n];
                    matvec(dtype, &w, cols, range.clone(), x, &mut one).unwrap();
                    assert_eq!(&all[i * n..(i + 1) * n], &one[..], "{dtype} k={k} i={i}");
                    let row = dtype.byte_len(cols).unwrap();
                    let direct = dot_row(dtype, &w[row * range.start..][..row], x).unwrap();
                    assert_eq!(one[0], direct);
                }
            }
        }
    }

    #[test]
    fn weight_major_is_transposed_input_major() {
        let (rows, cols, k) = (6, 512, 5);
        let inputs: Vec<Q8Row> = (0..k)
            .map(|i| {
                let mut s = 90 + i as u64;
                quantized(&(0..cols).map(|_| unit(&mut s)).collect::<Vec<_>>())
            })
            .collect();
        let xs: Vec<&Q8Row> = inputs.iter().collect();
        let range = 1..rows - 1;
        let n = range.len();
        for dtype in FAST.into_iter().chain([DType::Q4_0, DType::F16]) {
            let w = weights(dtype, rows, cols, 80 + u64::from(dtype.id()));
            let mut a = vec![0.0f32; k * n];
            let mut b = vec![0.0f32; k * n];
            matmul_input_major(dtype, &w, cols, range.clone(), &xs, &mut a).unwrap();
            matmul_weight_major(dtype, &w, cols, range.clone(), &xs, &mut b).unwrap();
            for r in 0..n {
                for i in 0..k {
                    assert_eq!(b[r * k + i], a[i * n + r], "{dtype} r={r} i={i}");
                }
            }
            assert!(matches!(
                matmul_weight_major(dtype, &w, cols, range.clone(), &xs, &mut b[1..]),
                Err(NuminaError::ShapeMismatch { .. })
            ));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar() {
        if simd::level() != simd::Level::Avx2 {
            return;
        }
        let (rows, cols) = (6, 1024);
        let inputs: Vec<Q8Row> = (0..5)
            .map(|i| {
                let mut s = 70 + i as u64;
                quantized(&(0..cols).map(|_| unit(&mut s)).collect::<Vec<_>>())
            })
            .collect();
        let xs: Vec<&Q8Row> = inputs.iter().collect();
        for dtype in FAST {
            let w = weights(dtype, rows, cols, 60 + u64::from(dtype.id()));
            let row = dtype.byte_len(cols).unwrap();
            let mut fast = vec![0.0f32; rows * xs.len()];
            let mut slow = fast.clone();
            let strides = Strides {
                input: rows,
                row: 1,
            };
            // SAFETY: the level check above means AVX2 and FMA are present.
            unsafe { dot_avx2::rows(dtype, &w, row, &xs, &mut fast, strides) };
            rows_scalar(dtype, &w, row, &xs, &mut slow, strides);
            for (i, (a, b)) in fast.iter().zip(&slow).enumerate() {
                let (r, k) = (i % rows, i / rows);
                let (_, mag) = reference(dtype, &w[r * row..(r + 1) * row], &inputs[k].raw);
                assert!(f64::from((a - b).abs()) <= 1e-5 * mag, "{dtype} {a} vs {b}");
            }
        }
    }

    fn reversed() -> Range<usize> {
        Range { start: 3, end: 1 }
    }

    #[test]
    fn rejects_bad_shapes_and_survives_garbage() {
        let cols = 256;
        let x = quantized(&vec![0.5; cols]);
        let w = weights(DType::Q8_0, 4, cols, 1);
        let mut y = vec![0.0; 2];
        let q8 = DType::Q8_0;
        assert!(matches!(
            matvec(q8, &w, cols, 1..3, &x, &mut y[..1]),
            Err(NuminaError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            matvec(q8, &w, cols, 3..5, &x, &mut y),
            Err(NuminaError::ByteLength { .. })
        ));
        assert!(matches!(
            matvec(q8, &w, cols, reversed(), &x, &mut y[..0]),
            Err(NuminaError::SliceOutOfRange { .. })
        ));
        assert!(matches!(
            matvec(q8, &w, 128, 0..2, &x, &mut y),
            Err(NuminaError::ShapeMismatch { .. })
        ));
        assert!(matches!(
            matvec(DType::Q4K, &w, 100, 0..1, &x, &mut y[..1]),
            Err(NuminaError::BlockAlignment { .. })
        ));
        assert!(matches!(
            matvec(q8, &w, cols, usize::MAX - 1..usize::MAX, &x, &mut y[..1]),
            Err(NuminaError::ShapeOverflow { .. })
        ));
        assert!(matches!(
            dot_row(q8, &w[..10], &x),
            Err(NuminaError::ByteLength { .. })
        ));
        assert!(matches!(
            dot_row(DType::I32, &vec![0; 4 * cols], &x),
            Err(NuminaError::UnsupportedDType { .. })
        ));
        let mut s = 99u64;
        for dtype in FAST.into_iter().chain(OTHER) {
            let n = dtype.byte_len(cols).unwrap();
            for _ in 0..8 {
                let junk: Vec<u8> = (0..n).map(|_| xorshift(&mut s) as u8).collect();
                let _ = dot_row(dtype, &junk, &x).unwrap();
            }
        }
    }
}
