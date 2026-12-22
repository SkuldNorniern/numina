use crate::error::{NuminaError, Result};
use std::sync::{Mutex, PoisonError};
use std::thread;

const MIN_ROWS_PER_THREAD: usize = 64;
const MIN_PARALLEL_WORK: usize = 1 << 16;

/// `y[r] = w[r] . x` for a row-major `w` of `rows` rows and `cols` columns.
///
/// Each `y[r]` sums `w[r * cols + c] * x[c]` in increasing `c` in `f32`, starting from `-0.0`
/// as [`Iterator::sum`] does, with no fused multiply-add, so an empty row gives `-0.0`. Rows are split across threads, which
/// never changes a result. `w.len()` must be `rows * cols`, `x.len()` must be `cols` and
/// `y.len()` must be `rows`, otherwise [`NuminaError::ShapeMismatch`].
pub fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) -> Result<()> {
    let want = rows.checked_mul(cols).ok_or(NuminaError::ShapeOverflow {
        dims: vec![rows, cols],
    })?;
    for (expected, got) in [(want, w.len()), (cols, x.len()), (rows, y.len())] {
        if expected != got {
            return Err(NuminaError::ShapeMismatch {
                expected: vec![expected],
                got: vec![got],
            });
        }
    }
    if cols == 0 {
        y.fill(-0.0);
        return Ok(());
    }
    let threads = thread::available_parallelism().map_or(1, |n| n.get());
    if threads < 2 || want < MIN_PARALLEL_WORK {
        rows_into(w, cols, x, y);
        return Ok(());
    }
    let per = rows.div_ceil(threads).max(MIN_ROWS_PER_THREAD);
    let jobs = Mutex::new(y.chunks_mut(per).zip(w.chunks(per * cols)));
    let work = || {
        loop {
            let next = jobs.lock().unwrap_or_else(PoisonError::into_inner).next();
            let Some((y, w)) = next else { break };
            rows_into(w, cols, x, y);
        }
    };
    thread::scope(|s| {
        for _ in 1..rows.div_ceil(per) {
            if thread::Builder::new().spawn_scoped(s, work).is_err() {
                break;
            }
        }
        work();
    });
    Ok(())
}

fn rows_into(w: &[f32], cols: usize, x: &[f32], y: &mut [f32]) {
    for (o, row) in y.iter_mut().zip(w.chunks_exact(cols)) {
        *o = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_f64_reference_and_is_thread_independent() {
        let (rows, cols) = (300, 257);
        let w: Vec<f32> = (0..rows * cols)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.013)
            .collect();
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i * 11 % 23) as f32 - 11.0) * 0.07)
            .collect();
        let mut y = vec![0.0; rows];
        matvec(&w, rows, cols, &x, &mut y).unwrap();
        let mut serial = vec![0.0; rows];
        rows_into(&w, cols, &x, &mut serial);
        assert_eq!(bits(&y), bits(&serial));
        for (r, &got) in y.iter().enumerate() {
            let want: f64 = (0..cols)
                .map(|c| f64::from(w[r * cols + c]) * f64::from(x[c]))
                .sum();
            assert!((f64::from(got) - want).abs() < 1e-4 * want.abs().max(1.0));
        }
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn rejects_mismatched_lengths() {
        let mut y = [0.0; 2];
        let mismatch = |expected: usize, got: usize| {
            Err(NuminaError::ShapeMismatch {
                expected: vec![expected],
                got: vec![got],
            })
        };
        assert_eq!(matvec(&[0.0; 5], 2, 3, &[0.0; 3], &mut y), mismatch(6, 5));
        assert_eq!(matvec(&[0.0; 6], 2, 3, &[0.0; 2], &mut y), mismatch(3, 2));
        assert_eq!(
            matvec(&[0.0; 6], 2, 3, &[0.0; 3], &mut y[..1]),
            mismatch(2, 1)
        );
        assert!(matches!(
            matvec(&[], usize::MAX, 2, &[0.0; 2], &mut y),
            Err(NuminaError::ShapeOverflow { .. })
        ));
    }
}
