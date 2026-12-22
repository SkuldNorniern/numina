use crate::error::{NuminaError, Result};

fn check(expected: usize, got: usize) -> Result<()> {
    if expected == got {
        Ok(())
    } else {
        Err(NuminaError::ShapeMismatch {
            expected: vec![expected],
            got: vec![got],
        })
    }
}

fn sum_squares(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum()
}

fn rms_scale(x: &[f32], eps: f32) -> f32 {
    1.0 / (sum_squares(x) / x.len() as f32 + eps).sqrt()
}

/// `out[i] = x[i] * inv * weight[i]` with `inv = 1 / sqrt(sum(x * x) / n + eps)`.
///
/// The squares are summed in index order in `f32` starting from `-0.0` as
/// [`Iterator::sum`] does, divided by `n = x.len()` as `f32`, then `inv` is rounded once.
/// `(x[i] * inv)` rounds before the product with `weight[i]`. `weight.len()` and `out.len()`
/// must equal `x.len()`, otherwise [`NuminaError::ShapeMismatch`].
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) -> Result<()> {
    check(x.len(), weight.len())?;
    check(x.len(), out.len())?;
    let inv = rms_scale(x, eps);
    for ((o, v), w) in out.iter_mut().zip(x).zip(weight) {
        *o = v * inv * w;
    }
    Ok(())
}

/// [`rms_norm`] writing back into `x`, bit-identical to it.
pub fn rms_norm_in_place(x: &mut [f32], weight: &[f32], eps: f32) -> Result<()> {
    check(x.len(), weight.len())?;
    let inv = rms_scale(x, eps);
    for (v, w) in x.iter_mut().zip(weight) {
        *v = *v * inv * w;
    }
    Ok(())
}

/// `x[i] *= 1 / sqrt(sum(x * x) + eps)` in place.
///
/// `eps` is added to the sum of squares, not to a mean. The squares are summed in index order
/// in `f32` starting from `-0.0` as [`Iterator::sum`] does, and the scale is rounded once.
pub fn l2_norm(x: &mut [f32], eps: f32) {
    let inv = 1.0 / (sum_squares(x) + eps).sqrt();
    for v in x {
        *v *= inv;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> (Vec<f32>, Vec<f32>) {
        let x = (0..97).map(|i| ((i * 7 % 19) as f32 - 9.0) * 0.3).collect();
        let w = (0..97).map(|i| 0.5 + (i % 5) as f32 * 0.25).collect();
        (x, w)
    }

    #[test]
    fn matches_f64_reference() {
        let (x, w) = sample();
        let eps = 1e-6;
        let ss: f64 = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let rms = 1.0 / (ss / x.len() as f64 + f64::from(eps)).sqrt();
        let l2 = 1.0 / (ss + f64::from(eps)).sqrt();
        let mut out = vec![0.0; x.len()];
        rms_norm(&x, &w, eps, &mut out).unwrap();
        let mut same = x.clone();
        rms_norm_in_place(&mut same, &w, eps).unwrap();
        let mut unit = x.clone();
        l2_norm(&mut unit, eps);
        for i in 0..x.len() {
            assert_eq!(out[i].to_bits(), same[i].to_bits());
            let v = f64::from(x[i]);
            assert!((f64::from(out[i]) - v * rms * f64::from(w[i])).abs() < 1e-5);
            assert!((f64::from(unit[i]) - v * l2).abs() < 1e-6);
        }
    }

    #[test]
    fn rejects_mismatched_lengths() {
        let (x, w) = sample();
        let err = Err(NuminaError::ShapeMismatch {
            expected: vec![97],
            got: vec![96],
        });
        let mut out = vec![0.0; 97];
        assert_eq!(rms_norm(&x, &w[1..], 1e-6, &mut out), err);
        assert_eq!(rms_norm(&x, &w, 1e-6, &mut out[1..]), err);
        assert_eq!(rms_norm_in_place(&mut out, &w[1..], 1e-6), err);
    }
}
