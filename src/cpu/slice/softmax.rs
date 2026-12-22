fn max(x: &[f32]) -> f32 {
    x.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// Softmax of `x` in place: `exp(x - max) / sum`.
///
/// `max` folds [`f32::max`] from negative infinity, so NaN is skipped unless every element is
/// NaN. The sum adds the exponentials in index order in `f32` starting from `0.0`, then every
/// element is divided by it. An empty slice is left alone, a slice of only negative infinity
/// becomes NaN.
pub fn softmax(x: &mut [f32]) {
    let max = max(x);
    let mut sum = 0.0;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x.iter_mut() {
        *v /= sum;
    }
}

/// Log-softmax of `x` in place: `x - (max + ln(sum(exp(x - max))))`.
///
/// `max` is that of [`softmax`]. The sum adds `exp(x - max)` in index order in `f32` starting
/// from `-0.0` as [`Iterator::sum`] does. The shift `max + ln(sum)` is rounded once before it
/// is subtracted from every element. An empty slice is left alone.
pub fn log_softmax(x: &mut [f32]) {
    let max = max(x);
    let sum: f32 = x.iter().map(|v| (v - max).exp()).sum();
    let shift = max + sum.ln();
    for v in x.iter_mut() {
        *v -= shift;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(x: &[f32]) -> Vec<f64> {
        let max = x
            .iter()
            .map(|&v| f64::from(v))
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = x.iter().map(|&v| (f64::from(v) - max).exp()).sum();
        x.iter().map(|&v| f64::from(v) - max - sum.ln()).collect()
    }

    #[test]
    fn matches_f64_reference() {
        for x in [
            vec![1000.0f32, 1001.0, 1002.0],
            (0..257)
                .map(|i| ((i * 13 % 31) as f32 - 15.0) * 0.4)
                .collect(),
        ] {
            let want = reference(&x);
            let mut s = x.clone();
            softmax(&mut s);
            let mut l = x.clone();
            log_softmax(&mut l);
            for ((p, q), w) in s.iter().zip(&l).zip(&want) {
                assert!((f64::from(*p) - w.exp()).abs() < 1e-6);
                assert!((f64::from(*q) - w).abs() < 1e-4);
            }
        }
        let mut empty: [f32; 0] = [];
        softmax(&mut empty);
        log_softmax(&mut empty);
    }
}
