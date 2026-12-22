/// `x / (1 + exp(-x))` on every element in place.
pub fn silu(x: &mut [f32]) {
    for v in x {
        *v = *v / (1.0 + (-*v).exp());
    }
}

/// `1 / (1 + exp(-x))` on every element in place.
pub fn sigmoid(x: &mut [f32]) {
    for v in x {
        *v = 1.0 / (1.0 + (-*v).exp());
    }
}

/// `ln(1 + exp(x))` on every element in place, computed as `exp(x).ln_1p()`, and `x` itself
/// when `x > 20`.
pub fn softplus(x: &mut [f32]) {
    for v in x {
        if *v <= 20.0 {
            *v = v.exp().ln_1p();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_f64_reference() {
        let x: Vec<f32> = (0..121).map(|i| (i as f32 - 60.0) * 0.5).collect();
        let (mut a, mut b, mut c) = (x.clone(), x.clone(), x.clone());
        silu(&mut a);
        sigmoid(&mut b);
        softplus(&mut c);
        for (i, &v) in x.iter().enumerate() {
            let v = f64::from(v);
            let s = 1.0 / (1.0 + (-v).exp());
            assert!((f64::from(a[i]) - v * s).abs() < 1e-5 * v.abs().max(1.0));
            assert!((f64::from(b[i]) - s).abs() < 1e-6);
            assert!((f64::from(c[i]) - v.exp().ln_1p()).abs() < 1e-5 * v.abs().max(1.0));
        }
    }
}
