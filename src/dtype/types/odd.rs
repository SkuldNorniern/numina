pub(crate) fn f64_to_f32_odd(value: f64) -> f32 {
    let near = value as f32;
    if !value.is_finite() || value == 0.0 || f64::from(near) == value {
        return near;
    }
    let mut bits = near.to_bits();
    if f64::from(near).abs() > value.abs() {
        bits -= 1;
    }
    f32::from_bits(bits | 1)
}

pub(crate) fn int_to_f32_odd(value: i128) -> f32 {
    let near = value as f32;
    if near as i128 == value {
        return near;
    }
    let mut bits = near.to_bits();
    if (near as i128).unsigned_abs() > value.unsigned_abs() {
        bits -= 1;
    }
    f32::from_bits(bits | 1)
}
