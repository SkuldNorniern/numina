mod scalar;

pub(super) fn sum_f32(x: &[f32]) -> f32 {
    scalar::sum_f32(x)
}

pub(super) fn max_f32(x: &[f32]) -> f32 {
    scalar::max_f32(x)
}

pub(super) fn min_f32(x: &[f32]) -> f32 {
    scalar::min_f32(x)
}

pub(super) fn sum_f64(x: &[f64]) -> f64 {
    scalar::sum_f64(x)
}

pub(super) fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
    scalar::f16_to_f32(src, dst);
}

pub(super) fn bf16_to_f32(src: &[u16], dst: &mut [f32]) {
    scalar::bf16_to_f32(src, dst);
}

pub(super) fn f32_to_f16(src: &[f32], dst: &mut [u16]) {
    scalar::f32_to_f16(src, dst);
}

pub(super) fn f32_to_bf16(src: &[f32], dst: &mut [u16]) {
    scalar::f32_to_bf16(src, dst);
}
