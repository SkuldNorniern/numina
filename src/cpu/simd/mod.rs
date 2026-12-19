mod scalar;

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
