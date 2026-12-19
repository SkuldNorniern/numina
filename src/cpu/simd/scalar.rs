use crate::dtype::{BFloat16, Float16};

pub(super) fn f16_to_f32(src: &[u16], dst: &mut [f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = Float16::from_bits(s).to_f32();
    }
}

pub(super) fn bf16_to_f32(src: &[u16], dst: &mut [f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = BFloat16::from_bits(s).to_f32();
    }
}

pub(super) fn f32_to_f16(src: &[f32], dst: &mut [u16]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = Float16::from_f32(s).to_bits();
    }
}

pub(super) fn f32_to_bf16(src: &[f32], dst: &mut [u16]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = BFloat16::from_f32(s).to_bits();
    }
}
