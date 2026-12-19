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

pub(super) fn sum_f32(x: &[f32]) -> f32 {
    let mut acc = [0.0f32; 32];
    let mut blocks = x.chunks_exact(32);
    for block in &mut blocks {
        for (a, &v) in acc.iter_mut().zip(block) {
            *a += v;
        }
    }
    let mut rest = blocks.remainder().chunks_exact(8);
    for block in &mut rest {
        for (a, &v) in acc.iter_mut().zip(block) {
            *a += v;
        }
    }
    let mut lanes = [0.0f32; 8];
    for (i, lane) in lanes.iter_mut().enumerate() {
        *lane = (acc[i] + acc[8 + i]) + (acc[16 + i] + acc[24 + i]);
    }
    let quad = [
        lanes[0] + lanes[4],
        lanes[1] + lanes[5],
        lanes[2] + lanes[6],
        lanes[3] + lanes[7],
    ];
    let mut total = (quad[0] + quad[2]) + (quad[1] + quad[3]);
    for &v in rest.remainder() {
        total += v;
    }
    total
}

pub(super) fn max_f32(x: &[f32]) -> f32 {
    if x.iter().any(|v| v.is_nan()) {
        return f32::NAN;
    }
    x.iter()
        .fold(f32::NEG_INFINITY, |m, &v| if v > m { v } else { m })
}

pub(super) fn min_f32(x: &[f32]) -> f32 {
    if x.iter().any(|v| v.is_nan()) {
        return f32::NAN;
    }
    x.iter()
        .fold(f32::INFINITY, |m, &v| if v < m { v } else { m })
}

pub(super) fn sum_f64(x: &[f64]) -> f64 {
    let mut acc = [0.0f64; 4];
    let mut blocks = x.chunks_exact(4);
    for block in &mut blocks {
        for (a, &v) in acc.iter_mut().zip(block) {
            *a += v;
        }
    }
    let mut total = (acc[0] + acc[2]) + (acc[1] + acc[3]);
    for &v in blocks.remainder() {
        total += v;
    }
    total
}
