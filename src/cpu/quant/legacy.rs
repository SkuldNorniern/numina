use super::grids::KVALUES_MXFP4;
use super::{half, le32};

fn nibbles(q: u8) -> (i32, i32) {
    (i32::from(q & 0x0F), i32::from(q >> 4))
}

pub(super) fn q4_0(b: &[u8; 18], y: &mut [f32; 32]) {
    let d = half(b, 0);
    for j in 0..16 {
        let (lo, hi) = nibbles(b[2 + j]);
        y[j] = (lo - 8) as f32 * d;
        y[j + 16] = (hi - 8) as f32 * d;
    }
}

pub(super) fn q4_1(b: &[u8; 20], y: &mut [f32; 32]) {
    let d = half(b, 0);
    let m = half(b, 2);
    for j in 0..16 {
        let (lo, hi) = nibbles(b[4 + j]);
        y[j] = lo as f32 * d + m;
        y[j + 16] = hi as f32 * d + m;
    }
}

pub(super) fn q5_0(b: &[u8; 22], y: &mut [f32; 32]) {
    let d = half(b, 0);
    let qh = le32(b, 2);
    for j in 0..16 {
        let hi0 = ((qh >> j) << 4) & 0x10;
        let hi1 = (qh >> (j + 12)) & 0x10;
        let q = u32::from(b[6 + j]);
        y[j] = (((q & 0x0F) | hi0) as i32 - 16) as f32 * d;
        y[j + 16] = (((q >> 4) | hi1) as i32 - 16) as f32 * d;
    }
}

pub(super) fn q5_1(b: &[u8; 24], y: &mut [f32; 32]) {
    let d = half(b, 0);
    let m = half(b, 2);
    let qh = le32(b, 4);
    for j in 0..16 {
        let hi0 = ((qh >> j) << 4) & 0x10;
        let hi1 = (qh >> (j + 12)) & 0x10;
        let q = u32::from(b[8 + j]);
        y[j] = ((q & 0x0F) | hi0) as f32 * d + m;
        y[j + 16] = ((q >> 4) | hi1) as f32 * d + m;
    }
}

pub(super) fn q8_0(b: &[u8; 34], y: &mut [f32; 32]) {
    let d = half(b, 0);
    for j in 0..32 {
        y[j] = f32::from(b[2 + j] as i8) * d;
    }
}

pub(super) fn q8_1(b: &[u8; 36], y: &mut [f32; 32]) {
    let d = half(b, 0);
    for j in 0..32 {
        y[j] = f32::from(b[4 + j] as i8) * d;
    }
}

fn e8m0_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000u32 << x
    } else {
        u32::from(x - 1) << 23
    };
    f32::from_bits(bits)
}

pub(super) fn mxfp4(b: &[u8; 17], y: &mut [f32; 32]) {
    let d = e8m0_half(b[0]);
    for j in 0..16 {
        let q = b[1 + j];
        y[j] = f32::from(KVALUES_MXFP4[usize::from(q & 0x0F)]) * d;
        y[j + 16] = f32::from(KVALUES_MXFP4[usize::from(q >> 4)]) * d;
    }
}
