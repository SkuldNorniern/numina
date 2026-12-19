use super::{half, le32};

pub(super) fn scale_min(j: usize, s: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (s[j] & 63, s[j + 4] & 63)
    } else {
        (
            (s[j + 4] & 0xF) | ((s[j - 4] >> 6) << 4),
            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
        )
    }
}

fn scales12<const N: usize>(b: &[u8; N], at: usize) -> [u8; 12] {
    let mut s = [0u8; 12];
    s.copy_from_slice(&b[at..at + 12]);
    s
}

pub(super) fn q2_k(b: &[u8; 84], y: &mut [f32; 256]) {
    let d = half(b, 80);
    let min = half(b, 82);
    let mut is = 0;
    let mut o = 0;
    for n in 0..2 {
        let q = 16 + 32 * n;
        for j in 0..4 {
            let shift = 2 * j;
            for h in 0..2 {
                let sc = b[is];
                is += 1;
                let dl = d * f32::from(sc & 0xF);
                let ml = min * f32::from(sc >> 4);
                for l in 0..16 {
                    let v = ((b[q + 16 * h + l] >> shift) & 3) as i8;
                    y[o] = dl * f32::from(v) - ml;
                    o += 1;
                }
            }
        }
    }
}

pub(super) fn q3_k(b: &[u8; 110], y: &mut [f32; 256]) {
    const K1: u32 = 0x0303_0303;
    const K2: u32 = 0x0f0f_0f0f;
    let d_all = half(b, 108);
    let (a0, a1, tmp) = (le32(b, 96), le32(b, 100), le32(b, 104));
    let words = [
        (a0 & K2) | ((tmp & K1) << 4),
        (a1 & K2) | (((tmp >> 2) & K1) << 4),
        ((a0 >> 4) & K2) | (((tmp >> 4) & K1) << 4),
        ((a1 >> 4) & K2) | (((tmp >> 6) & K1) << 4),
    ];
    let mut scales = [0i8; 16];
    for (i, w) in words.iter().enumerate() {
        for (k, byte) in w.to_le_bytes().iter().enumerate() {
            scales[4 * i + k] = *byte as i8;
        }
    }
    let mut m = 1u8;
    let mut is = 0;
    let mut o = 0;
    for n in 0..2 {
        let q = 32 + 32 * n;
        let mut shift = 0;
        for _ in 0..4 {
            for h in 0..2 {
                let dl = d_all * (i32::from(scales[is]) - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let low = i32::from(((b[q + 16 * h + l] >> shift) & 3) as i8);
                    let high = if b[16 * h + l] & m != 0 { 0 } else { 4 };
                    y[o] = dl * (low - high) as f32;
                    o += 1;
                }
            }
            shift += 2;
            m <<= 1;
        }
    }
}

pub(super) fn q4_k(b: &[u8; 144], y: &mut [f32; 256]) {
    let d = half(b, 0);
    let min = half(b, 2);
    let scales = scales12(b, 4);
    for j in 0..4 {
        let (sc1, m1) = scale_min(2 * j, &scales);
        let (sc2, m2) = scale_min(2 * j + 1, &scales);
        let (d1, m1) = (d * f32::from(sc1), min * f32::from(m1));
        let (d2, m2) = (d * f32::from(sc2), min * f32::from(m2));
        for l in 0..32 {
            let q = b[16 + 32 * j + l];
            y[64 * j + l] = d1 * f32::from(q & 0xF) - m1;
            y[64 * j + 32 + l] = d2 * f32::from(q >> 4) - m2;
        }
    }
}

pub(super) fn q5_k(b: &[u8; 176], y: &mut [f32; 256]) {
    let d = half(b, 0);
    let min = half(b, 2);
    let scales = scales12(b, 4);
    let (mut u1, mut u2) = (1u8, 2u8);
    for j in 0..4 {
        let (sc1, m1) = scale_min(2 * j, &scales);
        let (sc2, m2) = scale_min(2 * j + 1, &scales);
        let (d1, m1) = (d * f32::from(sc1), min * f32::from(m1));
        let (d2, m2) = (d * f32::from(sc2), min * f32::from(m2));
        for l in 0..32 {
            let q = b[48 + 32 * j + l];
            let qh = b[16 + l];
            let lo = i32::from(q & 0xF) + if qh & u1 != 0 { 16 } else { 0 };
            let hi = i32::from(q >> 4) + if qh & u2 != 0 { 16 } else { 0 };
            y[64 * j + l] = d1 * lo as f32 - m1;
            y[64 * j + 32 + l] = d2 * hi as f32 - m2;
        }
        u1 <<= 2;
        u2 <<= 2;
    }
}

pub(super) fn q6_k(b: &[u8; 210], y: &mut [f32; 256]) {
    let d = half(b, 208);
    for n in 0..2 {
        let (ql, qh, sc) = (64 * n, 128 + 32 * n, 192 + 8 * n);
        for l in 0..32 {
            let is = l / 16;
            let lo0 = b[ql + l];
            let lo1 = b[ql + l + 32];
            let h = b[qh + l];
            let q1 = i32::from(((lo0 & 0xF) | ((h & 3) << 4)) as i8) - 32;
            let q2 = i32::from(((lo1 & 0xF) | (((h >> 2) & 3) << 4)) as i8) - 32;
            let q3 = i32::from(((lo0 >> 4) | (((h >> 4) & 3) << 4)) as i8) - 32;
            let q4 = i32::from(((lo1 >> 4) | (((h >> 6) & 3) << 4)) as i8) - 32;
            let s = |k: usize| f32::from(b[sc + is + k] as i8);
            y[128 * n + l] = d * s(0) * q1 as f32;
            y[128 * n + l + 32] = d * s(2) * q2 as f32;
            y[128 * n + l + 64] = d * s(4) * q3 as f32;
            y[128 * n + l + 96] = d * s(6) * q4 as f32;
        }
    }
}

pub(super) fn q8_k(b: &[u8; 292], y: &mut [f32; 256]) {
    let d = f32::from_bits(le32(b, 0));
    for j in 0..256 {
        y[j] = d * f32::from(b[4 + j] as i8);
    }
}
