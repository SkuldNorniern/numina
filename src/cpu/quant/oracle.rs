//! Literal translations of the ggml `dequantize_row_*` loops, one block at a time.

pub fn f16(b: &[u8], at: usize) -> f32 {
    let h = u32::from(u16::from_le_bytes([b[at], b[at + 1]]));
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let exp = (h >> 10) & 31;
    let man = (h & 1023) as f32;
    match exp {
        0 => sign * man * 2f32.powi(-24),
        31 if man == 0.0 => sign * f32::INFINITY,
        31 => f32::NAN,
        _ => sign * (1.0 + man / 1024.0) * 2f32.powi(exp as i32 - 15),
    }
}

fn u32le(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

pub fn q4_0(x: &[u8]) -> Vec<f32> {
    let mut y = vec![0.0; 32];
    let d = f16(x, 0);
    for j in 0..16 {
        let x0 = (x[2 + j] & 0x0F) as i32 - 8;
        let x1 = (x[2 + j] >> 4) as i32 - 8;
        y[j] = x0 as f32 * d;
        y[j + 16] = x1 as f32 * d;
    }
    y
}

pub fn q4_1(x: &[u8]) -> Vec<f32> {
    let mut y = vec![0.0; 32];
    let d = f16(x, 0);
    let m = f16(x, 2);
    for j in 0..16 {
        let x0 = (x[4 + j] & 0x0F) as i32;
        let x1 = (x[4 + j] >> 4) as i32;
        y[j] = x0 as f32 * d + m;
        y[j + 16] = x1 as f32 * d + m;
    }
    y
}

pub fn q5_0(x: &[u8]) -> Vec<f32> {
    let mut y = vec![0.0; 32];
    let d = f16(x, 0);
    let qh = u32le(x, 2);
    for j in 0..16 {
        let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = ((x[6 + j] & 0x0F) | xh_0) as i32 - 16;
        let x1 = ((x[6 + j] >> 4) | xh_1) as i32 - 16;
        y[j] = x0 as f32 * d;
        y[j + 16] = x1 as f32 * d;
    }
    y
}

pub fn q5_1(x: &[u8]) -> Vec<f32> {
    let mut y = vec![0.0; 32];
    let d = f16(x, 0);
    let m = f16(x, 2);
    let qh = u32le(x, 4);
    for j in 0..16 {
        let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = ((x[8 + j] & 0x0F) | xh_0) as i32;
        let x1 = ((x[8 + j] >> 4) | xh_1) as i32;
        y[j] = x0 as f32 * d + m;
        y[j + 16] = x1 as f32 * d + m;
    }
    y
}

pub fn q8_0(x: &[u8]) -> Vec<f32> {
    let d = f16(x, 0);
    (0..32).map(|j| (x[2 + j] as i8) as f32 * d).collect()
}

pub fn q8_1(x: &[u8]) -> Vec<f32> {
    let d = f16(x, 0);
    (0..32).map(|j| (x[4 + j] as i8) as f32 * d).collect()
}

fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn q2_k(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let (scales, qs) = (&x[0..16], &x[16..80]);
    let d = f16(x, 80);
    let min = f16(x, 82);
    let mut q = 0;
    let mut is = 0;
    let mut n = 0;
    while n < 256 {
        let mut shift = 0;
        for _ in 0..4 {
            let mut sc = scales[is];
            is += 1;
            let mut dl = d * (sc & 0xF) as f32;
            let mut ml = min * (sc >> 4) as f32;
            for l in 0..16 {
                y.push(dl * ((qs[q + l] >> shift) & 3) as i8 as f32 - ml);
            }
            sc = scales[is];
            is += 1;
            dl = d * (sc & 0xF) as f32;
            ml = min * (sc >> 4) as f32;
            for l in 0..16 {
                y.push(dl * ((qs[q + l + 16] >> shift) & 3) as i8 as f32 - ml);
            }
            shift += 2;
        }
        q += 32;
        n += 128;
    }
    y
}

pub fn q3_k(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let (hm, qs) = (&x[0..32], &x[32..96]);
    let d_all = f16(x, 108);
    let mut aux = [u32le(x, 96), u32le(x, 100), u32le(x, 104), 0];
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f0f0f) | (((tmp >> 4) & 0x03030303) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f0f0f) | (((tmp >> 6) & 0x03030303) << 4);
    aux[0] = (aux[0] & 0x0f0f0f0f) | ((tmp & 0x03030303) << 4);
    aux[1] = (aux[1] & 0x0f0f0f0f) | (((tmp >> 2) & 0x03030303) << 4);
    let mut scales = Vec::new();
    for w in aux {
        scales.extend(w.to_le_bytes().map(|v| v as i8));
    }
    let mut m = 1u8;
    let mut q = 0;
    let mut is = 0;
    let mut n = 0;
    while n < 256 {
        let mut shift = 0;
        for _ in 0..4 {
            let mut dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let h = if hm[l] & m != 0 { 0 } else { 4 };
                y.push(dl * (((qs[q + l] >> shift) & 3) as i8 as i32 - h) as f32);
            }
            dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let h = if hm[l + 16] & m != 0 { 0 } else { 4 };
                y.push(dl * (((qs[q + l + 16] >> shift) & 3) as i8 as i32 - h) as f32);
            }
            shift += 2;
            m <<= 1;
        }
        q += 32;
        n += 128;
    }
    y
}

pub fn q4_k(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 0);
    let min = f16(x, 2);
    let scales = &x[4..16];
    let mut q = 16;
    let mut is = 0;
    let mut j = 0;
    while j < 256 {
        let (sc, m) = get_scale_min_k4(is, scales);
        let d1 = d * sc as f32;
        let m1 = min * m as f32;
        let (sc, m) = get_scale_min_k4(is + 1, scales);
        let d2 = d * sc as f32;
        let m2 = min * m as f32;
        for l in 0..32 {
            y.push(d1 * (x[q + l] & 0xF) as f32 - m1);
        }
        for l in 0..32 {
            y.push(d2 * (x[q + l] >> 4) as f32 - m2);
        }
        q += 32;
        is += 2;
        j += 64;
    }
    y
}

pub fn q5_k(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 0);
    let min = f16(x, 2);
    let scales = &x[4..16];
    let qh = &x[16..48];
    let mut ql = 48;
    let mut is = 0;
    let (mut u1, mut u2) = (1u8, 2u8);
    let mut j = 0;
    while j < 256 {
        let (sc, m) = get_scale_min_k4(is, scales);
        let d1 = d * sc as f32;
        let m1 = min * m as f32;
        let (sc, m) = get_scale_min_k4(is + 1, scales);
        let d2 = d * sc as f32;
        let m2 = min * m as f32;
        for l in 0..32 {
            let v = (x[ql + l] & 0xF) as i32 + if qh[l] & u1 != 0 { 16 } else { 0 };
            y.push(d1 * v as f32 - m1);
        }
        for l in 0..32 {
            let v = (x[ql + l] >> 4) as i32 + if qh[l] & u2 != 0 { 16 } else { 0 };
            y.push(d2 * v as f32 - m2);
        }
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
        j += 64;
    }
    y
}

pub fn q6_k(x: &[u8]) -> Vec<f32> {
    let mut y = vec![0.0f32; 256];
    let d = f16(x, 208);
    let (mut ql, mut qh, mut sc, mut yo) = (0, 128, 192, 0);
    let mut n = 0;
    while n < 256 {
        for l in 0..32 {
            let is = l / 16;
            let q1 = ((x[ql + l] & 0xF) | ((x[qh + l] & 3) << 4)) as i8 as i32 - 32;
            let q2 = ((x[ql + l + 32] & 0xF) | (((x[qh + l] >> 2) & 3) << 4)) as i8 as i32 - 32;
            let q3 = ((x[ql + l] >> 4) | (((x[qh + l] >> 4) & 3) << 4)) as i8 as i32 - 32;
            let q4 = ((x[ql + l + 32] >> 4) | (((x[qh + l] >> 6) & 3) << 4)) as i8 as i32 - 32;
            y[yo + l] = d * (x[sc + is] as i8) as f32 * q1 as f32;
            y[yo + l + 32] = d * (x[sc + is + 2] as i8) as f32 * q2 as f32;
            y[yo + l + 64] = d * (x[sc + is + 4] as i8) as f32 * q3 as f32;
            y[yo + l + 96] = d * (x[sc + is + 6] as i8) as f32 * q4 as f32;
        }
        yo += 128;
        ql += 64;
        qh += 32;
        sc += 8;
        n += 128;
    }
    y
}

pub fn q8_k(x: &[u8]) -> Vec<f32> {
    let d = f32::from_bits(u32le(x, 0));
    (0..256).map(|j| d * (x[4 + j] as i8) as f32).collect()
}
