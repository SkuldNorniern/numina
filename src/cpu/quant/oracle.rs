//! Literal translations of the ggml `dequantize_row_*` loops, one block at a time.
#![allow(clippy::needless_range_loop, clippy::identity_op)]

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

use super::grids::*;

fn g64(table: &[u64], i: usize) -> [u8; 8] {
    table[i].to_le_bytes()
}

fn g32(table: &[u32], i: usize) -> [u8; 4] {
    table[i].to_le_bytes()
}

fn neg(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j] != 0 {
        -1.0
    } else {
        1.0
    }
}

pub fn iq2_xxs(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 0);
    for ib32 in 0..8 {
        let aux8 = &x[2 + 8 * ib32..];
        let aux1 = u32le(x, 2 + 8 * ib32 + 4);
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = g64(&IQ2XXS_GRID, aux8[l] as usize);
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            for j in 0..8 {
                y.push(db * grid[j] as f32 * neg(signs, j));
            }
        }
    }
    y
}

pub fn iq2_xs(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 0);
    let qs = |i: usize| u16::from_le_bytes([x[2 + 2 * i], x[3 + 2 * i]]) as usize;
    for ib32 in 0..8 {
        let sc = x[66 + ib32];
        let db = [
            d * (0.5 + (sc & 0xf) as f32) * 0.25,
            d * (0.5 + (sc >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let grid = g64(&IQ2XS_GRID, qs(4 * ib32 + l) & 511);
            let signs = KSIGNS_IQ2XS[qs(4 * ib32 + l) >> 9];
            for j in 0..8 {
                y.push(db[l / 2] * grid[j] as f32 * neg(signs, j));
            }
        }
    }
    y
}

pub fn iq2_s(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 0);
    let (mut qs, qh, mut signs) = (2, 66, 2 + 32);
    for ib32 in 0..8 {
        let sc = x[74 + ib32];
        let db = [
            d * (0.5 + (sc & 0xf) as f32) * 0.25,
            d * (0.5 + (sc >> 4) as f32) * 0.25,
        ];
        for l in 0..4 {
            let dl = db[l / 2];
            let idx = x[qs + l] as usize | ((x[qh + ib32] as usize) << (8 - 2 * l) & 0x300);
            let grid = g64(&IQ2S_GRID, idx);
            for j in 0..8 {
                y.push(dl * grid[j] as f32 * neg(x[signs + l], j));
            }
        }
        qs += 4;
        signs += 4;
    }
    y
}

pub fn iq3_xxs(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 0);
    let mut qs = 2;
    let sas = 2 + 64;
    for ib32 in 0..8 {
        let aux32 = u32le(x, sas + 4 * ib32);
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let grid1 = g32(&IQ3XXS_GRID, x[qs + 2 * l] as usize);
            let grid2 = g32(&IQ3XXS_GRID, x[qs + 2 * l + 1] as usize);
            let mut row = [0.0f32; 8];
            for j in 0..4 {
                row[j] = db * grid1[j] as f32 * neg(signs, j);
                row[j + 4] = db * grid2[j] as f32 * neg(signs, j + 4);
            }
            y.extend(row);
        }
        qs += 8;
    }
    y
}

pub fn iq3_s(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 0);
    let (mut qs, mut qh, mut signs) = (2, 66, 74);
    let mut ib32 = 0;
    while ib32 < 8 {
        let db1 = d * (1 + 2 * (x[106 + ib32 / 2] & 0xf) as i32) as f32;
        let db2 = d * (1 + 2 * (x[106 + ib32 / 2] >> 4) as i32) as f32;
        for (db, h) in [(db1, 0), (db2, 1)] {
            for l in 0..4 {
                let qhv = x[qh + h] as usize;
                let grid1 = g32(
                    &IQ3S_GRID,
                    x[qs + 2 * l] as usize | ((qhv << (8 - 2 * l)) & 256),
                );
                let grid2 = g32(
                    &IQ3S_GRID,
                    x[qs + 2 * l + 1] as usize | ((qhv << (7 - 2 * l)) & 256),
                );
                let mut row = [0.0f32; 8];
                for j in 0..4 {
                    row[j] = db * grid1[j] as f32 * neg(x[signs + l], j);
                    row[j + 4] = db * grid2[j] as f32 * neg(x[signs + l], j + 4);
                }
                y.extend(row);
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
        ib32 += 2;
    }
    y
}

pub fn iq1_s(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 0);
    let mut qs = 2;
    for ib in 0..8 {
        let qh = u16::from_le_bytes([x[34 + 2 * ib], x[35 + 2 * ib]]) as usize;
        let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
        let delta = if qh & 0x8000 != 0 { -0.125f32 } else { 0.125 };
        for l in 0..4 {
            let grid = g64(
                &IQ1S_GRID,
                x[qs + l] as usize | (((qh >> (3 * l)) & 7) << 8),
            );
            for j in 0..8 {
                y.push(dl * ((grid[j] as i8) as f32 + delta));
            }
        }
        qs += 4;
    }
    y
}

pub fn iq1_m(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let sc: Vec<u16> = (0..4)
        .map(|i| u16::from_le_bytes([x[48 + 2 * i], x[49 + 2 * i]]))
        .collect();
    let scale =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = f16(&scale.to_le_bytes(), 0);
    let (mut qs, mut qh) = (0, 32);
    for ib in 0..8 {
        let dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) as i32 + 1) as f32;
        let dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) as i32 + 1) as f32;
        let h = |k: usize| x[qh + k] as usize;
        let idx = [
            x[qs] as usize | ((h(0) << 8) & 0x700),
            x[qs + 1] as usize | ((h(0) << 4) & 0x700),
            x[qs + 2] as usize | ((h(1) << 8) & 0x700),
            x[qs + 3] as usize | ((h(1) << 4) & 0x700),
        ];
        let delta = [
            if h(0) & 0x08 != 0 { -0.125f32 } else { 0.125 },
            if h(0) & 0x80 != 0 { -0.125 } else { 0.125 },
            if h(1) & 0x08 != 0 { -0.125 } else { 0.125 },
            if h(1) & 0x80 != 0 { -0.125 } else { 0.125 },
        ];
        for l in 0..2 {
            let grid = g64(&IQ1S_GRID, idx[l]);
            for j in 0..8 {
                y.push(dl1 * ((grid[j] as i8) as f32 + delta[l]));
            }
        }
        for l in 2..4 {
            let grid = g64(&IQ1S_GRID, idx[l]);
            for j in 0..8 {
                y.push(dl2 * ((grid[j] as i8) as f32 + delta[l]));
            }
        }
        qs += 4;
        qh += 2;
    }
    y
}

pub fn iq4_nl(x: &[u8]) -> Vec<f32> {
    let mut y = vec![0.0; 32];
    let d = f16(x, 0);
    for j in 0..16 {
        y[j] = d * KVALUES_IQ4NL[(x[2 + j] & 0xf) as usize] as f32;
        y[j + 16] = d * KVALUES_IQ4NL[(x[2 + j] >> 4) as usize] as f32;
    }
    y
}

pub fn iq4_xs(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 0);
    let scales_h = u16::from_le_bytes([x[2], x[3]]) as i32;
    let mut qs = 8;
    for ib in 0..8 {
        let ls = (((x[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) as i32)
            | (((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        let mut row = [0.0f32; 32];
        for j in 0..16 {
            row[j] = dl * KVALUES_IQ4NL[(x[qs + j] & 0xf) as usize] as f32;
            row[j + 16] = dl * KVALUES_IQ4NL[(x[qs + j] >> 4) as usize] as f32;
        }
        y.extend(row);
        qs += 16;
    }
    y
}

pub fn tq1_0(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let pow3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    let d = f16(x, 52);
    let step = |q: u8, n: usize| {
        let q = q.wrapping_mul(pow3[n]);
        (((q as u16) * 3) >> 8) as i16
    };
    let qs_len = 48;
    let mut j = 0;
    while j < qs_len - qs_len % 32 {
        for n in 0..5 {
            for m in 0..32 {
                y.push((step(x[j + m], n) - 1) as f32 * d);
            }
        }
        j += 32;
    }
    j = qs_len - qs_len % 32;
    while j < qs_len {
        for n in 0..5 {
            for m in 0..16 {
                y.push((step(x[j + m], n) - 1) as f32 * d);
            }
        }
        j += 16;
    }
    for n in 0..4 {
        for j in 0..4 {
            y.push((step(x[48 + j], n) - 1) as f32 * d);
        }
    }
    y
}

pub fn tq2_0(x: &[u8]) -> Vec<f32> {
    let mut y = Vec::new();
    let d = f16(x, 64);
    let mut j = 0;
    while j < 64 {
        for l in 0..4 {
            for m in 0..32 {
                let q = ((x[j + m] >> (l * 2)) & 3) as i8;
                y.push((q - 1) as f32 * d);
            }
        }
        j += 32;
    }
    y
}

fn e8m0_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x00200000u32 << x
    } else {
        ((x - 1) as u32) << 23
    };
    f32::from_bits(bits)
}

pub fn mxfp4(x: &[u8]) -> Vec<f32> {
    let mut y = vec![0.0; 32];
    let d = e8m0_half(x[0]);
    for j in 0..16 {
        let x0 = KVALUES_MXFP4[(x[1 + j] & 0x0F) as usize];
        let x1 = KVALUES_MXFP4[(x[1 + j] >> 4) as usize];
        y[j] = x0 as f32 * d;
        y[j + 16] = x1 as f32 * d;
    }
    y
}
