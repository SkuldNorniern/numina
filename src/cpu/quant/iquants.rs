use super::grids::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KSIGNS_IQ2XS, KVALUES_IQ4NL,
};
use super::{half, le32};

const IQ1_DELTA: f32 = 0.125;

fn le16<const N: usize>(b: &[u8; N], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn sign(signs: u8, j: usize) -> f32 {
    if signs & KMASK_IQ2XS[j & 7] != 0 {
        -1.0
    } else {
        1.0
    }
}

fn grid8(word: u64, db: f32, signs: u8, y: &mut [f32]) {
    for (j, (y, g)) in y.iter_mut().zip(word.to_le_bytes()).enumerate() {
        *y = db * f32::from(g) * sign(signs, j);
    }
}

fn grid4x2(lo: u32, hi: u32, db: f32, signs: u8, y: &mut [f32]) {
    for (j, g) in lo.to_le_bytes().into_iter().enumerate() {
        y[j] = db * f32::from(g) * sign(signs, j);
    }
    for (j, g) in hi.to_le_bytes().into_iter().enumerate() {
        y[j + 4] = db * f32::from(g) * sign(signs, j + 4);
    }
}

pub(super) fn iq2_xxs(b: &[u8; 66], y: &mut [f32; 256]) {
    let d = half(b, 0);
    for ib32 in 0..8 {
        let at = 2 + 8 * ib32;
        let aux1 = le32(b, at + 4);
        let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[usize::from(b[at + l])];
            let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
            let o = 32 * ib32 + 8 * l;
            grid8(grid, db, signs, &mut y[o..o + 8]);
        }
    }
}

pub(super) fn iq2_xs(b: &[u8; 74], y: &mut [f32; 256]) {
    let d = half(b, 0);
    for ib32 in 0..8 {
        let sc = b[66 + ib32];
        let db = [
            d * (0.5 + f32::from(sc & 0xF)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let q = le16(b, 2 + 2 * (4 * ib32 + l));
            let grid = IQ2XS_GRID[usize::from(q & 511)];
            let signs = KSIGNS_IQ2XS[usize::from(q >> 9) & 127];
            let o = 32 * ib32 + 8 * l;
            grid8(grid, db[l / 2], signs, &mut y[o..o + 8]);
        }
    }
}

pub(super) fn iq2_s(b: &[u8; 82], y: &mut [f32; 256]) {
    let d = half(b, 0);
    for ib32 in 0..8 {
        let sc = b[74 + ib32];
        let db = [
            d * (0.5 + f32::from(sc & 0xF)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        let qh = usize::from(b[66 + ib32]);
        for l in 0..4 {
            let idx = usize::from(b[2 + 4 * ib32 + l]) | ((qh << (8 - 2 * l)) & 0x300);
            let signs = b[34 + 4 * ib32 + l];
            let o = 32 * ib32 + 8 * l;
            grid8(IQ2S_GRID[idx & 1023], db[l / 2], signs, &mut y[o..o + 8]);
        }
    }
}

pub(super) fn iq3_xxs(b: &[u8; 98], y: &mut [f32; 256]) {
    let d = half(b, 0);
    for ib32 in 0..8 {
        let aux = le32(b, 66 + 4 * ib32);
        let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
        for l in 0..4 {
            let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
            let g1 = IQ3XXS_GRID[usize::from(b[2 + 8 * ib32 + 2 * l])];
            let g2 = IQ3XXS_GRID[usize::from(b[2 + 8 * ib32 + 2 * l + 1])];
            let o = 32 * ib32 + 8 * l;
            grid4x2(g1, g2, db, signs, &mut y[o..o + 8]);
        }
    }
}

pub(super) fn iq3_s(b: &[u8; 110], y: &mut [f32; 256]) {
    let d = half(b, 0);
    for pair in 0..4 {
        let sc = b[106 + pair];
        let db = [
            d * (1 + 2 * i32::from(sc & 0xF)) as f32,
            d * (1 + 2 * i32::from(sc >> 4)) as f32,
        ];
        for (h, db) in db.into_iter().enumerate() {
            let qs = 2 + 16 * pair + 8 * h;
            let signs = 74 + 8 * pair + 4 * h;
            let qh = usize::from(b[66 + 2 * pair + h]);
            for l in 0..4 {
                let i1 = usize::from(b[qs + 2 * l]) | ((qh << (8 - 2 * l)) & 256);
                let i2 = usize::from(b[qs + 2 * l + 1]) | ((qh << (7 - 2 * l)) & 256);
                let o = 64 * pair + 32 * h + 8 * l;
                grid4x2(
                    IQ3S_GRID[i1 & 511],
                    IQ3S_GRID[i2 & 511],
                    db,
                    b[signs + l],
                    &mut y[o..o + 8],
                );
            }
        }
    }
}

fn grid_delta(word: u64, dl: f32, delta: f32, y: &mut [f32]) {
    for (y, g) in y.iter_mut().zip(word.to_le_bytes()) {
        *y = dl * (f32::from(g as i8) + delta);
    }
}

fn delta_of(set: bool) -> f32 {
    if set { -IQ1_DELTA } else { IQ1_DELTA }
}

pub(super) fn iq1_s(b: &[u8; 50], y: &mut [f32; 256]) {
    let d = half(b, 0);
    for ib in 0..8 {
        let qh = le16(b, 34 + 2 * ib);
        let dl = d * (2 * i32::from((qh >> 12) & 7) + 1) as f32;
        let delta = delta_of(qh & 0x8000 != 0);
        for l in 0..4 {
            let idx = usize::from(b[2 + 4 * ib + l]) | (usize::from((qh >> (3 * l)) & 7) << 8);
            let o = 32 * ib + 8 * l;
            grid_delta(IQ1S_GRID[idx & 2047], dl, delta, &mut y[o..o + 8]);
        }
    }
}

pub(super) fn iq1_m(b: &[u8; 56], y: &mut [f32; 256]) {
    let sc = [le16(b, 48), le16(b, 50), le16(b, 52), le16(b, 54)];
    let bits = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    let d = super::Float16::from_bits(bits).to_f32();
    for ib in 0..8 {
        let word = sc[ib / 2];
        let shift = 6 * (ib % 2);
        let dl = [
            d * (2 * i32::from((word >> shift) & 7) + 1) as f32,
            d * (2 * i32::from((word >> (shift + 3)) & 7) + 1) as f32,
        ];
        let qs = 4 * ib;
        let (qh0, qh1) = (usize::from(b[32 + 2 * ib]), usize::from(b[33 + 2 * ib]));
        let idx = [
            usize::from(b[qs]) | ((qh0 << 8) & 0x700),
            usize::from(b[qs + 1]) | ((qh0 << 4) & 0x700),
            usize::from(b[qs + 2]) | ((qh1 << 8) & 0x700),
            usize::from(b[qs + 3]) | ((qh1 << 4) & 0x700),
        ];
        let delta = [
            delta_of(qh0 & 0x08 != 0),
            delta_of(qh0 & 0x80 != 0),
            delta_of(qh1 & 0x08 != 0),
            delta_of(qh1 & 0x80 != 0),
        ];
        for l in 0..4 {
            let o = 32 * ib + 8 * l;
            grid_delta(
                IQ1S_GRID[idx[l] & 2047],
                dl[l / 2],
                delta[l],
                &mut y[o..o + 8],
            );
        }
    }
}

pub(super) fn iq4_nl(b: &[u8; 18], y: &mut [f32; 32]) {
    let d = half(b, 0);
    for j in 0..16 {
        let q = b[2 + j];
        y[j] = d * f32::from(KVALUES_IQ4NL[usize::from(q & 0xF)]);
        y[j + 16] = d * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
    }
}

pub(super) fn iq4_xs(b: &[u8; 136], y: &mut [f32; 256]) {
    let d = half(b, 0);
    let scales_h = le16(b, 2);
    for ib in 0..8 {
        let low = (b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF;
        let ls = i32::from(low) | (i32::from((scales_h >> (2 * ib)) & 3) << 4);
        let dl = d * (ls - 32) as f32;
        for j in 0..16 {
            let q = b[8 + 16 * ib + j];
            y[32 * ib + j] = dl * f32::from(KVALUES_IQ4NL[usize::from(q & 0xF)]);
            y[32 * ib + j + 16] = dl * f32::from(KVALUES_IQ4NL[usize::from(q >> 4)]);
        }
    }
}

fn trit(q: u8, pow: u8) -> i32 {
    let q = q.wrapping_mul(pow);
    ((u16::from(q) * 3) >> 8) as i32
}

pub(super) fn tq1_0(b: &[u8; 54], y: &mut [f32; 256]) {
    const POW3: [u8; 6] = [1, 3, 9, 27, 81, 243];
    let d = half(b, 52);
    let mut o = 0;
    for (start, width) in [(0, 32), (32, 16)] {
        for pow in &POW3[..5] {
            for m in 0..width {
                y[o] = (trit(b[start + m], *pow) - 1) as f32 * d;
                o += 1;
            }
        }
    }
    for pow in &POW3[..4] {
        for j in 0..4 {
            y[o] = (trit(b[48 + j], *pow) - 1) as f32 * d;
            o += 1;
        }
    }
}

pub(super) fn tq2_0(b: &[u8; 66], y: &mut [f32; 256]) {
    let d = half(b, 64);
    let mut o = 0;
    for j in (0..64).step_by(32) {
        for l in 0..4 {
            for m in 0..32 {
                let q = i32::from((b[j + m] >> (2 * l)) & 3);
                y[o] = (q - 1) as f32 * d;
                o += 1;
            }
        }
    }
}
