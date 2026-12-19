use super::read::gather;
use crate::dtype::{
    BFloat16, DType, DTypeKind, Float8E4M3Fn, Float8E5M2, Float16, f64_to_f32_odd, int_to_f32_odd,
};
use crate::error::{NuminaError, Result};
use crate::layout::Layout;
use crate::storage::AlignedBytes;

#[derive(Clone, Copy)]
enum Num {
    Int(i128),
    Float(f64),
}

fn supported(dtype: DType) -> bool {
    matches!(
        dtype.kind(),
        DTypeKind::Float | DTypeKind::Int | DTypeKind::UInt | DTypeKind::Bool
    )
}

fn head<const N: usize>(chunk: &[u8]) -> [u8; N] {
    let mut out = [0u8; N];
    for (o, b) in out.iter_mut().zip(chunk) {
        *o = *b;
    }
    out
}

fn decode(dtype: DType, c: &[u8]) -> Num {
    match dtype {
        DType::F16 => Num::Float(f64::from(
            Float16::from_bits(u16::from_le_bytes(head(c))).to_f32(),
        )),
        DType::BF16 => Num::Float(f64::from(
            BFloat16::from_bits(u16::from_le_bytes(head(c))).to_f32(),
        )),
        DType::F8E4M3FN => Num::Float(f64::from(Float8E4M3Fn::from_bits(head::<1>(c)[0]).to_f32())),
        DType::F8E5M2 => Num::Float(f64::from(Float8E5M2::from_bits(head::<1>(c)[0]).to_f32())),
        DType::F32 => Num::Float(f64::from(f32::from_le_bytes(head(c)))),
        DType::F64 => Num::Float(f64::from_le_bytes(head(c))),
        DType::I8 => Num::Int(i8::from_le_bytes(head(c)).into()),
        DType::I16 => Num::Int(i16::from_le_bytes(head(c)).into()),
        DType::I32 => Num::Int(i32::from_le_bytes(head(c)).into()),
        DType::I64 => Num::Int(i64::from_le_bytes(head(c)).into()),
        DType::U16 => Num::Int(u16::from_le_bytes(head(c)).into()),
        DType::U32 => Num::Int(u32::from_le_bytes(head(c)).into()),
        DType::U64 => Num::Int(u64::from_le_bytes(head(c)).into()),
        _ => Num::Int(head::<1>(c)[0].into()),
    }
}

fn int_range(dtype: DType) -> (i128, i128) {
    match dtype {
        DType::I8 => (i8::MIN.into(), i8::MAX.into()),
        DType::I16 => (i16::MIN.into(), i16::MAX.into()),
        DType::I32 => (i32::MIN.into(), i32::MAX.into()),
        DType::I64 => (i64::MIN.into(), i64::MAX.into()),
        DType::U8 => (0, u8::MAX.into()),
        DType::U16 => (0, u16::MAX.into()),
        DType::U32 => (0, u32::MAX.into()),
        _ => (0, u64::MAX.into()),
    }
}

fn store(out: &mut [u8], bytes: &[u8]) {
    for (o, b) in out.iter_mut().zip(bytes) {
        *o = *b;
    }
}

fn encode(dtype: DType, n: Num, out: &mut [u8]) {
    let odd = || match n {
        Num::Float(f) => f64_to_f32_odd(f),
        Num::Int(i) => int_to_f32_odd(i),
    };
    match dtype {
        DType::F32 => store(
            out,
            &match n {
                Num::Float(f) => f as f32,
                Num::Int(i) => i as f32,
            }
            .to_le_bytes(),
        ),
        DType::F64 => store(
            out,
            &match n {
                Num::Float(f) => f,
                Num::Int(i) => i as f64,
            }
            .to_le_bytes(),
        ),
        DType::F16 => store(out, &Float16::from_f32(odd()).to_bits().to_le_bytes()),
        DType::BF16 => store(out, &BFloat16::from_f32(odd()).to_bits().to_le_bytes()),
        DType::F8E4M3FN => store(out, &[Float8E4M3Fn::from_f32(odd()).to_bits()]),
        DType::F8E5M2 => store(out, &[Float8E5M2::from_f32(odd()).to_bits()]),
        DType::Bool => store(
            out,
            &[match n {
                Num::Float(f) => f != 0.0,
                Num::Int(i) => i != 0,
            } as u8],
        ),
        _ => {
            let wide = match n {
                Num::Int(i) => i,
                Num::Float(f) => f as i128,
            };
            let (low, high) = int_range(dtype);
            store(out, &(wide.clamp(low, high) as u64).to_le_bytes());
        }
    }
}

pub(super) fn convert(
    src: DType,
    layout: &Layout,
    bytes: &[u8],
    dst: DType,
) -> Result<AlignedBytes> {
    let gathered = gather(src, layout, bytes)?;
    if src == dst {
        return Ok(gathered);
    }
    for dtype in [src, dst] {
        if !supported(dtype) {
            return Err(NuminaError::UnsupportedDType {
                op: "to_dtype",
                dtype,
            });
        }
    }
    let mut out = AlignedBytes::zeroed(dst.byte_len(layout.numel())?)?;
    let from = src.block_bytes();
    let to = dst.block_bytes();
    for (d, s) in out
        .as_mut_slice()
        .chunks_exact_mut(to)
        .zip(gathered.as_slice().chunks_exact(from))
    {
        encode(dst, decode(src, s), d);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::{Array, NdArray};
    use crate::layout::Shape;

    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn one<T: crate::dtype::Element>(v: T) -> Array {
        Array::from_slice(Shape::new(vec![1]).unwrap(), &[v]).unwrap()
    }

    fn halves(bf: bool) -> Vec<(f64, u16)> {
        let limit = if bf { 0x7f80 } else { 0x7c00 };
        (0..=limit)
            .map(|b| {
                let v = if bf {
                    BFloat16::from_bits(b).to_f32()
                } else {
                    Float16::from_bits(b).to_f32()
                };
                let v = if b == limit {
                    if bf { 2f64.powi(128) } else { 65536.0 }
                } else {
                    f64::from(v)
                };
                (v, b)
            })
            .collect()
    }

    fn nearest(vals: &[(f64, u16)], x: f64) -> u16 {
        let at = vals.partition_point(|v| v.0 < x.abs());
        let sign = if x.is_sign_negative() { 0x8000 } else { 0 };
        let bits = match vals.get(at) {
            Some(&(hi, hb)) if hi == x.abs() => hb,
            Some(&(hi, hb)) => {
                let (lo, lb) = vals[at - 1];
                let (down, up) = (x.abs() - lo, hi - x.abs());
                if down < up || (down == up && lb % 2 == 0) {
                    lb
                } else {
                    hb
                }
            }
            None => vals[vals.len() - 1].1,
        };
        bits | sign
    }

    fn encoded(dtype: DType, x: f64) -> u16 {
        let out = one(x).to_dtype(dtype).unwrap();
        let bytes = out.host_bytes().unwrap();
        u16::from_le_bytes([bytes[0], bytes[1]])
    }

    #[test]
    fn f64_narrows_with_single_rounding() {
        let x = 1.0f64 + 2f64.powi(-11) + 2f64.powi(-40);
        assert_eq!(encoded(DType::F16, x), 0x3c01);
        assert_eq!(encoded(DType::F16, 65519.99999999999), 0x7bff);
        assert_eq!(encoded(DType::F16, 65520.0), 0x7c00);
        let v = (1i32 << 24) + (1 << 16) + 1;
        let b = one(v).to_dtype(DType::BF16).unwrap();
        let wide = b.to_dtype(DType::F32).unwrap().to_vec::<f32>().unwrap();
        assert_eq!(wide[0], ((1u32 << 24) + (1 << 17)) as f32);
        for bf in [false, true] {
            let vals = halves(bf);
            let dtype = if bf { DType::BF16 } else { DType::F16 };
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
            for i in 0..200_000 {
                let r = rng.next();
                let x = if i % 2 == 0 {
                    let k = (r % (vals.len() as u64 - 2)) as usize;
                    let mid = (vals[k].0 + vals[k + 1].0) / 2.0;
                    let mut x = mid;
                    for _ in 0..(r >> 32) % 3 {
                        x = if r & (1 << 40) == 0 {
                            x.next_up()
                        } else {
                            x.next_down()
                        };
                    }
                    x
                } else {
                    let exp = (r % 40) as i32 - 24;
                    (1.0 + (r >> 12) as f64 / (1u64 << 52) as f64) * 2f64.powi(exp)
                };
                let x = if r & 1 == 0 { x } else { -x };
                assert_eq!(encoded(dtype, x), nearest(&vals, x), "{x:e} {dtype}");
            }
        }
    }

    #[test]
    fn wide_integers_narrow_with_single_rounding() {
        let vals = halves(true);
        let mut rng = Rng(0x1234_5678_9abc_def1);
        for _ in 0..100_000 {
            let r = rng.next();
            let v = (r >> (r % 50)) | (1 << 10);
            let at = vals.partition_point(|p| (p.0 as u128) < u128::from(v));
            let (lo, exact) = (vals[at - 1], vals[at]);
            let (down, up) = (
                u128::from(v) - lo.0 as u128,
                exact.0 as u128 - u128::from(v),
            );
            let expect = if down < up || (down == up && lo.1 % 2 == 0) {
                lo.1
            } else {
                exact.1
            };
            let out = one(v).to_dtype(DType::BF16).unwrap();
            let bytes = out.host_bytes().unwrap();
            assert_eq!(u16::from_le_bytes([bytes[0], bytes[1]]), expect, "{v}");
        }
    }
}
