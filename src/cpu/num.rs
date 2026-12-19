use super::elementwise::{BinaryOp, UnaryOp};
use super::matmul::{Blocking, gemm};
use super::simd;
use crate::dtype::{DType, Element};
use crate::error::{NuminaError, Result};

#[derive(Clone, Copy)]
pub(super) enum Side<'a, T> {
    Slice(&'a [T]),
    Splat(T),
}

pub(super) fn map2<T: Copy, U>(
    a: Side<'_, T>,
    b: Side<'_, T>,
    out: &mut [U],
    f: impl Fn(T, T) -> U,
) {
    match (a, b) {
        (Side::Slice(x), Side::Slice(y)) => {
            for ((o, &x), &y) in out.iter_mut().zip(x).zip(y) {
                *o = f(x, y);
            }
        }
        (Side::Slice(x), Side::Splat(y)) => {
            for (o, &x) in out.iter_mut().zip(x) {
                *o = f(x, y);
            }
        }
        (Side::Splat(x), Side::Slice(y)) => {
            for (o, &y) in out.iter_mut().zip(y) {
                *o = f(x, y);
            }
        }
        (Side::Splat(x), Side::Splat(y)) => {
            out.fill_with(|| f(x, y));
        }
    }
}

pub(super) trait Num: Element + PartialOrd {
    const ZERO: Self;
    const ONE: Self;
    const LOWEST: Self;
    const HIGHEST: Self;
    const FLOAT: bool;

    fn binary(op: BinaryOp, a: Self, b: Self) -> Self;
    fn unary(op: UnaryOp, x: Self) -> Self;
    fn is_nan(self) -> bool;
    fn from_f64(x: f64) -> Self;

    fn binary_chunk(op: BinaryOp, a: Side<'_, Self>, b: Side<'_, Self>, out: &mut [Self]) {
        map2(a, b, out, |x, y| Self::binary(op, x, y));
    }

    fn unary_chunk(op: UnaryOp, x: &[Self], out: &mut [Self]) {
        for (o, &x) in out.iter_mut().zip(x) {
            *o = Self::unary(op, x);
        }
    }

    fn gemm(dims: (usize, usize, usize), a: &[Self], b: &[Self], c: &mut [Self]) {
        gemm(dims, a, b, c, &Blocking::scalar());
    }

    fn sum_slice(x: &[Self]) -> Self {
        x.iter()
            .fold(Self::ZERO, |a, &b| Self::binary(BinaryOp::Add, a, b))
    }

    fn prod_slice(x: &[Self]) -> Self {
        x.iter()
            .fold(Self::ONE, |a, &b| Self::binary(BinaryOp::Mul, a, b))
    }

    fn max_slice(x: &[Self]) -> Self {
        let mut best = Self::LOWEST;
        for &v in x {
            if v.is_nan() {
                return v;
            }
            if v > best {
                best = v;
            }
        }
        best
    }

    fn min_slice(x: &[Self]) -> Self {
        let mut best = Self::HIGHEST;
        for &v in x {
            if v.is_nan() {
                return v;
            }
            if v < best {
                best = v;
            }
        }
        best
    }
}

macro_rules! num_int {
    ($($ty:ident, $abs:path;)*) => {
        $(
            impl Num for $ty {
                const ZERO: Self = 0;
                const ONE: Self = 1;
                const LOWEST: Self = $ty::MIN;
                const HIGHEST: Self = $ty::MAX;
                const FLOAT: bool = false;

                fn binary(op: BinaryOp, a: Self, b: Self) -> Self {
                    match op {
                        BinaryOp::Add => a.wrapping_add(b),
                        BinaryOp::Sub => a.wrapping_sub(b),
                        BinaryOp::Mul => a.wrapping_mul(b),
                        BinaryOp::Div => if b == 0 { 0 } else { a.wrapping_div(b) },
                        BinaryOp::Maximum => if a > b { a } else { b },
                        BinaryOp::Minimum => if a < b { a } else { b },
                        BinaryOp::Pow => a.wrapping_pow(u32::try_from(b).unwrap_or(u32::MAX)),
                    }
                }

                fn unary(op: UnaryOp, x: Self) -> Self {
                    match op {
                        UnaryOp::Neg => x.wrapping_neg(),
                        UnaryOp::Abs => $abs(x),
                        UnaryOp::Relu => if x > 0 { x } else { 0 },
                        _ => x,
                    }
                }

                fn is_nan(self) -> bool {
                    false
                }

                fn from_f64(x: f64) -> Self {
                    x as Self
                }
            }
        )*
    };
}

num_int! {
    i8, i8::wrapping_abs;
    i16, i16::wrapping_abs;
    i32, i32::wrapping_abs;
    i64, i64::wrapping_abs;
    u8, std::convert::identity;
    u16, std::convert::identity;
    u32, std::convert::identity;
    u64, std::convert::identity;
}

trait FloatOps: Copy + PartialOrd {
    fn binary(op: BinaryOp, a: Self, b: Self) -> Self;
    fn unary(op: UnaryOp, x: Self) -> Self;
}

macro_rules! float_ops {
    ($($ty:ident),*) => {
        $(
            impl FloatOps for $ty {
                fn binary(op: BinaryOp, a: Self, b: Self) -> Self {
                    match op {
                        BinaryOp::Add => a + b,
                        BinaryOp::Sub => a - b,
                        BinaryOp::Mul => a * b,
                        BinaryOp::Div => a / b,
                        BinaryOp::Maximum => if a.is_nan() || b.is_nan() { $ty::NAN } else if a > b { a } else { b },
                        BinaryOp::Minimum => if a.is_nan() || b.is_nan() { $ty::NAN } else if a < b { a } else { b },
                        BinaryOp::Pow => a.powf(b),
                    }
                }

                fn unary(op: UnaryOp, x: Self) -> Self {
                    match op {
                        UnaryOp::Neg => -x,
                        UnaryOp::Abs => x.abs(),
                        UnaryOp::Exp => x.exp(),
                        UnaryOp::Log => x.ln(),
                        UnaryOp::Sqrt => x.sqrt(),
                        UnaryOp::Sin => x.sin(),
                        UnaryOp::Cos => x.cos(),
                        UnaryOp::Tanh => x.tanh(),
                        UnaryOp::Sigmoid => 1.0 / (1.0 + (-x).exp()),
                        UnaryOp::Relu => if x < 0.0 { 0.0 } else { x },
                        UnaryOp::Gelu => {
                            let k = std::$ty::consts::FRAC_2_SQRT_PI * std::$ty::consts::FRAC_1_SQRT_2;
                            let inner = k * (x + 0.044_715 * x * x * x);
                            0.5 * x * (1.0 + inner.tanh())
                        }
                        UnaryOp::Silu => x / (1.0 + (-x).exp()),
                    }
                }
            }
        )*
    };
}

float_ops!(f32, f64);

impl Num for f32 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const LOWEST: Self = f32::NEG_INFINITY;
    const HIGHEST: Self = f32::INFINITY;
    const FLOAT: bool = true;

    fn binary(op: BinaryOp, a: Self, b: Self) -> Self {
        FloatOps::binary(op, a, b)
    }

    fn unary(op: UnaryOp, x: Self) -> Self {
        FloatOps::unary(op, x)
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }

    fn from_f64(x: f64) -> Self {
        x as Self
    }

    fn gemm(dims: (usize, usize, usize), a: &[Self], b: &[Self], c: &mut [Self]) {
        simd::gemm_f32(dims, a, b, c);
    }

    fn binary_chunk(op: BinaryOp, a: Side<'_, Self>, b: Side<'_, Self>, out: &mut [Self]) {
        if op == BinaryOp::Pow {
            map2(a, b, out, |x, y| FloatOps::binary(op, x, y));
        } else {
            simd::binary_f32(op, a, b, out);
        }
    }

    fn unary_chunk(op: UnaryOp, x: &[Self], out: &mut [Self]) {
        simd::unary_f32(op, x, out);
    }

    fn sum_slice(x: &[Self]) -> Self {
        simd::sum_f32(x)
    }

    fn max_slice(x: &[Self]) -> Self {
        simd::max_f32(x)
    }

    fn min_slice(x: &[Self]) -> Self {
        simd::min_f32(x)
    }
}

impl Num for f64 {
    const ZERO: Self = 0.0;
    const ONE: Self = 1.0;
    const LOWEST: Self = f64::NEG_INFINITY;
    const HIGHEST: Self = f64::INFINITY;
    const FLOAT: bool = true;

    fn binary(op: BinaryOp, a: Self, b: Self) -> Self {
        FloatOps::binary(op, a, b)
    }

    fn unary(op: UnaryOp, x: Self) -> Self {
        FloatOps::unary(op, x)
    }

    fn is_nan(self) -> bool {
        self.is_nan()
    }

    fn from_f64(x: f64) -> Self {
        x
    }

    fn sum_slice(x: &[Self]) -> Self {
        simd::sum_f64(x)
    }
}

pub(super) trait Kernel {
    type Out;

    fn run<T: Num>(self) -> Result<Self::Out>;
}

pub(super) fn dispatch<K: Kernel>(op: &'static str, dtype: DType, kernel: K) -> Result<K::Out> {
    match dtype {
        DType::F32 => kernel.run::<f32>(),
        DType::F64 => kernel.run::<f64>(),
        DType::I8 => kernel.run::<i8>(),
        DType::I16 => kernel.run::<i16>(),
        DType::I32 => kernel.run::<i32>(),
        DType::I64 => kernel.run::<i64>(),
        DType::U8 => kernel.run::<u8>(),
        DType::U16 => kernel.run::<u16>(),
        DType::U32 => kernel.run::<u32>(),
        DType::U64 => kernel.run::<u64>(),
        _ => Err(NuminaError::UnsupportedDType { op, dtype }),
    }
}
