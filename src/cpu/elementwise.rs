use super::num::{Kernel, Num, Side, dispatch};
use super::work::{Work, finish, load};
use crate::array::{Array, ArrayView, NdArray};
use crate::dtype::DType;
use crate::error::{NuminaError, Result};
use crate::layout::{Shape, broadcast_shapes};
use std::borrow::Cow;

/// Binary elementwise operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BinaryOp {
    /// `a + b`.
    Add,
    /// `a - b`.
    Sub,
    /// `a * b`.
    Mul,
    /// `a / b`. Integer division by zero is an error.
    Div,
    /// Larger value, NaN when either side is NaN.
    Maximum,
    /// Smaller value, NaN when either side is NaN.
    Minimum,
    /// `a` to the power `b`. Integer exponents must not be negative.
    Pow,
}

impl BinaryOp {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Maximum => "maximum",
            Self::Minimum => "minimum",
            Self::Pow => "pow",
        }
    }
}

/// Unary elementwise operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum UnaryOp {
    /// Negation, wrapping for integers.
    Neg,
    /// Absolute value, wrapping for integers.
    Abs,
    /// `e^x`. Floats only.
    Exp,
    /// Natural logarithm. Floats only.
    Log,
    /// Square root. Floats only.
    Sqrt,
    /// Sine. Floats only.
    Sin,
    /// Cosine. Floats only.
    Cos,
    /// Hyperbolic tangent. Floats only.
    Tanh,
    /// `1 / (1 + e^-x)`. Floats only.
    Sigmoid,
    /// `max(x, 0)`, NaN stays NaN.
    Relu,
    /// GELU with the tanh approximation: `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`. Floats only.
    Gelu,
    /// `x * sigmoid(x)`. Floats only.
    Silu,
}

impl UnaryOp {
    fn name(self) -> &'static str {
        match self {
            Self::Neg => "neg",
            Self::Abs => "abs",
            Self::Exp => "exp",
            Self::Log => "log",
            Self::Sqrt => "sqrt",
            Self::Sin => "sin",
            Self::Cos => "cos",
            Self::Tanh => "tanh",
            Self::Sigmoid => "sigmoid",
            Self::Relu => "relu",
            Self::Gelu => "gelu",
            Self::Silu => "silu",
        }
    }

    fn float_only(self) -> bool {
        !matches!(self, Self::Neg | Self::Abs | Self::Relu)
    }
}

pub(super) enum Operand<'a, T: Copy> {
    Full(Cow<'a, [T]>),
    Tile(Cow<'a, [T]>),
    Splat(T),
}

impl<T: Num> Operand<'_, T> {
    pub(super) fn any(&self, f: impl Fn(T) -> bool) -> bool {
        match self {
            Self::Full(v) | Self::Tile(v) => v.iter().any(|&x| f(x)),
            Self::Splat(x) => f(*x),
        }
    }
}

pub(super) fn operand<'a, T: Num>(view: &ArrayView<'a>, out: &Shape) -> Result<Operand<'a, T>> {
    let dims = view.shape().dims();
    if view.numel() == 1 {
        return Ok(Operand::Splat(view.get::<T>(&vec![0; dims.len()])?));
    }
    if dims == out.dims() {
        return Ok(Operand::Full(load(view)?));
    }
    let skip = dims.iter().take_while(|&&d| d == 1).count();
    let trimmed = &dims[skip..];
    if out.dims().ends_with(trimmed) {
        return Ok(Operand::Tile(load(view)?));
    }
    Ok(Operand::Full(load(&view.broadcast_to(out)?)?))
}

fn side<'a, T: Num>(op: &'a Operand<'_, T>, start: usize, chunk: usize) -> Side<'a, T> {
    match op {
        Operand::Full(v) => Side::Slice(&v[start..start + chunk]),
        Operand::Tile(v) => {
            let at = start % v.len();
            Side::Slice(&v[at..at + chunk])
        }
        Operand::Splat(x) => Side::Splat(*x),
    }
}

pub(super) fn zip<T: Num, U>(
    a: &Operand<'_, T>,
    b: &Operand<'_, T>,
    out: &mut [U],
    mut f: impl FnMut(Side<'_, T>, Side<'_, T>, &mut [U]),
) {
    let mut chunk = out.len();
    for op in [a, b] {
        if let Operand::Tile(t) = op {
            chunk = chunk.min(t.len());
        }
    }
    if chunk == 0 {
        return;
    }
    for (i, o) in out.chunks_exact_mut(chunk).enumerate() {
        f(side(a, i * chunk, chunk), side(b, i * chunk, chunk), o);
    }
}

fn check_operands<T: Num>(op: BinaryOp, b: &Operand<'_, T>) -> Result<()> {
    let bad = match op {
        BinaryOp::Div => !T::FLOAT && b.any(|x| x == T::ZERO),
        BinaryOp::Pow => !T::FLOAT && b.any(|x| x < T::ZERO),
        _ => false,
    };
    if bad {
        return Err(NuminaError::InvalidOperand { op: op.name() });
    }
    Ok(())
}

struct Binary<'a> {
    op: BinaryOp,
    a: ArrayView<'a>,
    b: ArrayView<'a>,
}

impl Kernel for Binary<'_> {
    type Out = Array;

    fn run<T: Num>(self) -> Result<Array> {
        let shape = broadcast_shapes(self.a.shape(), self.b.shape())?;
        let mut out = Array::zeros(T::DTYPE, shape.clone())?;
        if shape.numel() == 0 {
            return Ok(out);
        }
        let a = operand::<T>(&self.a, &shape)?;
        let b = operand::<T>(&self.b, &shape)?;
        check_operands(self.op, &b)?;
        let op = self.op;
        zip(&a, &b, out.as_mut_slice::<T>()?, |x, y, o| {
            T::binary_chunk(op, x, y, o);
        });
        Ok(out)
    }
}

struct BinaryScalar<'a> {
    op: BinaryOp,
    a: ArrayView<'a>,
    s: f64,
}

impl Kernel for BinaryScalar<'_> {
    type Out = Array;

    fn run<T: Num>(self) -> Result<Array> {
        let shape = self.a.shape().clone();
        let mut out = Array::zeros(T::DTYPE, shape.clone())?;
        if shape.numel() == 0 {
            return Ok(out);
        }
        let a = operand::<T>(&self.a, &shape)?;
        let b = Operand::Splat(T::from_f64(self.s));
        check_operands(self.op, &b)?;
        let op = self.op;
        zip(&a, &b, out.as_mut_slice::<T>()?, |x, y, o| {
            T::binary_chunk(op, x, y, o);
        });
        Ok(out)
    }
}

struct Unary<'a> {
    op: UnaryOp,
    a: ArrayView<'a>,
}

impl Kernel for Unary<'_> {
    type Out = Array;

    fn run<T: Num>(self) -> Result<Array> {
        let mut out = Array::zeros(T::DTYPE, self.a.shape().clone())?;
        let x = load::<T>(&self.a)?;
        T::unary_chunk(self.op, &x, out.as_mut_slice::<T>()?);
        Ok(out)
    }
}

/// Elementwise `op` over `a` and `b` with NumPy broadcasting. Both dtypes must match.
pub fn binary(
    op: BinaryOp,
    a: &(impl NdArray + ?Sized),
    b: &(impl NdArray + ?Sized),
) -> Result<Array> {
    let dtype = same_dtype(a, b)?;
    let (wa, wb) = (Work::new(op.name(), a)?, Work::new(op.name(), b)?);
    let kernel = Binary {
        op,
        a: wa.view()?,
        b: wb.view()?,
    };
    finish(dispatch(op.name(), promoted(dtype), kernel)?, dtype)
}

fn check_scalar(dtype: DType, s: f64) -> Result<()> {
    let bits = match dtype {
        DType::I8 | DType::U8 => 8,
        DType::I16 | DType::U16 => 16,
        DType::I32 | DType::U32 => 32,
        DType::I64 | DType::U64 => 64,
        _ => return Ok(()),
    };
    let signed = matches!(dtype, DType::I8 | DType::I16 | DType::I32 | DType::I64);
    let (low, high) = if signed {
        let half = 2f64.powi(bits - 1);
        (-half, half)
    } else {
        (0.0, 2f64.powi(bits))
    };
    if s.is_finite() && s.fract() == 0.0 && s >= low && s < high {
        Ok(())
    } else {
        Err(NuminaError::ScalarOutOfRange { dtype })
    }
}

/// Elementwise `op` over `a` and the scalar `s`, converted to the dtype of `a`. Integer arrays
/// need an integral `s` inside their range.
pub fn binary_scalar(op: BinaryOp, a: &(impl NdArray + ?Sized), s: f64) -> Result<Array> {
    let dtype = a.dtype();
    check_scalar(dtype, s)?;
    let wa = Work::new(op.name(), a)?;
    let kernel = BinaryScalar {
        op,
        a: wa.view()?,
        s,
    };
    finish(dispatch(op.name(), promoted(dtype), kernel)?, dtype)
}

/// Elementwise `op` over `a`. Integer arrays only support `Neg`, `Abs` and `Relu`.
pub fn unary(op: UnaryOp, a: &(impl NdArray + ?Sized)) -> Result<Array> {
    let dtype = a.dtype();
    let work = Work::new(op.name(), a)?;
    let view = work.view()?;
    if op.float_only() && !matches!(view.dtype(), DType::F32 | DType::F64) {
        return Err(NuminaError::UnsupportedDType {
            op: op.name(),
            dtype,
        });
    }
    let out = dispatch(op.name(), view.dtype(), Unary { op, a: view })?;
    finish(out, dtype)
}

fn same_dtype(a: &(impl NdArray + ?Sized), b: &(impl NdArray + ?Sized)) -> Result<DType> {
    if a.dtype() != b.dtype() {
        return Err(NuminaError::DTypeMismatch {
            expected: a.dtype(),
            got: b.dtype(),
        });
    }
    Ok(a.dtype())
}

fn promoted(dtype: DType) -> DType {
    if super::work::is_promoted(dtype) {
        DType::F32
    } else {
        dtype
    }
}

macro_rules! binary_fns {
    ($($name:ident, $scalar:ident, $op:ident;)*) => {
        $(
            /// Elementwise op with broadcasting, see [`binary`].
            pub fn $name(a: &(impl NdArray + ?Sized), b: &(impl NdArray + ?Sized)) -> Result<Array> {
                binary(BinaryOp::$op, a, b)
            }

            /// Elementwise op with a scalar, see [`binary_scalar`].
            pub fn $scalar(a: &(impl NdArray + ?Sized), s: f64) -> Result<Array> {
                binary_scalar(BinaryOp::$op, a, s)
            }
        )*
    };
}

binary_fns! {
    add, add_scalar, Add;
    sub, sub_scalar, Sub;
    mul, mul_scalar, Mul;
    div, div_scalar, Div;
    maximum, maximum_scalar, Maximum;
    minimum, minimum_scalar, Minimum;
    pow, pow_scalar, Pow;
}

macro_rules! unary_fns {
    ($($name:ident, $op:ident;)*) => {
        $(
            /// Elementwise op, see [`unary`].
            pub fn $name(a: &(impl NdArray + ?Sized)) -> Result<Array> {
                unary(UnaryOp::$op, a)
            }
        )*
    };
}

unary_fns! {
    neg, Neg;
    abs, Abs;
    exp, Exp;
    log, Log;
    sqrt, Sqrt;
    sin, Sin;
    cos, Cos;
    tanh, Tanh;
    sigmoid, Sigmoid;
    relu, Relu;
    gelu, Gelu;
    silu, Silu;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape<const N: usize>(dims: [usize; N]) -> Shape {
        Shape::try_from(dims).unwrap()
    }

    fn f32s<const N: usize>(dims: [usize; N], data: &[f32]) -> Array {
        Array::from_slice(shape(dims), data).unwrap()
    }

    fn naive(a: &Array, b: &Array, f: impl Fn(f32, f32) -> f32) -> Vec<f32> {
        let out = broadcast_shapes(a.shape(), b.shape()).unwrap();
        let a = a.broadcast_to(&out).unwrap().to_vec::<f32>().unwrap();
        let b = b.broadcast_to(&out).unwrap().to_vec::<f32>().unwrap();
        a.iter().zip(&b).map(|(&x, &y)| f(x, y)).collect()
    }

    #[test]
    fn broadcasting_shapes_match_naive() {
        let cases: [(&[usize], &[usize]); 7] = [
            (&[2, 3], &[2, 3]),
            (&[2, 3], &[3]),
            (&[2, 3], &[1]),
            (&[2, 1], &[1, 3]),
            (&[4, 1, 3], &[5, 1]),
            (&[], &[2, 2]),
            (&[3, 1, 2], &[2]),
        ];
        for (sa, sb) in cases {
            let na = sa.iter().product::<usize>();
            let nb = sb.iter().product::<usize>();
            let da: Vec<f32> = (0..na).map(|i| i as f32 + 1.0).collect();
            let db: Vec<f32> = (0..nb).map(|i| 0.5 * i as f32 - 1.0).collect();
            let a = Array::from_vec(Shape::new(sa.to_vec()).unwrap(), da).unwrap();
            let b = Array::from_vec(Shape::new(sb.to_vec()).unwrap(), db).unwrap();
            let got = add(&a, &b).unwrap();
            assert_eq!(got.to_vec::<f32>().unwrap(), naive(&a, &b, |x, y| x + y));
            let got = sub(&b, &a).unwrap();
            assert_eq!(got.to_vec::<f32>().unwrap(), naive(&b, &a, |x, y| x - y));
            let got = maximum(&a, &b).unwrap();
            assert_eq!(got.to_vec::<f32>().unwrap(), naive(&a, &b, f32::max));
        }
        let err = add(&f32s([2], &[1.0, 2.0]), &f32s([3], &[1.0; 3])).unwrap_err();
        assert!(matches!(err, NuminaError::BroadcastMismatch { .. }));
    }

    #[test]
    fn long_rows_with_bias_and_scalars() {
        let data: Vec<f32> = (0..5 * 203)
            .map(|i| ((i * 37) % 101) as f32 / 10.0 - 5.0)
            .collect();
        let a = Array::from_vec(shape([5, 203]), data).unwrap();
        let bias =
            Array::from_vec(shape([203]), (0..203).map(|i| i as f32 * 0.25).collect()).unwrap();
        for (op, f) in [
            (BinaryOp::Add, (|x, y| x + y) as fn(f32, f32) -> f32),
            (BinaryOp::Sub, |x, y| x - y),
            (BinaryOp::Mul, |x, y| x * y),
            (BinaryOp::Div, |x, y| x / y),
            (BinaryOp::Minimum, f32::min),
        ] {
            let got = binary(op, &a, &bias).unwrap().to_vec::<f32>().unwrap();
            assert_eq!(got, naive(&a, &bias, f), "{op:?}");
            let got = binary_scalar(op, &a, 1.5).unwrap().to_vec::<f32>().unwrap();
            let want: Vec<f32> = a
                .to_vec::<f32>()
                .unwrap()
                .iter()
                .map(|&x| f(x, 1.5))
                .collect();
            assert_eq!(got, want, "{op:?} scalar");
        }
        let r = relu(&a).unwrap().to_vec::<f32>().unwrap();
        let want: Vec<f32> = a
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .map(|&x| x.max(0.0))
            .collect();
        assert_eq!(r, want);
    }

    #[test]
    fn strided_inputs_and_empty_shapes() {
        let a = f32s([2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let t = a.transpose(0, 1).unwrap();
        let s = mul(&t, &t).unwrap();
        assert_eq!(
            s.to_vec::<f32>().unwrap(),
            [1.0, 16.0, 4.0, 25.0, 9.0, 36.0]
        );
        let e = f32s([0, 3], &[]);
        assert_eq!(
            add(&e, &f32s([3], &[1.0; 3])).unwrap().shape().dims(),
            &[0, 3]
        );
    }

    #[test]
    fn integers_wrap_and_reject_bad_operands() {
        let a = Array::from_slice(shape([3]), &[i32::MAX, 7, -8]).unwrap();
        let one = Array::from_slice(shape([1]), &[1i32]).unwrap();
        assert_eq!(
            add(&a, &one).unwrap().to_vec::<i32>().unwrap(),
            [i32::MIN, 8, -7]
        );
        let zero = Array::from_slice(shape([1]), &[0i32]).unwrap();
        assert!(matches!(
            div(&a, &zero),
            Err(NuminaError::InvalidOperand { .. })
        ));
        let neg = Array::from_slice(shape([1]), &[-1i32]).unwrap();
        assert!(pow(&a, &neg).is_err());
        assert_eq!(
            pow_scalar(&a, 2.0).unwrap().to_vec::<i32>().unwrap(),
            [1, 49, 64]
        );
        assert!(matches!(exp(&a), Err(NuminaError::UnsupportedDType { .. })));
        assert_eq!(relu(&a).unwrap().to_vec::<i32>().unwrap(), [i32::MAX, 7, 0]);
    }

    #[test]
    fn integer_scalars_must_fit() {
        let a = Array::from_slice(shape([2]), &[1i8, -2]).unwrap();
        let bad = [1.5, 128.0, -129.0, f64::NAN, f64::INFINITY, 1e30];
        for s in bad {
            assert!(
                matches!(
                    add_scalar(&a, s),
                    Err(NuminaError::ScalarOutOfRange { dtype: DType::I8 })
                ),
                "{s}"
            );
        }
        let ok = add_scalar(&a, 127.0).unwrap().to_vec::<i8>().unwrap();
        assert_eq!(ok, [-128, 125]);
        assert!(add_scalar(&a, -128.0).is_ok());
        let u = Array::from_slice(shape([1]), &[1u8]).unwrap();
        assert!(add_scalar(&u, -1.0).is_err());
        assert!(add_scalar(&u, 255.0).is_ok());
        assert!(add_scalar(&u, 256.0).is_err());
        let w = Array::from_slice(shape([1]), &[1u64]).unwrap();
        assert!(add_scalar(&w, 2f64.powi(64)).is_err());
        assert!(add_scalar(&w, 2f64.powi(63)).is_ok());
        let i = Array::from_slice(shape([1]), &[1i64]).unwrap();
        assert!(add_scalar(&i, -(2f64.powi(63))).is_ok());
        assert!(add_scalar(&i, 2f64.powi(63)).is_err());
        assert!(add_scalar(&f32s([1], &[1.0]), 1.5).is_ok());
    }

    #[test]
    fn float_special_values() {
        let a = f32s([4], &[f32::NAN, 1.0, -0.0, 2.0]);
        let b = f32s([4], &[1.0, f32::NAN, 0.0, 3.0]);
        let m = maximum(&a, &b).unwrap().to_vec::<f32>().unwrap();
        assert!(m[0].is_nan() && m[1].is_nan());
        assert_eq!(&m[2..], [0.0, 3.0]);
        let r = relu(&a).unwrap().to_vec::<f32>().unwrap();
        assert!(r[0].is_nan());
        let g = gelu(&f32s([3], &[0.0, 1.0, -1.0]))
            .unwrap()
            .to_vec::<f32>()
            .unwrap();
        assert!((g[1] - 0.841_192).abs() < 1e-5 && (g[2] + 0.158_808).abs() < 1e-5);
        let s = silu(&f32s([1], &[1.0])).unwrap().to_vec::<f32>().unwrap();
        assert!((s[0] - 0.731_058_6).abs() < 1e-6);
    }

    #[test]
    fn half_types_round_once() {
        let a = f32s([3], &[1.0, 2.0, 3.0]).to_dtype(DType::F16).unwrap();
        let b = f32s([1], &[0.1]).to_dtype(DType::F16).unwrap();
        let c = add(&a, &b).unwrap();
        assert_eq!(c.dtype(), DType::F16);
        let want = f32s([3], &[1.1, 2.1, 3.1]).to_dtype(DType::F16).unwrap();
        assert_eq!(c.host_bytes(), want.host_bytes());
        let mixed = add(&a, &f32s([1], &[1.0]));
        assert!(matches!(mixed, Err(NuminaError::DTypeMismatch { .. })));
    }
}
