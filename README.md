# Numina

Backend-agnostic array and dtype library for Rust, with no dependencies.

Numina defines dtypes, strided layouts and the `NdArray` trait that other crates
implement for their own tensors, including device-backed ones. It also has a host
`Array`, a borrowed `ArrayView` for bytes you do not own (such as a memory-mapped GGUF
file), and CPU reference ops.

## Dtypes

- Floats: `F16`, `BF16`, `F32`, `F64`, `F8E4M3FN`, `F8E5M2`
- Integers: `I8` to `I64`, `U8` to `U64`, and `Bool`
- Complex: `Complex32`, `Complex64`, `Complex128`
- GGUF block types: `Q4_0` to `Q8K`, `IQ1S` to `IQ4XS`, `TQ1_0`, `TQ2_0`, `MXFP4`

Dtype ids are stable and safe to serialize.

## Main types

- `DType`, and the `Float16`, `BFloat16`, `Float8E4M3Fn` and `Float8E5M2` value types
- `Shape` and `Layout`: element strides and an offset. `permute`, `slice`,
  `broadcast_to` and `reshape` are views and never copy.
- `NdArray`: dtype, layout, location and optional host bytes
- `Array`: owned, 64-byte aligned host storage shared by its views
- `ArrayView`: the same read API over borrowed bytes
- `NuminaError`: the one error type. Library code does not panic on bad input.

## Example

```rust
use numina::{Array, DType, NdArray, Shape};

fn main() -> numina::Result<()> {
    let a = Array::from_slice(Shape::new(vec![2, 3])?, &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])?;

    let t = a.transpose(0, 1)?;
    assert_eq!(t.shape().dims(), &[3, 2]);
    assert_eq!(t.to_vec::<f32>()?, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    let half = a.to_dtype(DType::F16)?;
    assert_eq!(half.dtype(), DType::F16);
    Ok(())
}
```

## CPU ops

`numina::cpu` has broadcasting elementwise ops, reductions, `matmul`, softmax, sort and
casts over any host `NdArray`. `cpu::quant` dequantizes every GGUF block type and does
quantized dot products. `cpu::slice` has `f32` kernels over plain slices that do not
allocate and sum in a fixed order. `cpu::quant` and the byte casts are stable API, the
other ops are reference code and may change. x86_64 uses AVX2 and FMA, aarch64 uses NEON,
picked at runtime with a scalar fallback. `NUMINA_NO_SIMD=1` forces the scalar path.

## MSRV

Rust 1.88.

## License

Apache-2.0 AND MIT. The crate is Apache-2.0 (`LICENSE`), except
`src/cpu/quant/grids.rs`, which is MIT, from ggml (`LICENSE-ggml`).
