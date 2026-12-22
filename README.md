# Numina

Backend-agnostic array contract for Rust, with no dependencies.

Numina defines dtypes, strided layouts and the `NdArray` trait that other crates
implement for their own tensors, including device-backed ones. It also ships a
host `Array` and a borrowed `ArrayView` for reading bytes you do not own, such as
a memory-mapped GGUF file.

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

## Contents

- `DType`: stable ids, element sizes, and GGUF block types such as `Q4_0` or `Q6K`
  with exact block sizes. Rust types map to dtypes through `Element`.
- `Shape` and `Layout`: element strides plus an offset. `permute`, `slice`,
  `broadcast_to` and `reshape` are views and never copy.
- `NdArray`: dtype, layout, location and optional host bytes. It never requires
  host access.
- `Array`: owned, 64-byte aligned host storage shared by its views.
- `ArrayView`: the same read API over borrowed bytes, with bounds checked up front.
- `Float16`, `BFloat16`, `Float8E4M3Fn`, `Float8E5M2`: 16 and 8 bit float types
  that round to nearest even.

## CPU ops

`numina::cpu` holds reference ops on host arrays. They are best effort and may change
between releases, except `numina::cpu::quant`, which is stable API. Inputs are any `NdArray` with host bytes and any strided layout, outputs
are new contiguous `Array`s.

- Elementwise with NumPy broadcasting: `add`, `sub`, `mul`, `div`, `maximum`,
  `minimum`, `pow`, each with a `_scalar` variant.
- Unary: `neg`, `abs`, `exp`, `log`, `sqrt`, `sin`, `cos`, `tanh`, `sigmoid`,
  `relu`, `gelu` (tanh approximation), `silu`.
- `eq`, `ne`, `lt`, `le`, `gt`, `ge` give bool arrays, `select` is NumPy `where`.
- `sum`, `mean`, `max`, `min`, `prod` over an axis list with `keepdim`, and
  `argmax`, `argmin` over one axis.
- `matmul` with batch broadcasting and NumPy rules for 1-D operands.
- `cast`, `softmax`, `log_softmax`, `sort`, `argsort`.
- `dequantize` turns any GGUF block dtype (Q4_0 to Q8_K, IQ1 to IQ4, TQ1_0, TQ2_0, MXFP4)
  into `f32`, `f16` or `bf16`, and `dequantize_row_into` fills a caller buffer from raw
  block bytes without allocating. Q8_1 decodes as `d * q`. AVX2 covers Q8_0, Q4_0, Q4_K and Q6_K.
- `numina::cpu::slice` works on `&[f32]` with caller buffers and no `Array`: threaded
  `matvec`, `softmax`, `log_softmax`, `rms_norm`, `l2_norm`, `rope`, `silu`, `sigmoid`,
  `softplus`, `top_k` and `argmax_last`. Reductions sum in index order, independent of SIMD
  level and thread count.
- `f16_bytes_to_f32`, `bf16_bytes_to_f32`, `f32_bytes_to_f32` and `u32_bytes_to_u32` decode
  little-endian bytes at any alignment.

`f16`, `bf16` and the 8-bit floats compute in `f32` and round once. Integers wrap.
`f32` uses AVX2 and FMA on x86_64 (F16C for `f16` casts) and NEON on aarch64,
chosen at runtime, with a scalar fallback. Set `NUMINA_NO_SIMD=1` to force the
scalar path.

Every fallible call returns `NuminaError`. Library code does not panic on bad
input.

## License

Apache-2.0

Third party: the quantization grid tables in `src/cpu/quant/grids.rs` come from ggml (MIT, see `LICENSE-ggml`).
