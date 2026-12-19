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

Every fallible call returns `NuminaError`. Library code does not panic on bad
input.

## License

Apache-2.0
