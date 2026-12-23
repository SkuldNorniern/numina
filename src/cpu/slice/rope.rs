use crate::error::{NuminaError, Result};

/// Which elements of a head form a rotated pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RopeLayout {
    /// Pair `i` is `(x[i], x[i + dims / 2])`, the NeoX and Qwen layout.
    HalfSplit,
    /// Pair `i` is `(x[2 * i], x[2 * i + 1])`, the original GPT-J and LLaMA layout.
    Interleaved,
}

/// Rotary position embedding of one head in place, over its first `dims` elements.
///
/// Pair `i` for `i < dims / 2` turns by `theta = pos as f32 * base.powf(-2.0 * i as f32 /
/// dims as f32)`, every step rounded in `f32`, with `(sin, cos) = theta.sin_cos()`; then
/// `(a, b)` becomes `(a * cos - b * sin, a * sin + b * cos)`. Elements from `dims` on are left
/// alone, which covers partial rotary. `dims` must be even and at most `x.len()`, otherwise
/// [`NuminaError::InvalidOperand`]. Call once per head.
pub fn rope(x: &mut [f32], dims: usize, pos: usize, base: f32, layout: RopeLayout) -> Result<()> {
    if !dims.is_multiple_of(2) || dims > x.len() {
        return Err(NuminaError::InvalidOperand { op: "rope" });
    }
    let half = dims / 2;
    for i in 0..half {
        let theta = pos as f32 * base.powf(-2.0 * i as f32 / dims as f32);
        let (sin, cos) = theta.sin_cos();
        let (p, q) = match layout {
            RopeLayout::HalfSplit => (i, i + half),
            RopeLayout::Interleaved => (2 * i, 2 * i + 1),
        };
        let (a, b) = (x[p], x[q]);
        x[p] = a * cos - b * sin;
        x[q] = a * sin + b * cos;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_f64_reference() {
        let x: Vec<f32> = (0..20).map(|i| (i as f32 - 7.5) * 0.3).collect();
        let (dims, pos, base) = (16, 37, 10000.0f32);
        for layout in [RopeLayout::HalfSplit, RopeLayout::Interleaved] {
            let mut got = x.clone();
            rope(&mut got, dims, pos, base, layout).unwrap();
            assert_eq!(got[dims..], x[dims..]);
            for i in 0..dims / 2 {
                let (p, q) = match layout {
                    RopeLayout::HalfSplit => (i, i + dims / 2),
                    RopeLayout::Interleaved => (2 * i, 2 * i + 1),
                };
                let theta = pos as f64 * f64::from(base).powf(-2.0 * i as f64 / dims as f64);
                let (a, b) = (f64::from(x[p]), f64::from(x[q]));
                assert!((f64::from(got[p]) - (a * theta.cos() - b * theta.sin())).abs() < 1e-4);
                assert!((f64::from(got[q]) - (a * theta.sin() + b * theta.cos())).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn rejects_odd_or_long_dims() {
        let mut x = [0.0f32; 8];
        let err = Err(NuminaError::InvalidOperand { op: "rope" });
        assert_eq!(rope(&mut x, 7, 1, 1e4, RopeLayout::HalfSplit), err);
        assert_eq!(rope(&mut x, 10, 1, 1e4, RopeLayout::Interleaved), err);
    }
}
