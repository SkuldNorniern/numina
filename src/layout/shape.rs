use crate::error::{NuminaError, Result};

/// Dimensions of an array. Rank 0 and zero-sized dimensions are allowed.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Shape(Vec<usize>);

impl Shape {
    /// Build a shape, checking that the element count fits in `usize`.
    pub fn new(dims: Vec<usize>) -> Result<Self> {
        if !dims.contains(&0) {
            dims.iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .ok_or_else(|| NuminaError::ShapeOverflow { dims: dims.clone() })?;
        }
        Ok(Self(dims))
    }

    /// The rank 0 shape with one element.
    pub fn scalar() -> Self {
        Self(Vec::new())
    }

    /// Dimension extents.
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        if self.0.contains(&0) {
            0
        } else {
            self.0.iter().product()
        }
    }
}

impl TryFrom<Vec<usize>> for Shape {
    type Error = NuminaError;

    fn try_from(dims: Vec<usize>) -> Result<Self> {
        Self::new(dims)
    }
}

impl TryFrom<&[usize]> for Shape {
    type Error = NuminaError;

    fn try_from(dims: &[usize]) -> Result<Self> {
        Self::new(dims.to_vec())
    }
}

impl<const N: usize> TryFrom<[usize; N]> for Shape {
    type Error = NuminaError;

    fn try_from(dims: [usize; N]) -> Result<Self> {
        Self::new(dims.to_vec())
    }
}

/// Shape that results from broadcasting `a` and `b` together.
pub fn broadcast_shapes(a: &Shape, b: &Shape) -> Result<Shape> {
    let rank = a.rank().max(b.rank());
    let mut out = vec![0usize; rank];
    for (i, slot) in out.iter_mut().enumerate() {
        let from_end = rank - i;
        let x = dim_from_end(a.dims(), from_end);
        let y = dim_from_end(b.dims(), from_end);
        *slot = match (x, y) {
            (x, y) if x == y => x,
            (1, y) => y,
            (x, 1) => x,
            _ => {
                return Err(NuminaError::BroadcastMismatch {
                    left: a.0.clone(),
                    right: b.0.clone(),
                });
            }
        };
    }
    Shape::new(out)
}

fn dim_from_end(dims: &[usize], from_end: usize) -> usize {
    dims.len()
        .checked_sub(from_end)
        .map_or(1, |index| dims[index])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape<const N: usize>(dims: [usize; N]) -> Shape {
        Shape::try_from(dims).unwrap()
    }

    #[test]
    fn scalar_and_empty_shapes() {
        assert_eq!(Shape::scalar().numel(), 1);
        assert_eq!(shape([3, 0, 2]).numel(), 0);
    }

    #[test]
    fn numel_overflow_is_an_error() {
        let err = Shape::new(vec![usize::MAX, 2]).unwrap_err();
        assert!(matches!(err, NuminaError::ShapeOverflow { .. }));
        assert!(Shape::new(vec![usize::MAX, 0]).is_ok());
        for dims in [
            vec![usize::MAX, 2, 0],
            vec![0, usize::MAX, 2],
            vec![2, 0, usize::MAX],
        ] {
            assert_eq!(Shape::new(dims).unwrap().numel(), 0);
        }
        assert!(Shape::new(vec![usize::MAX, 2]).is_err());
    }

    #[test]
    fn broadcast_rules() {
        let out = broadcast_shapes(&shape([4, 1, 3]), &shape([5, 1])).unwrap();
        assert_eq!(out.dims(), &[4, 5, 3]);
        let out = broadcast_shapes(&Shape::scalar(), &shape([2, 0])).unwrap();
        assert_eq!(out.dims(), &[2, 0]);
        let err = broadcast_shapes(&shape([2, 3]), &shape([4])).unwrap_err();
        assert!(matches!(err, NuminaError::BroadcastMismatch { .. }));
    }
}
