use crate::dtype::{DType, Element};
use crate::error::{NuminaError, Result};
use std::mem::{align_of, size_of};

fn check_bits<T: Element>(bytes: &[u8]) -> Result<()> {
    if T::DTYPE == DType::Bool && bytes.iter().any(|&b| b > 1) {
        return Err(NuminaError::InvalidBitPattern { dtype: DType::Bool });
    }
    Ok(())
}

pub(super) fn cast_slice<T: Element>(bytes: &[u8]) -> Result<&[T]> {
    check_bits::<T>(bytes)?;
    if !bytes.len().is_multiple_of(size_of::<T>()) {
        return Err(NuminaError::ByteLength {
            expected: bytes.len() - bytes.len() % size_of::<T>(),
            got: bytes.len(),
        });
    }
    if !(bytes.as_ptr() as usize).is_multiple_of(align_of::<T>()) {
        return Err(NuminaError::Misaligned {
            align: align_of::<T>(),
        });
    }
    // SAFETY: length is a multiple of `size_of::<T>()`, the pointer is aligned for `T`, and the
    // `Element` contract makes every checked byte pattern a valid `T`.
    Ok(unsafe {
        std::slice::from_raw_parts(bytes.as_ptr().cast::<T>(), bytes.len() / size_of::<T>())
    })
}

pub(super) fn cast_slice_mut<T: Element>(bytes: &mut [u8]) -> Result<&mut [T]> {
    cast_slice::<T>(bytes)?;
    // SAFETY: `cast_slice` just verified length, alignment and validity for the same bytes.
    Ok(unsafe {
        std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<T>(), bytes.len() / size_of::<T>())
    })
}

pub(super) fn read_element<T: Element>(bytes: &[u8]) -> Result<T> {
    check_bits::<T>(bytes)?;
    if bytes.len() != size_of::<T>() {
        return Err(NuminaError::ByteLength {
            expected: size_of::<T>(),
            got: bytes.len(),
        });
    }
    // SAFETY: exactly `size_of::<T>()` readable bytes, any checked pattern is a valid `T`, and
    // the read makes no alignment assumption.
    Ok(unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast::<T>()) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_bad_casts() {
        let bytes = [0u8; 8];
        assert!(matches!(
            cast_slice::<u32>(&bytes[..7]),
            Err(NuminaError::ByteLength { .. })
        ));
        assert!(matches!(
            cast_slice::<bool>(&[0, 1, 2]),
            Err(NuminaError::InvalidBitPattern { .. })
        ));
        assert_eq!(read_element::<u16>(&[1, 2]).unwrap(), 0x0201);
    }
}
