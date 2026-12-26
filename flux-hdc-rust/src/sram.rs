//! 64-byte aligned SRAM records for embedded storage.

use core::mem::{align_of, size_of};
use thiserror::Error;

/// Error type for SRAM record operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SramError {
    /// Byte slice has invalid length for the record type.
    #[error("invalid length: expected {0}, got {1}")]
    InvalidLength(usize, usize),
    /// Byte slice is not 64-byte aligned.
    #[error("byte slice is not 64-byte aligned")]
    Misaligned,
}

/// Payload types that can be stored inside an [`SramRecord`].
///
/// Implementors describe their byte representation explicitly, so serializing
/// and deserializing a record never requires `unsafe` code.
pub trait SramPayload: Copy {
    /// Number of bytes in the payload's byte representation.
    const BYTE_LEN: usize;

    /// Write the native-endian byte representation of the payload into `out`.
    ///
    /// `out` must be exactly [`SramPayload::BYTE_LEN`] bytes long.
    fn write_bytes(&self, out: &mut [u8]);

    /// Rebuild the payload from a native-endian byte slice.
    ///
    /// Returns `None` when `bytes` does not have exactly
    /// [`SramPayload::BYTE_LEN`] bytes.
    fn from_bytes(bytes: &[u8]) -> Option<Self>;
}

impl SramPayload for u8 {
    const BYTE_LEN: usize = 1;

    #[inline]
    fn write_bytes(&self, out: &mut [u8]) {
        out[0] = *self;
    }

    #[inline]
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        match bytes {
            [b] => Some(*b),
            _ => None,
        }
    }
}

impl SramPayload for u32 {
    const BYTE_LEN: usize = 4;

    #[inline]
    fn write_bytes(&self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_ne_bytes());
    }

    #[inline]
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTE_LEN {
            return None;
        }
        Some(u32::from_ne_bytes(bytes.try_into().ok()?))
    }
}

impl SramPayload for u64 {
    const BYTE_LEN: usize = 8;

    #[inline]
    fn write_bytes(&self, out: &mut [u8]) {
        out.copy_from_slice(&self.to_ne_bytes());
    }

    #[inline]
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTE_LEN {
            return None;
        }
        Some(u64::from_ne_bytes(bytes.try_into().ok()?))
    }
}

impl SramPayload for [u64; 16] {
    const BYTE_LEN: usize = 128;

    #[inline]
    fn write_bytes(&self, out: &mut [u8]) {
        for (word, chunk) in self.iter().zip(out.chunks_exact_mut(8)) {
            chunk.copy_from_slice(&word.to_ne_bytes());
        }
    }

    #[inline]
    fn from_bytes(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != Self::BYTE_LEN {
            return None;
        }
        let mut out = [0u64; 16];
        for (i, chunk) in bytes.chunks_exact(8).enumerate() {
            out[i] = u64::from_ne_bytes(chunk.try_into().ok()?);
        }
        Some(out)
    }
}

/// 64-byte aligned record for SRAM storage.
/// Guarantees 64-byte alignment for cache-line and SRAM compatibility.
///
/// The payload must implement [`SramPayload`], which provides a safe byte
/// representation for serialization.
///
/// # Type Parameters
/// * `T` - Type of value stored in the record (must be `Copy + Clone`)
#[repr(align(64))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SramRecord<T: SramPayload>(pub T);

impl<T: SramPayload> SramRecord<T> {
    /// Create a new SRAM record from a value.
    #[inline]
    pub const fn new(value: T) -> Self {
        Self(value)
    }

    /// Get a reference to the inner value.
    #[inline]
    pub const fn inner(&self) -> &T {
        &self.0
    }

    /// Get a mutable reference to the inner value.
    #[inline]
    pub fn inner_mut(&mut self) -> &mut T {
        &mut self.0
    }

    /// Number of bytes in the payload's byte representation.
    #[inline]
    pub const fn payload_len() -> usize {
        T::BYTE_LEN
    }

    /// Total size of the record in bytes, including cache-line padding.
    #[inline]
    pub fn record_size() -> usize {
        size_of::<Self>()
    }

    /// Serialize the payload into `out`.
    ///
    /// `out` must be exactly [`SramRecord::payload_len`] bytes long.
    pub fn write_bytes(&self, out: &mut [u8]) -> Result<(), SramError> {
        if out.len() != T::BYTE_LEN {
            return Err(SramError::InvalidLength(T::BYTE_LEN, out.len()));
        }
        self.0.write_bytes(out);
        Ok(())
    }

    /// Create a record from a byte slice (for deserialization).
    /// Requires the slice to be 64-byte aligned and to have the same length as
    /// the payload's byte representation.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, SramError> {
        if bytes.len() != T::BYTE_LEN {
            return Err(SramError::InvalidLength(T::BYTE_LEN, bytes.len()));
        }

        // Check alignment
        let ptr = bytes.as_ptr();
        if (ptr as usize) % align_of::<Self>() != 0 {
            return Err(SramError::Misaligned);
        }

        match T::from_bytes(bytes) {
            Some(payload) => Ok(Self(payload)),
            None => Err(SramError::InvalidLength(T::BYTE_LEN, bytes.len())),
        }
    }

    /// Check if the record is correctly 64-byte aligned.
    #[inline]
    pub fn is_aligned(&self) -> bool {
        (self as *const Self as usize) % align_of::<Self>() == 0
    }
}

// Compile-time alignment check
const _: () = assert!(align_of::<SramRecord<u8>>() == 64);
const _: () = assert!(align_of::<SramRecord<[u64; 16]>>() == 64);
const _: () = assert!(size_of::<SramRecord<[u64; 16]>>() == 128);
