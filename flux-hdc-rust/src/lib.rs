#![cfg_attr(not(feature = "std"), no_std)]
#![deny(unsafe_code)]
#![deny(missing_docs)]

//! Hyperdimensional Constraint Matching (HDC) library. It needs `std`.
//!
//! Provides 1024-bit hypervectors, semantic encoding, matching, folding, and provenance tracking.

#[doc = include_str!("../README.md")]
#[cfg(doctest)]
pub struct ReadmeDoctests;

// Core modules
pub mod encoding;
pub mod folding;
pub mod hypervector;
pub mod matcher;
pub mod operations;
pub mod sram;
pub mod stain;

// Public API re-exports
pub use encoding::{Encoder, EncodingError};
pub use folding::{fold, FoldError};
pub use hypervector::{FoldedVector, Hypervector};
pub use matcher::{MatcherError, TUTORConstraintMatcher};
pub use operations::{
    bind, bind_many, folded_hamming_distance, folded_hamming_similarity, hamming_distance,
    hamming_similarity, majority_bundle, permute_left, permute_right, OperationError,
};
pub use sram::{SramError, SramPayload, SramRecord};
pub use stain::{StainError, Stainable};
