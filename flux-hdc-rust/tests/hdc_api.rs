//! Integration tests for the public `flux-hdc` API.
//!
//! These tests cover the behaviour that the crate documents, including the
//! bugs fixed while making the CI gate pass: the direction of the cyclic
//! permutations, the shift overflow for word-aligned permutations, and the
//! similarity gradient of the semantic range encoder.

use flux_hdc::{
    bind, bind_many, fold, folded_hamming_similarity, hamming_distance, hamming_similarity,
    majority_bundle, permute_left, permute_right, Encoder, EncodingError, FoldedVector,
    Hypervector, MatcherError, OperationError, SramError, SramPayload, SramRecord, Stainable,
    TUTORConstraintMatcher,
};
use rand::SeedableRng;
use rand_xoshiro::Xoroshiro64Star;

/// Hypervector with only bit `pos` set.
fn single_bit(pos: usize) -> Hypervector {
    let mut hv = Hypervector::default();
    hv.as_u64_array_mut()[pos / 64] = 1u64 << (pos % 64);
    hv
}

/// Position of the single set bit of `hv`, if there is exactly one.
fn lone_bit_position(hv: &Hypervector) -> Option<usize> {
    let mut found = None;
    for (i, &word) in hv.as_u64_array().iter().enumerate() {
        if word != 0 {
            assert_eq!(word.count_ones(), 1, "expected a single bit set");
            let bit = word.trailing_zeros() as usize;
            found = Some(i * 64 + bit);
        }
    }
    found
}

// ---------------------------------------------------------------------------
// Hypervector
// ---------------------------------------------------------------------------

#[test]
fn default_hypervector_is_all_zero() {
    assert_eq!(Hypervector::default().as_u64_array(), &[0u64; 16]);
}

#[test]
fn random_hypervector_is_reproducible_for_a_seed() {
    let a = Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(7));
    let b = Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(7));
    let c = Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(8));
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn hypervector_to_bytes_has_native_length() {
    let hv = single_bit(0);
    let bytes = hv.to_bytes();
    assert_eq!(bytes.len(), Hypervector::BYTE_LEN);
    assert_eq!(bytes.len(), 128);
    assert_eq!(bytes[0], 1);
    assert!(bytes[1..].iter().all(|&b| b == 0));
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

#[test]
fn bind_is_commutative_and_self_inverse() {
    let a = single_bit(3);
    let b = single_bit(900);
    assert_eq!(bind(a, b), bind(b, a));
    assert_eq!(bind(bind(a, b), b), a);
}

#[test]
fn bind_many_of_empty_slice_is_an_error() {
    assert_eq!(bind_many(&[]).unwrap_err(), OperationError::EmptyInput);
}

#[test]
fn bind_many_xors_all_inputs() {
    let a = single_bit(1);
    let b = single_bit(2);
    let c = single_bit(3);
    let bound = bind_many(&[a, b, c]).unwrap();
    assert_eq!(bound.as_u64_array()[0], 0b1110);
}

#[test]
fn majority_bundle_of_empty_slice_is_an_error() {
    assert_eq!(
        majority_bundle(&[]).unwrap_err(),
        OperationError::EmptyInput
    );
}

#[test]
fn majority_bundle_of_single_vector_copies_it() {
    let hv = single_bit(5);
    assert_eq!(majority_bundle(&[hv]).unwrap(), hv);
}

#[test]
fn majority_bundle_resolves_ties_to_zero() {
    let ones = Hypervector([u64::MAX; 16]);
    let zeros = Hypervector::default();
    assert_eq!(majority_bundle(&[ones, zeros]).unwrap(), zeros);
}

#[test]
fn majority_bundle_takes_the_majority() {
    let ones = Hypervector([u64::MAX; 16]);
    let zeros = Hypervector::default();
    assert_eq!(majority_bundle(&[ones, ones, zeros]).unwrap(), ones);
}

#[test]
fn hamming_metrics_agree_with_each_other() {
    let a = single_bit(0);
    let b = single_bit(0);
    assert_eq!(hamming_distance(&a, &b), 0);
    assert!((hamming_similarity(&a, &b) - 1.0).abs() < 1e-12);

    // Two vectors that each hold a different single bit differ in two bits.
    let c = single_bit(700);
    assert_eq!(hamming_distance(&a, &c), 2);
    assert!((hamming_similarity(&a, &c) - (1.0 - 2.0 / 1024.0)).abs() < 1e-12);
}

#[test]
fn permute_left_moves_bits_towards_the_msb() {
    // A left permutation moves bit 0 to bit 1.
    let rotated = permute_left(single_bit(0), 1).unwrap();
    assert_eq!(lone_bit_position(&rotated), Some(1));
}

#[test]
fn permute_right_moves_bits_towards_the_lsb() {
    // A right permutation moves bit 1 to bit 0.
    let rotated = permute_right(single_bit(1), 1).unwrap();
    assert_eq!(lone_bit_position(&rotated), Some(0));
}

#[test]
fn permute_by_word_width_does_not_overflow() {
    // A shift of exactly one word used to shift by 64 bits and panic.
    let rotated = permute_left(single_bit(0), 64).unwrap();
    assert_eq!(lone_bit_position(&rotated), Some(64));

    let rotated = permute_right(single_bit(63), 64).unwrap();
    assert_eq!(lone_bit_position(&rotated), Some(1023));
}

#[test]
fn permute_by_full_length_is_the_identity() {
    let hv = single_bit(42);
    assert_eq!(permute_left(hv, Hypervector::BITS).unwrap(), hv);
    assert_eq!(permute_right(hv, Hypervector::BITS).unwrap(), hv);
    assert_eq!(permute_left(hv, 0).unwrap(), hv);
    assert_eq!(permute_right(hv, 0).unwrap(), hv);
}

#[test]
fn permute_left_and_right_are_inverses() {
    let hv = single_bit(123);
    let there = permute_left(hv, 77).unwrap();
    let back = permute_right(there, 77).unwrap();
    assert_eq!(back, hv);
}

#[test]
fn permute_is_a_bitwise_rotation() {
    let mut hv = Hypervector::default();
    hv.as_u64_array_mut()[0] = 0b1000_0001;
    let rotated = permute_left(hv, 1).unwrap();
    // Bit 0 -> bit 1 and bit 7 -> bit 8.
    assert_eq!(rotated.as_u64_array()[0] & 0b11, 0b10);
    assert_eq!(rotated.as_u64_array()[0] & (1 << 7), 0);
    assert_eq!(rotated.as_u64_array()[0] & (1 << 8), 1 << 8);
}

// ---------------------------------------------------------------------------
// Folding
// ---------------------------------------------------------------------------

#[test]
fn fold_reduces_to_128_bits() {
    let folded = fold(&Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(3)));
    assert_eq!(folded.as_u64_array().len(), FoldedVector::LEN);
    assert_eq!(folded.as_u64_array().len(), 2);
}

#[test]
fn fold_of_equal_vectors_is_equal() {
    let hv = Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(9));
    assert_eq!(fold(&hv), fold(&hv));
    assert_eq!(folded_hamming_similarity(&fold(&hv), &fold(&hv)), 1.0);
}

// ---------------------------------------------------------------------------
// Encoding
// ---------------------------------------------------------------------------

#[test]
fn encoder_is_deterministic_for_a_seed() {
    let enc: Encoder = Encoder::new(1234);
    let a = enc.encode_range(0.0, 100.0).unwrap();
    let b = enc.encode_range(0.0, 100.0).unwrap();
    assert_eq!(a, b);
}

#[test]
fn encoder_rejects_invalid_ranges() {
    let enc: Encoder = Encoder::new(1);
    assert_eq!(
        enc.encode_range(-1.0, 10.0).unwrap_err(),
        EncodingError::OutOfRange
    );
    assert_eq!(
        enc.encode_range(0.0, 1000.0).unwrap_err(),
        EncodingError::OutOfRange
    );
    assert_eq!(
        enc.encode_range(50.0, 50.0).unwrap_err(),
        EncodingError::InvalidBounds(50.0, 50.0)
    );
    assert_eq!(
        enc.encode_range(80.0, 20.0).unwrap_err(),
        EncodingError::InvalidBounds(80.0, 20.0)
    );
}

#[test]
fn identical_ranges_encode_identically() {
    let enc: Encoder = Encoder::new(42);
    let a = enc.encode_range(10.0, 20.0).unwrap();
    let b = enc.encode_range(10.0, 20.0).unwrap();
    assert_eq!(hamming_similarity(&a, &b), 1.0);
}

#[test]
fn nearly_identical_ranges_are_highly_similar() {
    // The encoder documents >0.95 similarity for range(0, 100) vs range(0, 99).
    let enc: Encoder = Encoder::new(42);
    let a = enc.encode_range(0.0, 100.0).unwrap();
    let b = enc.encode_range(0.0, 99.0).unwrap();
    let sim = hamming_similarity(&a, &b);
    assert!(sim > 0.95, "similarity was {sim}");
}

#[test]
fn dissimilar_ranges_are_around_chance_similarity() {
    // The encoder documents ~0.5 similarity for unrelated ranges.
    let enc: Encoder = Encoder::new(42);
    let a = enc.encode_range(0.0, 1.0).unwrap();
    let b = enc.encode_range(60.0, 100.0).unwrap();
    let sim = hamming_similarity(&a, &b);
    assert!(
        (0.3..0.7).contains(&sim),
        "similarity was {sim}, expected roughly chance level"
    );
}

#[test]
fn nearby_ranges_are_more_similar_than_distant_ones() {
    let enc: Encoder = Encoder::new(42);
    let base = enc.encode_range(0.0, 100.0).unwrap();
    let near = enc.encode_range(0.0, 99.0).unwrap();
    let far = enc.encode_range(0.0, 10.0).unwrap();
    assert!(hamming_similarity(&base, &near) > hamming_similarity(&base, &far));
}

// ---------------------------------------------------------------------------
// Matcher
// ---------------------------------------------------------------------------

#[test]
fn empty_matcher_reports_no_concepts() {
    let matcher: TUTORConstraintMatcher<&'static str> = TUTORConstraintMatcher::new();
    assert!(matcher.is_empty());
    assert_eq!(matcher.len(), 0);
    assert_eq!(matcher.bundle_all().unwrap_err(), MatcherError::NoConcepts);
    assert_eq!(
        matcher.query(&Hypervector::default(), 1).unwrap_err(),
        MatcherError::NoConcepts
    );
}

#[test]
fn matcher_rejects_top_k_of_zero() {
    let mut matcher: TUTORConstraintMatcher<&'static str> = TUTORConstraintMatcher::new();
    matcher.add_concept(
        "a",
        Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(1)),
    );
    assert_eq!(
        matcher.query(&Hypervector::default(), 0).unwrap_err(),
        MatcherError::InvalidTopK
    );
}

#[test]
fn matcher_finds_the_closest_concept() {
    let mut matcher: TUTORConstraintMatcher<&'static str> = TUTORConstraintMatcher::new();
    let target = Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(2));
    let other = Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(3));
    matcher.add_concept("target", target);
    matcher.add_concept("other", other);

    let results = matcher.query(&target, 1).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, "target");
    assert!((results[0].1 - 1.0).abs() < 1e-12);
}

#[test]
fn matcher_query_is_sorted_by_similarity() {
    let mut matcher: TUTORConstraintMatcher<&'static str> = TUTORConstraintMatcher::new();
    let target = Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(4));
    matcher.add_concept("target", target);
    for i in 0..4u64 {
        matcher.add_concept(
            Box::leak(format!("other-{i}").into_boxed_str()),
            Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(100 + i)),
        );
    }

    let results = matcher.query(&target, 3).unwrap();
    assert_eq!(results.len(), 3);
    assert_eq!(results[0].0, "target");
    assert!(results[0].1 >= results[1].1);
    assert!(results[1].1 >= results[2].1);
}

#[test]
fn adding_a_concept_twice_replaces_it() {
    let mut matcher: TUTORConstraintMatcher<&'static str> = TUTORConstraintMatcher::new();
    let first = Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(5));
    let second = Hypervector::random(&mut Xoroshiro64Star::seed_from_u64(6));
    matcher.add_concept("a", first);
    matcher.add_concept("a", second);
    assert_eq!(matcher.len(), 1);
    let results = matcher.query(&second, 1).unwrap();
    assert!((results[0].1 - 1.0).abs() < 1e-12);
}

#[test]
fn matcher_bundles_all_concepts() {
    let mut matcher: TUTORConstraintMatcher<&'static str> = TUTORConstraintMatcher::new();
    matcher.add_concept("a", Hypervector([u64::MAX; 16]));
    matcher.add_concept("b", Hypervector([u64::MAX; 16]));
    let bundle = matcher.bundle_all().unwrap();
    assert_eq!(bundle.as_u64_array()[0], u64::MAX);
}

// ---------------------------------------------------------------------------
// SRAM records
// ---------------------------------------------------------------------------

/// Buffer that is guaranteed to be 64-byte aligned.
#[repr(align(64))]
struct AlignedBuffer([u8; 128]);

#[test]
fn sram_record_is_cache_line_aligned() {
    let record = SramRecord::new([1u64; 16]);
    assert!(record.is_aligned());
    assert_eq!(SramRecord::<[u64; 16]>::record_size(), 128);
    assert_eq!(SramRecord::<[u64; 16]>::payload_len(), 128);
}

#[test]
fn sram_record_round_trips_through_bytes() {
    let payload = [0x0123_4567_89ab_cdefu64; 16];
    let record = SramRecord::new(payload);
    let mut buffer = AlignedBuffer([0u8; 128]);
    record.write_bytes(&mut buffer.0).unwrap();

    let restored = SramRecord::<[u64; 16]>::from_bytes(&buffer.0).unwrap();
    assert_eq!(*restored.inner(), payload);
}

#[test]
fn sram_record_rejects_wrong_length() {
    let record = SramRecord::new([0u64; 16]);
    let mut short = [0u8; 64];
    assert_eq!(
        record.write_bytes(&mut short).unwrap_err(),
        SramError::InvalidLength(128, 64)
    );
    assert_eq!(
        SramRecord::<[u64; 16]>::from_bytes(&short).unwrap_err(),
        SramError::InvalidLength(128, 64)
    );
}

#[test]
fn sram_record_rejects_misaligned_input() {
    let record = SramRecord::new([0u64; 16]);
    let mut buffer = vec![0u8; 128];
    record.write_bytes(&mut buffer).unwrap();
    // A heap buffer is not guaranteed to be 64-byte aligned, but when it
    // happens to be misaligned the error must be reported rather than ignored.
    if (buffer.as_ptr() as usize) % 64 != 0 {
        assert_eq!(
            SramRecord::<[u64; 16]>::from_bytes(&buffer).unwrap_err(),
            SramError::Misaligned
        );
    }
}

#[test]
fn sram_payload_byte_len_matches_implementations() {
    assert_eq!(<u64 as SramPayload>::BYTE_LEN, 8);
    assert_eq!(<[u64; 16] as SramPayload>::BYTE_LEN, 128);
}

// ---------------------------------------------------------------------------
// Staining
// ---------------------------------------------------------------------------

#[test]
fn stain_round_trips() {
    let mut hv = Hypervector([u64::MAX; 16]);
    hv.set_stain(0xA5).unwrap();
    assert_eq!(hv.get_stain(), 0xA5);
    hv.clear_stain();
    assert_eq!(hv.get_stain(), 0);
}

#[test]
fn stain_rejects_out_of_range_values() {
    let mut hv = Hypervector::default();
    assert_eq!(
        hv.set_stain(256).unwrap_err(),
        flux_hdc::StainError::InvalidStainValue(256, 255)
    );
}

#[test]
fn stain_only_touches_the_reserved_bits() {
    let mut hv = Hypervector([u64::MAX; 16]);
    hv.set_stain(0).unwrap();
    assert_eq!(hv.as_u64_array()[0], u64::MAX - 0xFF);
    assert_eq!(hv.as_u64_array()[1], u64::MAX);
}

#[test]
fn folded_vector_stain_uses_four_bits() {
    let mut folded = FoldedVector::default();
    assert!(folded.set_stain(16).is_err());
    folded.set_stain(15).unwrap();
    assert_eq!(folded.get_stain(), 15);
}
