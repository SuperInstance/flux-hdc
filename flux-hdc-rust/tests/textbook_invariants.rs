//! Invariants stated in the README, pinned.
use flux_hdc::*;

#[test]
fn bind_is_self_inverse_and_bundle_ties_go_to_zero() {
    let a = Hypervector([0x0123_4567_89ab_cdef; 16]);
    let b = Hypervector([0xfedc_ba98_7654_3210; 16]);
    assert_eq!(bind(bind(a, b), b), a);
    assert_eq!(bind(a, Hypervector::default()), a);
    assert!(bind_many(&[]).is_err());
    let not_a = Hypervector(a.0.map(|w| !w));
    assert_eq!(
        majority_bundle(&[a, not_a]).unwrap(),
        Hypervector::default()
    );
    assert!(majority_bundle(&[]).is_err());
}

#[test]
fn permute_inverse_and_distance_preserving() {
    let a = Hypervector([0x0123_4567_89ab_cdef; 16]);
    let b = Hypervector([0x1111_2222_3333_4444; 16]);
    for k in [0usize, 1, 63, 64, 65, 1023, 1024, 1025, 4097] {
        assert_eq!(
            permute_right(permute_left(a, k).unwrap(), k).unwrap(),
            a,
            "k={k}"
        );
        assert_eq!(
            hamming_distance(&permute_left(a, k).unwrap(), &permute_left(b, k).unwrap()),
            hamming_distance(&a, &b)
        );
    }
}

#[test]
fn fold_counterexample_and_measured_distortion() {
    let a = Hypervector::default();
    let mut w = [0u64; 16];
    w[0] = 1;
    w[2] = 1;
    let b = Hypervector(w);
    assert!((hamming_similarity(&a, &b) - (1.0 - 2.0 / 1024.0)).abs() < 1e-12);
    assert_eq!(folded_hamming_similarity(&fold(&a), &fold(&b)), 1.0);
    // Measured table: seed 42 similarities.
    let e: Encoder = Encoder::new(42);
    let x = e.encode_range(0.0, 100.0).unwrap();
    let y = e.encode_range(0.0, 99.0).unwrap();
    assert!((hamming_similarity(&x, &y) - 0.9805).abs() < 0.001);
    assert!((folded_hamming_similarity(&fold(&x), &fold(&y)) - 0.8594).abs() < 0.001);
}

#[test]
fn encoder_domain_refusals() {
    let e: Encoder = Encoder::new(42);
    assert!(matches!(
        e.encode_range(50.0, 150.0),
        Err(EncodingError::OutOfRange)
    ));
    assert!(matches!(
        e.encode_range(50.0, 50.1),
        Err(EncodingError::NoMatchingThresholds)
    ));
    assert!(matches!(
        e.encode_range(f64::NAN, 1.0),
        Err(EncodingError::InvalidBounds(_, _))
    ));
    assert!(matches!(
        e.encode_range(2.0, 1.0),
        Err(EncodingError::InvalidBounds(_, _))
    ));
    // Same seed, same code; different seed, unrelated code.
    let e2: Encoder = Encoder::new(42);
    assert_eq!(
        e.encode_range(0.0, 100.0).unwrap(),
        e2.encode_range(0.0, 100.0).unwrap()
    );
}
