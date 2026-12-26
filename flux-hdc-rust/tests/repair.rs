use flux_hdc::{hamming_similarity, Encoder, Hypervector, TUTORConstraintMatcher};

#[test]
fn many_examples_give_a_real_majority() {
    let mut s = 5u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        s ^ (s >> 29)
    };
    for n in [1usize, 2, 3, 8, 9] {
        let hvs: Vec<Hypervector> = (0..n)
            .map(|_| Hypervector::new(core::array::from_fn(|_| next())))
            .collect();
        let mut m = TUTORConstraintMatcher::new();
        for hv in &hvs {
            m.add_example("x", *hv);
        }
        let got = m.bundle_all().unwrap();
        for bit in 0..1024 {
            let ones = hvs
                .iter()
                .filter(|h| h.0[bit / 64] >> (bit % 64) & 1 == 1)
                .count();
            if 2 * ones != n {
                assert_eq!(
                    got.0[bit / 64] >> (bit % 64) & 1 == 1,
                    2 * ones > n,
                    "n={n} bit={bit}"
                );
            }
        }
        // ties must not all fall the same way
        if n % 2 == 0 {
            let set: u32 = got.0.iter().map(|w| w.count_ones()).sum();
            assert!((412..=612).contains(&set), "n={n}: {set} bits set");
        }
    }
    let mut m = TUTORConstraintMatcher::new();
    let a = Hypervector::new([u64::MAX; 16]);
    m.add_example(1, a);
    m.add_concept(1, Hypervector::default());
    m.add_example(1, Hypervector::default());
    assert_eq!(
        hamming_similarity(&m.bundle_all().unwrap(), &Hypervector::default()),
        1.0
    );
}

#[test]
fn an_encoder_without_levels_is_an_error_not_a_panic() {
    let e: Encoder<8, 0, 0> = Encoder::new(1);
    assert!(e.encode_range(0.0, 100.0).is_err());
    let e: Encoder<64, 4, 4> = Encoder::new(1);
    assert!(e.encode_range(f64::NAN, 50.0).is_err());
}
