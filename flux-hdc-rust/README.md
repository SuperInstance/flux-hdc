# flux-hdc

Hyperdimensional constraint matching with 1024-bit vectors. No `unsafe` code. It needs `std`: building with `default-features = false` does not work yet.

## Install

```bash
cargo add flux-hdc
```

## Use

```rust
use flux_hdc::{hamming_similarity, Encoder, TUTORConstraintMatcher};

let encoder: Encoder = Encoder::new(42);
let a = encoder.encode_range(0.0, 100.0).unwrap();
let b = encoder.encode_range(0.0, 99.0).unwrap();
assert!(hamming_similarity(&a, &b) > 0.5);

let mut matcher = TUTORConstraintMatcher::new();
matcher.add_example("percent", a);
matcher.add_example("percent", b);
assert_eq!(matcher.query(&a, 1).unwrap()[0].0, "percent");
```

Similarity is a measure of likeness between codes. It is not a proof that two constraints mean the same.

## Version history

| Version | Released | Changes |
|---|---|---|
| 0.2.0 | see crates.io | No `unsafe` code; rotation and example bundling corrected. See the changelog in the repository |
| 0.1.0 | see crates.io | First release |

## License

MIT
