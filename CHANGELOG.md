# Changelog (Rust crate)

## 0.2.1

- Textbook crate README with measured numbers: folding distortion is ~0.118 mean on near-identical ranges, not 0.003; encoder layers are XOR-bound, not concatenated. No API or behaviour change; invariant tests and proving-ground example added.

## 0.2.0

- No `unsafe` code. In 0.1.0 `SramRecord::from_bytes` could produce invalid values from safe code.
- `permute_left` and `permute_right` rotate correctly and accept multiples of 64.
- `TUTORConstraintMatcher::add_example` keeps counts and takes a majority over all examples; ties are split by a fixed pattern. Before, each new example was ANDed in and concepts emptied out.
- `majority_bundle` counts past 65535 vectors.
- An encoder with no levels, or a NaN bound, returns an error.
