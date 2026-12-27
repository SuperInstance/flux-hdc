# flux-hdc

1024-bit binary hypervectors with XOR bind, majority bundle, cyclic
permutation and Hamming similarity, plus a seeded encoder that maps a
numeric range `[a, b] ⊆ [0, 100]` to a hypervector whose Hamming
similarity to other ranges' codes is high when the ranges are alike.

## Why it exists

Can "these two constraints are nearly the same" be turned into a
fixed-size code and a popcount? Hyperdimensional computing (Kanerva
2009) represents items as long random binary vectors; similarity is
Hamming distance, association is XOR, and superposition is per-bit
majority. This crate applies that toolkit to one concrete item type —
a range constraint — and provides the matcher, folding, staining and
storage helpers around it.

Negative space. Similarity here is **likeness of codes, not proof that
two constraints mean the same thing**, and it is not a metric on
constraint semantics: it depends on the encoder seed, it saturates near
0.5 for dissimilar ranges, and distinct ranges can collide. This crate
contains no constraint solver, no parser for constraint languages, and
no hardware code: the repository root also holds Python, C/AVX-512 and
SRAM-bake experiments, which are **not** part of this Rust crate and
whose performance figures do not describe it. Earlier repository
wording claimed "5 proven theorems", a 0.003 bit-folding error and
5.5B comparisons/sec; none of those is established for this crate —
measured values below replace them, including a folding error roughly
forty times the old claim. For exact constraint checking use a solver;
for general vector-symbolic architectures this is one small,
range-specific instance, not a framework.

Prior art, checked 2026-12-27 on crates.io: HDC/VSA crates exist for
general hypervector algebra; this crate's distinguishing piece is the
range encoder below. No uniqueness claim beyond that is made.

## Theory

### Hypervectors and operations

`Hypervector` is `[u64; 16]` (1024 bits), `FoldedVector` is `[u64; 2]`
(128 bits); both are `Copy`, hashable, and expose their words publicly.
Bit `p` means word `p / 64`, bit `p % 64` (little-endian bit order
within words). `to_bytes` is native-endian — not a portable wire format.

- `bind(a, b) = a XOR b`: associative, commutative, identity is the
  zero vector, and self-inverse (`bind(bind(a, b), b) = a`). These are
  exact bit identities, test-pinned on random and edge inputs.
  `bind_many` folds XOR and refuses an empty slice
  (`OperationError::EmptyInput`) rather than returning the identity.
- `majority_bundle(vs)`: per-bit majority; **ties resolve to 0**, so
  bundling an even number of vectors is biased toward 0 (bundle of a
  vector with its complement is all-zero). Empty input is
  `EmptyInput`. Cost O(n · 1024) with a `[u64; 64] × 16` count table;
  counts are `u64`, so bundle size is not the limit memory is.
  Similarity of a bundle to each member is a statistical property, not
  a guarantee: for `n` independent random members it concentrates
  above 0.5, but no accuracy figure is claimed without a stated `n`,
  seed set and measurement.
- `permute_left(hv, k)` cyclically rotates the 1024-bit string;
  `k` is reduced modulo 1024, so every `k` is valid and
  `OperationError::InvalidShift` is never returned in 0.2.1 (dead
  variant, kept for API compatibility). `permute_right` is its exact
  inverse; rotation preserves Hamming distance between any two vectors
  rotated by the same amount. Both are test-pinned including
  `k = 0, 64, 1024, 1025`.
- `hamming_distance` is popcount of XOR (16 `count_ones`);
  `hamming_similarity = 1 − distance/1024 ∈ [0, 1]`, symmetric, 1 iff
  equal. Folded variants divide by 128.

### The range encoder

`Encoder::new(seed)` builds, from a seeded Xoroshiro64Star RNG:
1024 threshold hypervectors, 128 centre-level and 128 span-level
hypervectors — `(1024 + 128 + 128) · 128 B = 160 KiB` per encoder.
The type needs annotation (`let e: Encoder = Encoder::new(42);`)
because the const-generic sizes have defaults that inference cannot
pick unaided. Same seed ⇒ identical codes on any platform (integer RNG,
no floats in code generation); different seeds ⇒ unrelated codes, so
codes from different encoders must never be compared.

`encode_range(a, b)` requires `0 ≤ a < b ≤ 100` and computes three
full 1024-bit layers, XOR-bound together — **not** concatenated
512/256/256 segments as older repository text described:

1. *Threshold layer:* majority bundle of the threshold hypervectors
   whose thresholds lie in `[a, b]`. Thresholds are log-uniform from
   `1e-6` to `100`: `tᵢ = exp(ln 1e-6 + i·(ln 100 − ln 1e-6)/1023)`,
   a constant ratio of about `1.018` between neighbours. Resolution is
   therefore relative: near 50 the gap between thresholds is ≈0.9, so
   a narrow range like `[50, 50.1]` contains no threshold and returns
   `EncodingError::NoMatchingThresholds`.
2. *Centre layer:* level vector for `(a+b)/2`, quantised linearly to
   128 levels. Adjacent levels differ in exactly 20 bits
   (`LEVEL_FLIP_RATE = 0.02`, rounded), so nearby centres stay similar
   and distant centres decorrelate gradually.
3. *Span layer:* same construction for `b − a`.

Errors, in check order: `a < 0` or `b > 100` → `OutOfRange` (so
`encode_range(50.0, 150.0)` is an error, whatever older examples
showed); zero centre/span levels in a custom-sized encoder →
`NoMatchingThresholds`; not `a < b` (including NaN on either side) →
`InvalidBounds(a, b)`; no threshold inside `[a, b]` →
`NoMatchingThresholds`. Bundling failure is wrapped as `BundleFailed`
and cannot occur for a non-empty threshold set in practice.

Why similar ranges score high: `[0, 100]` and `[0, 99]` activate almost
the same threshold set, and their centre/span quantise to the same or
adjacent levels, so all three layers nearly agree. Why dissimilar
ranges score ≈0.5: XOR of unrelated random layers is random, and
Hamming similarity of independent random 1024-bit vectors concentrates
at `0.5 ± ~0.016` (one standard deviation `√1024/2 / 1024`). The
encoder is a heuristic similarity code; monotonicity ("closer ranges
always score higher") is **not** guaranteed and is not claimed.

### Folding 1024 → 128 bits, honestly

`fold` XORs the eight 128-bit chunks. If two codes differ in a fraction
`p` of bits independently, a folded bit differs with probability
`(1 − (1 − 2p)⁸)/2`, which for small `p` is about `4p`, not `p`:
folding systematically *lowers* similarity for similar codes. Measured
below, the mean absolute similarity change for `[0,100]` vs `[0,99]`
over 200 seeds is `0.118`. There is also an exact counterexample to
preservation: codes differing only in bit 0 of chunk 0 and bit 0 of
chunk 1 have similarity `1 − 2/1024 ≈ 0.998` and folded similarity
exactly `1.0`. Use folded vectors only where that distortion is
acceptable (coarse pre-filtering with re-checking at full width).
`FoldError` exists but `fold` is infallible and never returns it.

### Matcher, stain, SRAM records

`TUTORConstraintMatcher<K>` stores one hypervector per concept.
`add_concept` replaces; `add_example` maintains per-bit counts over all
examples and sets the concept to their majority, with ties decided by
a fixed pseudo-random pattern (unlike `majority_bundle`'s ties-to-0 —
the inconsistency is real and stated). `query(hv, top_k)` returns
`(id, similarity)` sorted descending, ties in insertion order,
`top_k > len` returns everything; errors: `NoConcepts`, `InvalidTopK`
for `top_k = 0`. Query is a linear scan, O(concepts · 16) popcounts.
`bundle_all` majority-bundles all concepts (`NoConcepts` if empty).

`Stainable` reserves the low 8 bits of word 0 (4 for folded) for a
provenance tag, overwriting data bits: staining can change similarity
by up to `8/1024`. Out-of-range stain → `StainError::InvalidStainValue`.

`SramRecord<T>` is a `#[repr(align(64))]` wrapper; `SramPayload` is
implemented for `u8`, `u32`, `u64`, `[u64; 16]` with native-endian
bytes. `from_bytes` requires exact length **and** 64-byte alignment of
the slice, returning `SramError::InvalidLength`/`Misaligned` — the
alignment demand is stricter than the copy requires, and is a common
surprise with ordinary `Vec<u8>` buffers. Calling a payload's
`write_bytes` directly with a wrong-length slice panics; go through
`SramRecord::write_bytes`, which checks length first.

## Worked example and measured numbers

```rust
use flux_hdc::{fold, folded_hamming_similarity, hamming_similarity, Encoder};

let encoder: Encoder = Encoder::new(42);
let a = encoder.encode_range(0.0, 100.0).unwrap();
let b = encoder.encode_range(0.0, 99.0).unwrap();
let sim = hamming_similarity(&a, &b);
assert!((sim - 0.9805).abs() < 0.001); // measured, seed 42

// Folding distorts: same pair, folded similarity is much lower.
let folded = folded_hamming_similarity(&fold(&a), &fold(&b));
assert!((folded - 0.8594).abs() < 0.001);

// Out-of-domain ranges are refused, not encoded.
assert!(encoder.encode_range(50.0, 150.0).is_err());
assert!(encoder.encode_range(50.0, 50.1).is_err()); // no threshold inside
```

Measured 2026-12-27 on ProArt WSL x86_64, release build, single run
(`cargo run --release --example proving_ground` reproduces the probe):

| Quantity | Value |
|---|---|
| sim `[0,100]` vs `[0,99]`, seed 42 | 0.9805 |
| sim `[0,100]` vs `[0,50]`, seed 42 | 0.4922 |
| sim `[10,20]` vs `[10,21]`, seed 42 | 0.8887 |
| folded sim `[0,100]` vs `[0,99]`, seed 42 | 0.8594 |
| mean \|sim − folded sim\|, 200 seeds, `[0,100]` vs `[0,99]` | 0.1181 (max 0.1367) |
| 100 000 `hamming_distance` calls | 2.86 ms (≈35M/sec, self-distance, cache-hot) |

The last row is a microbenchmark of 16 popcounts, not a system
throughput claim. Encoder construction (1280 hypervectors from the
seeded RNG) and `encode_range` (bundling up to 1024 threshold vectors,
O(active · 1024)) dominate real workloads; measure on your ranges.

## API guide

Install:

```toml
[dependencies]
flux-hdc = "0.2.1"
```

`#![deny(unsafe_code)]`, `#![deny(missing_docs)]`. It needs `std`:
`default-features = false` does not build in 0.2.1 (the encoder and
matcher use `Vec` without `alloc` plumbing), despite the `embedded`
category metadata. Dependencies: `rand`, `rand_xoshiro`, `thiserror`.

Public surface by module: `hypervector` (`Hypervector`, `FoldedVector`),
`operations` (`bind`, `bind_many`, `majority_bundle`, `permute_left`,
`permute_right`, `hamming_distance`, `hamming_similarity`,
`folded_hamming_distance`, `folded_hamming_similarity`,
`OperationError`), `encoding` (`Encoder`, `EncodingError`, threshold/
level constants), `folding` (`fold`, `FoldError`), `matcher`
(`TUTORConstraintMatcher`, `MatcherError`), `stain` (`Stainable`,
`StainError`), `sram` (`SramRecord`, `SramPayload`, `SramError`).
Error variants and their triggering inputs are enumerated in Theory;
no library path unwraps.

## Honest limitations

- Range domain is exactly `[0, 100]` with relative (log) resolution;
  narrow ranges at large values are refused, and there is no encoder
  for other constraint shapes in this crate.
- Similarity is seed-dependent, saturates at ≈0.5, and is not
  monotone in range distance; it must not be used as a proof of
  constraint equivalence or safety.
- Folding distorts similarity by ~0.12 on near-identical ranges
  (measured); bundle ties bias to 0; matcher ties use a fixed pattern.
- 160 KiB per default encoder; `encode_range` bundles up to 1024
  vectors per call. No streaming or incremental encoding.
- `no_std` does not build; byte formats are native-endian;
  `SramRecord::from_bytes` demands 64-byte-aligned input.
- Dead error variants (`InvalidShift`, `FoldError`) remain in the API.

## Not this? Look next

- Need to *check* constraints rather than compare their codes? Use a
  solver/constraint crate (e.g. `flux-ast` for the constraint tree
  representation) — similarity here proves nothing.
- Need a confidence scalar for a belief? Use `flux-confidence`.
- Need general-purpose embeddings/similarity search over learned
  vectors? Use an ANN/vector-search crate; these codes are
  hand-designed for ranges in `[0, 100]` only.

## Goes with

Recipe: `Encoder::new(seed)` once → `encode_range` per constraint →
`TUTORConstraintMatcher::add_example(label, code)` to build concept
prototypes → `query(&code, k)` for nearest labels → re-check any
decision that matters with exact constraint logic. Handoff type is
`Hypervector` (`[u64; 16]`, 128 bytes); `fold` gives a 16-byte
`FoldedVector` pre-filter key with the distortion stated above.
Upstream, ranges can come from `flux-ast` `BoundNode` lower/upper
values (rescaled into `[0, 100]` by the caller); downstream, a
similarity `f64` can feed `flux-confidence::Confidence::update` as
evidence. Neither integration is a dependency of this crate.

## Help improve / expand

- Make `no_std` build: add `alloc` plumbing for `Vec` in
  `src/encoding.rs`/`src/matcher.rs`; done =
  `cargo build --no-default-features` green plus existing tests.
- Remove or use the dead `InvalidShift`/`FoldError` variants in a
  breaking release; done = no unreachable error variants, changelog
  entry naming the break.
- Add a seed-sweep similarity test (200 seeds, `[0,100]` vs `[0,99]`
  mean/min) pinning the measured table; done = test asserts mean
  within 0.01 of the README value.

## Interconnections

FLUX family: constraint trees in `flux-ast` are the upstream
representation; `flux-confidence` consumes similarity as evidence.
Repository root holds non-crate Python/C/FPGA experiments — treat
their claims separately from this crate. Family map:
`INTERCONNECTIONS.md` in the `synergy-brainstorming` repository.

## References

- Kanerva, P. (2009). "Hyperdimensional Computing: An Introduction to
  Computing in Distributed Representation with High-Dimensional Random
  Vectors." *Cognitive Computation* 1, 139–159.
- Plate, T. A. (2003). *Holographic Reduced Representations*.
  CSLI Publications.
- Gayler, R. W. (2003). "Vector Symbolic Architectures Answer
  Jackendoff's Challenges for Cognitive Neuroscience." *ICCS/ASCS*.
- Kleyko, D. et al. (2022). "A Survey on Hyperdimensional Computing
  aka Vector Symbolic Architectures." *ACM Computing Surveys* 55.

## License

MIT
