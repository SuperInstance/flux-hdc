# FLUX HDC — Hyperdimensional Computing for Semantic Constraint Matching

1024-bit hypervectors for range-constraint similarity in the Rust crate (flux-hdc-rust/, published as flux-hdc). This repository also holds Python, C/AVX-512 and SRAM-bake experiments; their figures do not describe the Rust crate. The crate README is the textbook treatment with measured numbers.

## What It Does

FLUX HDC encodes constraint specifications as high-dimensional binary vectors (hypervectors) and computes similarity between them using Hamming distance. This enables:

- **Semantic constraint search** — find similar constraints across large codebases
- **Constraint clustering** — group related constraints by structural similarity
- **Anomaly detection** — flag constraints that deviate from known-safe patterns
- **Folded matching** — 128-bit folded hypervectors as a coarse pre-filter (distortion measured in crate README)

## Key Results (Rust crate, measured 2026-12-27, seed 42)

| Operation | Performance |
|-----------|-------------|
| Similarity: range(0,100) vs range(0,99) | 0.9805 |
| Similarity: range(0,100) vs range(0,50) | 0.4922 |
| Bit-folding 1024->128 similarity change, mean over 200 seeds | 0.118 (not 0.003 as previously claimed) |

range(50,150) is outside the encoder domain [0,100] and is refused.
Earlier claims (5 proven theorems, 0.003 folding delta, 5.5B
comparisons/sec, FPGA figures) are withdrawn for the Rust crate:
they were not established by measurements in this repository.

## Architecture

### 3-Layer Encoding (Rust crate)

Three full 1024-bit layers XOR-bound together (not concatenated
segments): (1) majority bundle of log-uniform threshold hypervectors
inside the range, (2) centre level vector, (3) span level vector.
See flux-hdc-rust/README.md for the exact construction.

### Operations

- **XOR Bind** — Associate two hypervectors (its own inverse: A ⊕ B ⊕ B = A)
- **Majority Bundle** — Combine hypervectors (robust to noise)
- **Permute** — Shift positions for positional encoding
- **Hamming Similarity** — `1 - (popcount(A ⊕ B) / D)`

## Design claims (unproven)

These are the ideas behind the design. This repository does not contain proofs of them.


1. **Constraint-HV Isomorphism** — The mapping from constraint space to hypervector space preserves partial order
2. **Bit-Fold Preservation** — withdrawn: measured mean similarity change 0.118 on near-identical ranges (crate README)
3. **Holographic Retrieval** — Bundled hypervectors can be decoded with >63% accuracy
4. **POPCNT Optimality** — VPOPCNTDQ is the optimal instruction for Hamming distance on x86-512
5. **TUTOR Lineage** — PLATO TUTOR's bit-vector Hamming distance is the historical precursor

## Components

### Python Library (`flux_hdc.py`)
```python
from flux_hdc import FluxHDC

hdc = FluxHDC(dimension=1024)

# Encode constraints
hv1 = hdc.encode_range("temp", 0, 100)
hv2 = hdc.encode_range("temp", 0, 99)
hv3 = hdc.encode_range("pressure", 50, 150)

# Compare similarity
print(hdc.similarity(hv1, hv2))  # nearly identical (Python figures differ from Rust crate)
print(hdc.similarity(hv1, hv3))
```

### SRAM Bake Pipeline (`flux_sram_bake.py`)
```bash
# Bake constraint hypervectors to SRAM-compatible binary
python3 flux_sram_bake.py constraints.guard --output sram.bin --fold 128

# Output: 64-byte aligned binary, ready for FPGA BRAM
```

### AVX-512 C Library (`flux_hdc_avx512.h`, `flux_hdc_avx512.c`)
```c
#include "flux_hdc_avx512.h"

// Batch comparison: 16 hypervectors against 1 query
float similarities[16];
flux_hdc_batch_compare(query_hv, database_hvs, similarities, 16);
```

Uses VPOPCNTDQ for hardware-accelerated popcount on Zen 4+ / Ice Lake+.

### Rust Crate (`flux-hdc-rust/`)

Install with `cargo add flux-hdc`. See [the crate README](flux-hdc-rust/README.md).
```rust
use flux_hdc::{hamming_similarity, Encoder};

let encoder: Encoder = Encoder::new(42);
let hv1 = encoder.encode_range(0.0, 100.0).unwrap();
let hv2 = encoder.encode_range(0.0, 99.0).unwrap();
let sim = hamming_similarity(&hv1, &hv2);
```

### FPGA Verilog Judge (`SuperInstance/flux-hardware`)
AXI4-Lite Verilog module with 128-bit XOR-fold comparison, BRAM storage, 250MHz target clock.

## Files

| File | Description |
|------|-------------|
| `flux_hdc.py` | Python HDC library (25KB) — encoding, operations, similarity |
| `flux_sram_bake.py` | Constraint → hypervector → fold → SRAM binary pipeline |
| `flux_hdc_avx512.h` | AVX-512 VPOPCNTDQ header for batch matching |
| `flux_hdc_avx512.c` | AVX-512 implementation (9KB) |
| `flux-hdc-rust/` | Rust crate (published as flux-hdc) |
| `examples/` | Sample .guard constraint files |

## References

- Kanerva, P. (2009). "Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors"
- Plate, T. (2003). "Holographic Reduced Representations"
- Gayler, R. (2003). "Vector Symbolic Architectures Answer Jackendoff's Challenges for Cognitive Neuroscience"

## Version history

Rust crate: 0.2.0 (see crates.io), [changelog](CHANGELOG.md).

## License

MIT

---

*Part of the [FLUX Constraint System](https://github.com/SuperInstance/flux-compiler) by [SuperInstance](https://github.com/SuperInstance)*
