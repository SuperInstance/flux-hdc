//! Proving-ground probe reproducing the README measured table.
//! Run: cargo run --release --example proving_ground
use flux_hdc::*;
fn main() {
    let e: Encoder = Encoder::new(42);
    for (a, b, c, d) in [
        (0.0, 100.0, 0.0, 99.0),
        (0.0, 100.0, 50.0, 150.0),
        (0.0, 100.0, 0.0, 50.0),
        (10.0, 20.0, 10.0, 21.0),
        (0.0, 100.0, 90.0, 100.0),
    ] {
        match (e.encode_range(a, b), e.encode_range(c, d)) {
            (Ok(x), Ok(y)) => println!(
                "range({a},{b}) vs ({c},{d}) sim={:.4} folded={:.4}",
                hamming_similarity(&x, &y),
                folded_hamming_similarity(&fold(&x), &fold(&y))
            ),
            (x, y) => println!(
                "range({a},{b}) vs ({c},{d}) err {:?} {:?}",
                x.err(),
                y.err()
            ),
        }
    }
    println!("narrow 50..50.1: {:?}", e.encode_range(50.0, 50.1).err());
    println!("nan: {:?}", e.encode_range(f64::NAN, 1.0).err());
    // fold counterexample: differ in same bit position of two chunks
    let a = Hypervector::default();
    let mut w = [0u64; 16];
    w[0] = 1;
    w[2] = 1;
    let b = Hypervector(w);
    println!(
        "fold counterexample sim={:.6} folded={:.6}",
        hamming_similarity(&a, &b),
        folded_hamming_similarity(&fold(&a), &fold(&b))
    );
    // random pair fold distortion, deterministic rng via encoder seeds
    let mut maxd = 0.0f64;
    let mut sum = 0.0;
    for s in 0..200u64 {
        let enc: Encoder = Encoder::new(s);
        let x = enc.encode_range(0.0, 100.0).unwrap();
        let y = enc.encode_range(0.0, 99.0).unwrap();
        let d =
            (hamming_similarity(&x, &y) - folded_hamming_similarity(&fold(&x), &fold(&y))).abs();
        maxd = maxd.max(d);
        sum += d;
    }
    println!(
        "fold |sim-folded| over 200 seeds range100v99 mean={:.4} max={:.4}",
        sum / 200.0,
        maxd
    );
    let t = std::time::Instant::now();
    let mut acc = 0u32;
    let x = e.encode_range(0.0, 100.0).unwrap();
    for _ in 0..100000 {
        acc += hamming_distance(&x, &x);
    }
    println!("100k hamming self-dist acc={acc} elapsed={:?}", t.elapsed());
}
