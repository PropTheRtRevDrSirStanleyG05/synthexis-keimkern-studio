//! Active-budget speed bench: seeded regeneration vs Direct-IO.
//! Run: cargo run --release --example active_speed_bench [file]
//! Microbenches are proxies (ternary regen+matvec, f32 matvec,
//! Q4 dequant+matvec) on this host; tier table uses combined::
//! estimate_speed with labeled assumptions. Disk read is buffered
//! std read (page cache may help); Direct-IO numbers in docs were
//! measured with dd iflag=direct.
use std::time::Instant;
use seedcore_lab::combined::*;

fn bench<F: FnMut() -> f32>(name: &str, weights: u64, mut f: F) {
    let t = Instant::now();
    let mut acc = 0f32;
    let mut iters = 0u64;
    while t.elapsed().as_secs_f64() < 1.0 {
        acc += f();
        iters += 1;
    }
    let secs = t.elapsed().as_secs_f64();
    println!(
        "{name}: {:.2} Gweights/s ({} iters, acc={acc:.3})",
        weights as f64 * iters as f64 / secs / 1e9,
        iters
    );
}

fn main() {
    // 4096x4096 = 16.7M weights, single thread proxy.
    let n = 4096usize;
    let w: Vec<f32> = (0..n * n).map(|i| ((i % 97) as f32 - 48.0) / 48.0).collect();
    let x: Vec<f32> = (0..n).map(|i| (i as f32).sin()).collect();
    let weights = (n * n) as u64;
    bench("f32 matvec (resident weights)", weights, || {
        let mut s = 0f32;
        for r in 0..n {
            let mut a = 0f32;
            for c in 0..n {
                a += w[r * n + c] * x[c];
            }
            s += a;
        }
        s
    });
    // Ternary regen proxy: k=10 basis terms from hash bits, fused
    // sign-select accumulation (no weight materialization).
    let alpha: Vec<f32> = (0..10).map(|k| 0.1 / (k as f32 + 1.0)).collect();
    bench("ternary regen k10 + matvec (fused proxy)", weights, || {
        let mut s = 0f32;
        for r in 0..n {
            let mut a = 0f32;
            let mut h = (r as u64).wrapping_mul(0x9e3779b97f4a7c15);
            for c in 0..n {
                h ^= h << 13;
                h ^= h >> 7;
                let mut wv = 0f32;
                for (k, al) in alpha.iter().enumerate() {
                    let trit = ((h >> (k * 2)) & 3) as i32 - 1;
                    wv += *al * trit as f32;
                }
                a += wv * x[c];
            }
            s += a;
        }
        s
    });
    // Q4 dequant proxy: packed nibbles -> scale -> matvec.
    let packed: Vec<u8> = (0..n * n / 2).map(|i| (i % 251) as u8).collect();
    bench("Q4 dequant + matvec (resident packed)", weights, || {
        let mut s = 0f32;
        for r in 0..n {
            let mut a = 0f32;
            for c in 0..n {
                let byte = packed[(r * n + c) / 2];
                let nib = if c % 2 == 0 { byte & 15 } else { byte >> 4 };
                a += (nib as f32 - 8.0) * 0.0625 * x[c];
            }
            s += a;
        }
        s
    });

    if let Some(path) = std::env::args().nth(1) {
        let t = Instant::now();
        let data = std::fs::read(&path).expect("read bench file");
        println!(
            "buffered read {}: {:.2} GB in {:.2}s = {:.0} MB/s (page cache may help)",
            path,
            data.len() as f64 / 1e9,
            t.elapsed().as_secs_f64(),
            data.len() as f64 / t.elapsed().as_secs_f64() / 1e6
        );
    }

    for active in [1_000_000_000u64, 2_000_000_000] {
        println!("\nactive {:.0}B params/token (estimates, batch=1 decode):", active as f64 / 1e9);
        for tier in [TIER_CPU_NVME, TIER_GPU_3070, TIER_PHONE] {
            for (method, hit) in [
                (StreamMethod::SeededResident, 1.0),
                (StreamMethod::SeededStreamed, 0.0),
                (StreamMethod::SeededStreamed, 0.9),
                (StreamMethod::DirectIoQ4, 0.0),
                (StreamMethod::DirectIoQ8, 0.0),
            ] {
                let e = estimate_speed(&tier, method, active, hit);
                println!(
                    "  {:38} {:?} hit={:.1}: {:6.1} tok/s ({}-bound, io {:.0}MB/tok, io {:.1}ms, compute {:.1}ms)",
                    tier.name, method, hit, e.tok_per_s, e.bound,
                    e.io_bytes_per_token / 1e6, e.io_ms, e.compute_ms
                );
            }
        }
    }
}
