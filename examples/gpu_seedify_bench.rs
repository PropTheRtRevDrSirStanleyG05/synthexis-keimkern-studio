//! CPU vs GPU-path seedify benchmark + equivalence + RTX 3070 estimate.
//! On adapter-less hosts the GPU path is the labeled CPU fallback; the
//! estimate math is printed either way. Usage:
//!   cargo run --release --example gpu_seedify_bench [weights]
use seedcore_lab::gpu::DeviceChoice;
use seedcore_lab::gpu_seedify::{
    reference_seedify_blocks, rtx3070_seedify_estimate, seedify_file_device,
};
use seedcore_lab::keimkern::Rng;
use seedcore_lab::seedify::{open_seed_file, seedify_file, write_safetensors, SeedifyConfig2, Tensor};

fn payload(path: &str) -> Vec<u8> {
    let seed = open_seed_file(path).unwrap();
    let bytes = std::fs::read(path).unwrap();
    let t = &seed.tensors[0];
    bytes[t.offset as usize..(t.offset + t.byte_len) as usize].to_vec()
}

fn main() {
    let weights: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(4_194_304);
    let side = (weights as f64).sqrt() as usize;
    let n = side * side;
    let mut rng = Rng::new(0x5eed);
    let vals: Vec<f32> = (0..n).map(|i| rng.gauss() * (0.02 + (i % 7) as f32 * 0.01)).collect();
    let tensors = vec![Tensor { name: "a.weight".into(), shape: vec![side, side], data: vals.clone() }];
    let dir = std::env::temp_dir();
    let src = dir.join("gpu-seedify-bench.safetensors").to_string_lossy().into_owned();
    std::fs::write(&src, write_safetensors(&tensors)).unwrap();
    let cfg = SeedifyConfig2::quality_3bpw();

    let cpu_out = dir.join("gpu-seedify-bench-cpu.keimseed").to_string_lossy().into_owned();
    let t0 = std::time::Instant::now();
    let cpu = seedify_file(&src, &cpu_out, &cfg).unwrap();
    let cpu_s = t0.elapsed().as_secs_f64();
    println!("CPU seedify_file ({} threads): {:.2}s, {:.0} weights/s, cosine {:.4}",
        cfg.threads, cpu_s, n as f64 / cpu_s, cpu.cosine);

    let t1 = std::time::Instant::now();
    let reference = reference_seedify_blocks(&cfg, &vals).unwrap();
    let ref_s = t1.elapsed().as_secs_f64();
    println!("f32 kernel reference (1 thread): {:.2}s, {:.0} weights/s, cosine {:.4}",
        ref_s, n as f64 / ref_s, reference.cosine());

    let auto_out = dir.join("gpu-seedify-bench-auto.keimseed").to_string_lossy().into_owned();
    let t2 = std::time::Instant::now();
    let (auto, info) = seedify_file_device(&src, &auto_out, &cfg, DeviceChoice::Auto).unwrap();
    let auto_s = t2.elapsed().as_secs_f64();
    println!("GPU-path seedify_file_device(auto): {:.2}s, {:.0} weights/s, cosine {:.4}",
        auto_s, n as f64 / auto_s, auto.cosine);
    println!("{}", info.summary());
    if info.used == "cpu" {
        println!("NOTE: no GPU adapter on this host — GPU-path number above is the CPU fallback, not GPU performance.");
    }

    let (cpu_p, auto_p) = (payload(&cpu_out), payload(&auto_out));
    let agree = |a: &[u8], b: &[u8]| {
        a.iter().zip(b).filter(|(x, y)| x == y).count() as f64 / a.len().max(1) as f64 * 100.0
    };
    println!("packed-byte agreement: reference vs CPU {:.2}%, auto-path vs CPU {:.2}%",
        agree(&reference.packed, &cpu_p), agree(&auto_p, &cpu_p));
    println!("{}", rtx3070_seedify_estimate(&cfg, 35_000_000_000).summary());
    println!("CPU comparison at measured 1.61M w/s uncontended: 35B weights = {:.1} hours",
        35e9 / 1.61e6 / 3600.0);
}
